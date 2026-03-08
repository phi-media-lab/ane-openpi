import dataclasses
import json
import pathlib
import time

import numpy as np
import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    observation_path: str | None = None
    observation_paths: str | None = None
    device: str = "cpu"
    rollout_steps: int = 8
    seed: int = 0
    output_json: str | None = "artifacts/quality/mlx_inactive_image_cheap_path.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(train_config, checkpoint_dir: str | None):
    if checkpoint_dir is None:
        return pi0_pytorch.PI0Pytorch(train_config.model)

    checkpoint_dir = download.maybe_download(checkpoint_dir)
    weight_path = checkpoint_dir / "model.safetensors"
    if not weight_path.exists():
        raise FileNotFoundError(
            f"Expected converted PyTorch weights at {weight_path}. "
            "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
        )
    return train_config.model.load_pytorch(train_config, str(weight_path))


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    diff = predicted.astype(np.float32) - actual.astype(np.float32)
    abs_diff = np.abs(diff)
    return {
        "max_abs_diff": round(float(abs_diff.max()), 8),
        "mean_abs_diff": round(float(abs_diff.mean()), 8),
        "rms_diff": round(float(np.sqrt(np.mean(diff * diff))), 8),
    }


def _mask_metrics(actual: np.ndarray, predicted: np.ndarray, seq_mask: np.ndarray) -> dict[str, float]:
    masked_actual = actual[..., seq_mask, :]
    masked_predicted = predicted[..., seq_mask, :]
    return _metrics(masked_actual, masked_predicted)


def _build_prefix_context(model, images, img_masks, lang_tokens, lang_masks, state, cheap_inactive: bool):
    embs = []
    pad_masks = []
    att_masks = []
    stream_info = []

    num_img_tokens = int(model.paligemma_with_expert.paligemma.vision_tower.vision_model.embeddings.num_patches)
    hidden_dim = int(model.paligemma_with_expert.paligemma.language_model.embed_tokens.weight.shape[1])

    for img, img_mask in zip(images, img_masks, strict=True):
        active = bool(torch.any(img_mask).item())
        if cheap_inactive and not active:
            img_emb = torch.zeros(
                (img.shape[0], num_img_tokens, hidden_dim),
                dtype=torch.float32,
                device=img.device,
            )
            mode = "zeroed"
        else:
            img_emb = model.paligemma_with_expert.embed_image(img)
            mode = "real"

        bsize, num_img_embs = img_emb.shape[:2]
        embs.append(img_emb)
        pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
        att_masks += [0] * num_img_embs
        stream_info.append({"active": active, "mode": mode, "tokens": num_img_embs})

    lang_emb = model.paligemma_with_expert.embed_language_tokens(lang_tokens)
    lang_emb = lang_emb * np.sqrt(lang_emb.shape[-1])
    embs.append(lang_emb)
    pad_masks.append(lang_masks)
    att_masks += [0] * int(lang_emb.shape[1])

    prefix_embs = torch.cat(embs, dim=1)
    prefix_pad_masks = torch.cat(pad_masks, dim=1)
    prefix_att_masks = torch.tensor(att_masks, dtype=torch.bool, device=prefix_pad_masks.device)[None, :].expand(
        prefix_pad_masks.shape[0], len(att_masks)
    )

    prefix_att_2d_masks = pi0_pytorch.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    return (
        pi0_pytorch.PrefixContext(
            past_key_values=past_key_values,
            prefix_pad_masks=prefix_pad_masks,
            prefix_offsets=torch.sum(prefix_pad_masks, dim=-1, dtype=torch.int64)[:, None],
            prefix_len=prefix_pad_masks.shape[1],
            state=state,
        ),
        stream_info,
    )


def _load_observation_paths(args: Args) -> list[str | None]:
    if args.observation_paths:
        return [value for value in (item.strip() for item in args.observation_paths.split(",")) if value]
    return [args.observation_path]


def _compare_single_observation(
    *,
    model,
    train_config,
    device: torch.device,
    args: Args,
    observation_path: str | None,
) -> dict[str, object]:
    if observation_path is not None:
        observation = observation_io.load_observation_npz(observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, device)

    print(f"stage=prepare_observation observation={observation_path or 'fake'}")
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    image_keys = list(observation.images.keys())

    with torch.no_grad():
        print(f"stage=build_prefix_ref observation={observation_path or 'fake'}")
        start = time.perf_counter()
        prefix_ctx_ref, stream_ref = _build_prefix_context(
            model, images, img_masks, lang_tokens, lang_masks, state, cheap_inactive=False
        )
        prefix_ref_sec = time.perf_counter() - start

        print(f"stage=build_prefix_cheap observation={observation_path or 'fake'}")
        start = time.perf_counter()
        prefix_ctx_cheap, stream_cheap = _build_prefix_context(
            model, images, img_masks, lang_tokens, lang_masks, state, cheap_inactive=True
        )
        prefix_cheap_sec = time.perf_counter() - start

        ref_flat = suffix_step_export.flatten_prefix_context(prefix_ctx_ref)
        cheap_flat = suffix_step_export.flatten_prefix_context(prefix_ctx_cheap)

        active_mask = prefix_ctx_ref.prefix_pad_masks[0].detach().cpu().numpy().astype(bool)
        inactive_mask = ~active_mask

        ref_key = np.stack([t.detach().cpu().float().numpy().astype(np.float32) for t in ref_flat.key_cache], axis=0)
        cheap_key = np.stack([t.detach().cpu().float().numpy().astype(np.float32) for t in cheap_flat.key_cache], axis=0)
        ref_value = np.stack([t.detach().cpu().float().numpy().astype(np.float32) for t in ref_flat.value_cache], axis=0)
        cheap_value = np.stack([t.detach().cpu().float().numpy().astype(np.float32) for t in cheap_flat.value_cache], axis=0)

        torch.manual_seed(args.seed)
        x_init = model.sample_noise(
            (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
            device,
        ).to(dtype=torch.float32)

        ref_wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, ref_flat, args.rollout_steps).to(device)
        cheap_wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, cheap_flat, args.rollout_steps).to(device)
        ref_wrapper.eval()
        cheap_wrapper.eval()

        print(f"stage=run_rollout_compare observation={observation_path or 'fake'}")
        start = time.perf_counter()
        rollout_ref = ref_wrapper(x_init.clone()).detach().cpu().float().numpy().astype(np.float32)
        rollout_ref_sec = time.perf_counter() - start
        start = time.perf_counter()
        rollout_cheap = cheap_wrapper(x_init.clone()).detach().cpu().float().numpy().astype(np.float32)
        rollout_cheap_sec = time.perf_counter() - start

    return {
        "observation_path": observation_path,
        "prefix_ref_sec": round(prefix_ref_sec, 6),
        "prefix_cheap_sec": round(prefix_cheap_sec, 6),
        "rollout_ref_sec": round(rollout_ref_sec, 6),
        "rollout_cheap_sec": round(rollout_cheap_sec, 6),
        "image_keys": image_keys,
        "stream_ref": [{**meta, "key": key} for key, meta in zip(image_keys, stream_ref, strict=True)],
        "stream_cheap": [{**meta, "key": key} for key, meta in zip(image_keys, stream_cheap, strict=True)],
        "prefix_len": int(prefix_ctx_ref.prefix_len),
        "active_tokens": int(active_mask.sum()),
        "inactive_tokens": int(inactive_mask.sum()),
        "key_cache_all_metrics": _metrics(ref_key, cheap_key),
        "key_cache_active_metrics": _mask_metrics(ref_key, cheap_key, active_mask),
        "key_cache_inactive_metrics": _mask_metrics(ref_key, cheap_key, inactive_mask),
        "value_cache_all_metrics": _metrics(ref_value, cheap_value),
        "value_cache_active_metrics": _mask_metrics(ref_value, cheap_value, active_mask),
        "value_cache_inactive_metrics": _mask_metrics(ref_value, cheap_value, inactive_mask),
        "rollout_metrics": _metrics(rollout_ref, rollout_cheap),
    }


def _summarize(results: list[dict[str, object]]) -> dict[str, object]:
    def avg(path1: str, path2: str | None = None) -> float:
        values = []
        for item in results:
            value = item[path1]
            if path2 is not None:
                value = value[path2]
            values.append(float(value))
        return round(float(np.mean(values)), 8)

    return {
        "num_observations": len(results),
        "avg_prefix_ref_sec": avg("prefix_ref_sec"),
        "avg_prefix_cheap_sec": avg("prefix_cheap_sec"),
        "avg_rollout_ref_sec": avg("rollout_ref_sec"),
        "avg_rollout_cheap_sec": avg("rollout_cheap_sec"),
        "avg_key_cache_active_max_abs_diff": avg("key_cache_active_metrics", "max_abs_diff"),
        "avg_value_cache_active_max_abs_diff": avg("value_cache_active_metrics", "max_abs_diff"),
        "avg_rollout_max_abs_diff": avg("rollout_metrics", "max_abs_diff"),
        "avg_rollout_mean_abs_diff": avg("rollout_metrics", "mean_abs_diff"),
        "avg_rollout_rms_diff": avg("rollout_metrics", "rms_diff"),
        "all_zero_rollout_diff": bool(all(float(item["rollout_metrics"]["max_abs_diff"]) == 0.0 for item in results)),
    }


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)
    device = torch.device(args.device)

    print("stage=load_model")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(device)
    model.eval()

    observation_paths = _load_observation_paths(args)
    observation_results = [
        _compare_single_observation(
            model=model,
            train_config=train_config,
            device=device,
            args=args,
            observation_path=observation_path,
        )
        for observation_path in observation_paths
    ]

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "observation_paths": observation_paths,
        "device": args.device,
        "rollout_steps": args.rollout_steps,
        "seed": args.seed,
        "load_sec": round(load_sec, 6),
        "observation_results": observation_results,
        "aggregate": _summarize(observation_results),
        "notes": [
            "This ablation replaces inactive image-stream embeddings with zero tensors while preserving prefix_pad_masks.",
            "The goal is to decide whether inactive streams can take a cheap path without materially changing active-prefix caches or rollout outputs.",
        ],
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

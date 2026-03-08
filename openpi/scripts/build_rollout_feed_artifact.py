import dataclasses
import json
import pathlib
import time
from typing import Literal

import numpy as np
import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Build a reusable NPZ artifact containing x_init + FlatPrefixContext tensors."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    device: str = "cpu"
    observation_path: str | None = None
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "observation"
    export_precision: Literal["float16", "float32", "bfloat16"] = "float32"
    feed_binding: Literal["flat_inputs", "packed_inputs", "packed_const_aux"] = "flat_inputs"
    seed: int = 0
    output_npz: str = "artifacts/runtime_compiled/rollout_feed_artifact.npz"
    output_json: str | None = None


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Expected converted PyTorch weights at {weight_path}. "
                "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
            )
        model = train_config.model.load_pytorch(train_config, str(weight_path))
    return train_config, model


def _prepare_prefix_inputs(model, observation, device: torch.device, prefix_mode: str):
    if prefix_mode == "observation":
        return model._preprocess_observation(observation, train=False)  # noqa: SLF001

    batch_size = observation.state.shape[0]
    lang_tokens = torch.ones((batch_size, model.config.max_token_len), dtype=torch.long, device=device)
    lang_masks = torch.zeros((batch_size, model.config.max_token_len), dtype=torch.bool, device=device)
    lang_masks[:, 0] = True
    return [], [], lang_tokens, lang_masks, observation.state


def _cast_flat_ctx(flat_ctx: suffix_step_export.FlatPrefixContext, export_precision: str):
    if export_precision == "float32":
        dtype = torch.float32
    elif export_precision == "float16":
        dtype = torch.float16
    else:
        return flat_ctx
    return suffix_step_export.FlatPrefixContext(
        prefix_pad_masks=flat_ctx.prefix_pad_masks,
        prefix_offsets=flat_ctx.prefix_offsets,
        state=flat_ctx.state.to(dtype=dtype),
        key_cache=tuple(t.to(dtype=dtype) for t in flat_ctx.key_cache),
        value_cache=tuple(t.to(dtype=dtype) for t in flat_ctx.value_cache),
    )


def main(args: Args) -> None:
    device = torch.device(args.device)
    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "prefix_mode": args.prefix_mode,
        "export_precision": args.export_precision,
        "feed_binding": args.feed_binding,
        "seed": args.seed,
        "output_npz": str(pathlib.Path(args.output_npz).resolve()),
    }
    _write_json(args.output_json, results)

    start = time.perf_counter()
    train_config, model = _load_model(args)
    results["load_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"stage=load_model load_sec={results['load_sec']:.6f}")

    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    elif args.export_precision == "float16":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float16")
        model = model.half()
    model = model.to(device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, args.batch_size, device)

    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, args.prefix_mode)
    start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    results["prefix_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"stage=prepare_prefix prefix_sec={results['prefix_sec']:.6f}")

    flat_ctx = _cast_flat_ctx(suffix_step_export.flatten_prefix_context(prefix_ctx), args.export_precision)
    results["prefix_len"] = int(flat_ctx.prefix_pad_masks.shape[1])
    results["num_layers"] = flat_ctx.num_layers
    _write_json(args.output_json, results)

    torch.manual_seed(args.seed)
    x_init = model.sample_noise(
        (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
        device,
    )
    if args.export_precision == "float32":
        x_init = x_init.to(dtype=torch.float32)
    elif args.export_precision == "float16":
        x_init = x_init.to(dtype=torch.float16)

    payload: dict[str, np.ndarray] = {"x_init": x_init.detach().cpu().numpy()}
    if args.feed_binding == "flat_inputs":
        payload["prefix_pad_masks"] = flat_ctx.prefix_pad_masks.detach().cpu().numpy().astype("int32")
        payload["prefix_offsets"] = flat_ctx.prefix_offsets.detach().cpu().numpy().astype("int32")
        payload["state"] = flat_ctx.state.detach().cpu().numpy()
        payload["state_workaround"] = flat_ctx.state.detach().cpu().numpy()
        for idx, tensor in enumerate(flat_ctx.key_cache):
            payload[f"key_cache_{idx}"] = tensor.detach().cpu().numpy()
        for idx, tensor in enumerate(flat_ctx.value_cache):
            payload[f"value_cache_{idx}"] = tensor.detach().cpu().numpy()
    else:
        packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
        payload["state_workaround"] = flat_ctx.state.detach().cpu().numpy()
        payload["key_cache_packed"] = packed_key_cache.detach().cpu().numpy()
        payload["value_cache_packed"] = packed_value_cache.detach().cpu().numpy()
        if args.feed_binding == "packed_inputs":
            payload["prefix_pad_masks"] = flat_ctx.prefix_pad_masks.detach().cpu().numpy().astype("int32")
            payload["prefix_offsets"] = flat_ctx.prefix_offsets.detach().cpu().numpy().astype("int32")

    out_path = pathlib.Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    results["feed_keys"] = sorted(payload.keys())
    results["feed_shapes"] = {key: list(value.shape) for key, value in payload.items()}
    results["feed_npz_bytes"] = out_path.stat().st_size
    results["frozen_aux_keys"] = []
    if args.feed_binding == "packed_const_aux":
        results["frozen_aux_keys"] = ["prefix_pad_masks", "prefix_offsets"]
        results["frozen_aux_shapes"] = {
            "prefix_pad_masks": list(flat_ctx.prefix_pad_masks.shape),
            "prefix_offsets": list(flat_ctx.prefix_offsets.shape),
        }
    _write_json(args.output_json, results)
    print(f"stage=write_npz bytes={results['feed_npz_bytes']}")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

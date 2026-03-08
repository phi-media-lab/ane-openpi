import dataclasses
import json
import math
import pathlib
import time

import mlx.core as mx
import numpy as np
import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    observation_path: str | None = None
    device: str = "cpu"
    benchmark_iters: int = 20
    output_json: str | None = "artifacts/quality/mlx_embed_prefix_assembly.json"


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
    return {
        "max_abs_diff": round(float(np.max(np.abs(diff))), 8),
        "mean_abs_diff": round(float(np.mean(np.abs(diff))), 8),
        "rms_diff": round(float(np.sqrt(np.mean(diff * diff))), 8),
    }


def _bool_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    equal = actual.astype(bool) == predicted.astype(bool)
    return {
        "all_equal": bool(np.all(equal)),
        "num_mismatched": int(np.size(equal) - int(np.sum(equal))),
    }


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)

    print("stage=load_model")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(args.device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, torch.device(args.device))
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, torch.device(args.device))

    print("stage=prepare_host_inputs")
    images, img_masks, lang_tokens, lang_masks, _ = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    image_keys = list(observation.images.keys())

    host_image_embeds = []
    host_image_masks = []
    image_embed_secs = []
    for img, img_mask in zip(images, img_masks, strict=True):
        t0 = time.perf_counter()
        img_emb = model.paligemma_with_expert.embed_image(img)
        image_embed_secs.append(round(time.perf_counter() - t0, 6))
        host_image_embeds.append(img_emb.detach().cpu().float().numpy().astype(np.float32))
        host_image_masks.append(img_mask.detach().cpu().numpy().astype(bool))

    prefix_start = time.perf_counter()
    prefix_embs_ref, prefix_pad_masks_ref, prefix_att_masks_ref = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_sec = time.perf_counter() - prefix_start
    print(f"prefix_sec={prefix_sec:.6f}")

    print("stage=build_mlx_constants")
    start = time.perf_counter()
    token_embed_table = model.paligemma_with_expert.paligemma.language_model.embed_tokens.weight.detach().cpu().float().numpy().astype(np.float32)
    token_embed_table_mx = mx.array(token_embed_table)
    lang_tokens_mx = mx.array(lang_tokens.detach().cpu().numpy().astype(np.int32))
    lang_masks_mx = mx.array(lang_masks.detach().cpu().numpy().astype(bool))
    image_embeds_mx = [mx.array(arr) for arr in host_image_embeds]
    image_masks_mx = [mx.array(arr) for arr in host_image_masks]
    hidden_dim = int(token_embed_table.shape[1])
    scale = np.float32(math.sqrt(hidden_dim))
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    def prefix_assembly(lang_tokens_input, lang_masks_input, token_embed_table_input, *image_parts):
        num_streams = len(image_parts) // 2
        image_embeds = image_parts[:num_streams]
        image_masks = image_parts[num_streams:]

        embs = []
        pad_masks = []
        for img_emb, img_mask in zip(image_embeds, image_masks, strict=True):
            batch_size, num_img_embs, _ = img_emb.shape
            mask = mx.broadcast_to(mx.expand_dims(img_mask, axis=1), (batch_size, num_img_embs))
            embs.append(img_emb)
            pad_masks.append(mask)

        lang_emb = token_embed_table_input[lang_tokens_input] * scale
        embs.append(lang_emb)
        pad_masks.append(lang_masks_input)

        prefix_embs = mx.concatenate(embs, axis=1)
        prefix_pad_masks = mx.concatenate(pad_masks, axis=1)
        prefix_att_masks = mx.zeros(prefix_pad_masks.shape, dtype=mx.bool_)
        return prefix_embs, prefix_pad_masks, prefix_att_masks

    compiled = mx.compile(prefix_assembly)
    image_args = [*image_embeds_mx, *image_masks_mx]

    print("stage=mlx_first")
    start = time.perf_counter()
    first_embs, first_pad, first_att = compiled(lang_tokens_mx, lang_masks_mx, token_embed_table_mx, *image_args)
    mx.eval(first_embs, first_pad, first_att)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_embs = final_pad = final_att = None
    for _ in range(args.benchmark_iters):
        final_embs, final_pad, final_att = compiled(lang_tokens_mx, lang_masks_mx, token_embed_table_mx, *image_args)
    mx.eval(final_embs, final_pad, final_att)
    bench_sec = time.perf_counter() - start

    pred_embs = np.array(final_embs)
    pred_pad = np.array(final_pad)
    pred_att = np.array(final_att)
    ref_embs = prefix_embs_ref.detach().cpu().float().numpy().astype(np.float32)
    ref_pad = prefix_pad_masks_ref.detach().cpu().numpy().astype(bool)
    ref_att = prefix_att_masks_ref.detach().cpu().numpy().astype(bool)

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_embed_prefix_assembly",
        "notes": [
            "This prototype keeps image embeddings on the host side and moves only prefix assembly + language token embedding into MLX.",
            "It is the intended first step before deciding whether the active vision stream should also migrate to MLX.",
        ],
        "load_sec": round(load_sec, 6),
        "prefix_sec": round(prefix_sec, 6),
        "build_sec": round(build_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "image_embed_secs": image_embed_secs,
        "num_image_streams": len(image_embeds_mx),
        "image_keys": image_keys,
        "lang_tokens_shape": list(lang_tokens.shape),
        "prefix_embs_shape": list(pred_embs.shape),
        "prefix_pad_masks_shape": list(pred_pad.shape),
        "prefix_att_masks_shape": list(pred_att.shape),
        "emb_metrics": _metrics(ref_embs, pred_embs),
        "pad_mask_metrics": _bool_metrics(ref_pad, pred_pad),
        "att_mask_metrics": _bool_metrics(ref_att, pred_att),
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

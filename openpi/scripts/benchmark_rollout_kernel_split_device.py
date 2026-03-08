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
    """Benchmark frozen-prefix rollout kernel with prefix prepared on one device and rollout run on another."""

    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    prefix_device: str = "cpu"
    rollout_device: str = "mps"
    observation_path: str | None = None
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "observation"
    rollout_steps: int = 8
    seed: int = 0
    export_precision: Literal["float32", "bfloat16"] = "float32"
    benchmark_iters: int = 3
    output_json: str | None = None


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


def _prepare_prefix_inputs(model, observation, device: torch.device, prefix_mode: str):
    if prefix_mode == "observation":
        return model._preprocess_observation(observation, train=False)  # noqa: SLF001

    batch_size = observation.state.shape[0]
    lang_tokens = torch.ones((batch_size, model.config.max_token_len), dtype=torch.long, device=device)
    lang_masks = torch.zeros((batch_size, model.config.max_token_len), dtype=torch.bool, device=device)
    lang_masks[:, 0] = True
    return [], [], lang_tokens, lang_masks, observation.state


def _cast_flat_ctx(flat_ctx: suffix_step_export.FlatPrefixContext, device: torch.device, dtype: torch.dtype):
    return suffix_step_export.FlatPrefixContext(
        prefix_pad_masks=flat_ctx.prefix_pad_masks.to(device=device),
        prefix_offsets=flat_ctx.prefix_offsets.to(device=device),
        state=flat_ctx.state.to(device=device, dtype=dtype),
        key_cache=tuple(t.to(device=device, dtype=dtype) for t in flat_ctx.key_cache),
        value_cache=tuple(t.to(device=device, dtype=dtype) for t in flat_ctx.value_cache),
    )


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def main(args: Args) -> None:
    prefix_device = torch.device(args.prefix_device)
    rollout_device = torch.device(args.rollout_device)
    train_config = _config.get_config(args.config_name)

    print("stage=load_model_prefix")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()

    model = model.to(prefix_device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, prefix_device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, args.batch_size, prefix_device)

    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, prefix_device, args.prefix_mode)

    print("stage=prepare_prefix")
    start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_sec = time.perf_counter() - start
    print(f"prefix_sec={prefix_sec:.6f}")
    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)

    target_dtype = torch.float32 if args.export_precision == "float32" else flat_ctx.state.dtype

    print("stage=move_model_rollout")
    start = time.perf_counter()
    model = model.to(rollout_device)
    flat_ctx = _cast_flat_ctx(flat_ctx, rollout_device, target_dtype)
    x_init = model.sample_noise(
        (flat_ctx.state.shape[0], model.config.action_horizon, model.config.action_dim),
        rollout_device,
    )
    if args.export_precision == "float32":
        x_init = x_init.to(dtype=torch.float32)
    move_sec = time.perf_counter() - start
    print(f"move_sec={move_sec:.6f}")

    wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, flat_ctx, args.rollout_steps).to(rollout_device)
    wrapper.eval()

    print("stage=rollout_kernel")
    with torch.no_grad():
        start = time.perf_counter()
        first_out = wrapper(x_init.clone())
        first_sec = time.perf_counter() - start
        print(f"first_sec={first_sec:.6f}")

        start = time.perf_counter()
        final_out = None
        for _ in range(args.benchmark_iters):
            final_out = wrapper(x_init.clone())
        bench_sec = time.perf_counter() - start

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "prefix_mode": args.prefix_mode,
        "prefix_device": args.prefix_device,
        "rollout_device": args.rollout_device,
        "rollout_steps": args.rollout_steps,
        "load_sec": round(load_sec, 6),
        "prefix_sec": round(prefix_sec, 6),
        "move_sec": round(move_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "output_shape": list(final_out.shape if final_out is not None else first_out.shape),
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

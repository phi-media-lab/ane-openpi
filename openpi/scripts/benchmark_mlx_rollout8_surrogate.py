import dataclasses
import json
import pathlib
import time

import mlx.core as mx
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
    rollout_steps: int = 8
    benchmark_iters: int = 20
    output_json: str | None = None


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


def _summary_from_flat_ctx(flat_ctx: suffix_step_export.FlatPrefixContext) -> np.ndarray:
    key0 = flat_ctx.key_cache[0].detach().cpu().float().numpy()
    value0 = flat_ctx.value_cache[0].detach().cpu().float().numpy()
    prefix_summary = np.concatenate(
        [
            key0.mean(axis=(1, 2)),
            value0.mean(axis=(1, 2)),
        ],
        axis=1,
    )
    return prefix_summary.astype(np.float32)


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)

    print("stage=load_model")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to("cpu")
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, torch.device("cpu"))
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, torch.device("cpu"))

    print("stage=prepare_prefix")
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_sec = time.perf_counter() - start
    print(f"prefix_sec={prefix_sec:.6f}")

    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)

    print("stage=build_constants")
    start = time.perf_counter()
    batch_size = int(flat_ctx.state.shape[0])
    action_horizon = int(model.config.action_horizon)
    action_dim = int(model.config.action_dim)

    state_np = flat_ctx.state.detach().cpu().float().numpy().astype(np.float32)
    prefix_summary_np = _summary_from_flat_ctx(flat_ctx)
    x_init_np = model.sample_noise((batch_size, action_horizon, action_dim), torch.device("cpu")).cpu().numpy().astype(np.float32)

    # Use a real model-derived square slice so the surrogate is anchored to openpi weights.
    weight_np = model.action_out_proj.weight[:, :action_dim].detach().cpu().float().numpy().astype(np.float32)
    bias_np = model.action_out_proj.bias.detach().cpu().float().numpy().astype(np.float32)

    state_scale_np = state_np[:, None, :] * np.float32(0.05)
    prefix_gain_np = prefix_summary_np.mean(axis=1).astype(np.float32)[:, None, None] * np.float32(0.01)

    x_init = mx.array(x_init_np)
    state_scale = mx.array(state_scale_np)
    prefix_gain = mx.array(prefix_gain_np)
    weight = mx.array(weight_np)
    bias = mx.array(bias_np)
    dt = mx.array(np.float32(-1.0 / args.rollout_steps))
    schedule = mx.array(np.linspace(1.0, 1.0 - (args.rollout_steps - 1) / args.rollout_steps, args.rollout_steps, dtype=np.float32))
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    def rollout_kernel(x_init_mx, state_scale_mx, prefix_gain_mx, weight_mx, bias_mx, schedule_mx, dt_mx):
        x_t = x_init_mx
        for time_value in schedule_mx:
            time_term = mx.reshape(time_value, (1, 1, 1))
            hidden = mx.tanh(x_t + state_scale_mx + prefix_gain_mx + time_term)
            v_t = mx.matmul(hidden, mx.transpose(weight_mx)) + bias_mx
            x_t = x_t + dt_mx * v_t
        return x_t

    compiled = mx.compile(rollout_kernel)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_out = compiled(x_init, state_scale, prefix_gain, weight, bias, schedule, dt)
    mx.eval(first_out)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_out = None
    for _ in range(args.benchmark_iters):
        final_out = compiled(x_init, state_scale, prefix_gain, weight, bias, schedule, dt)
    mx.eval(final_out)
    bench_sec = time.perf_counter() - start

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "rollout_steps": args.rollout_steps,
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_rollout8_surrogate",
        "surrogate_notes": [
            "Uses real checkpoint and real prepared prefix to derive frozen constants.",
            "Does not implement the full openpi transformer or exact suffix_step semantics.",
            "Benchmarks a native MLX compiled rollout loop with matching rollout depth and action shape.",
        ],
        "load_sec": round(load_sec, 6),
        "prefix_sec": round(prefix_sec, 6),
        "build_sec": round(build_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "output_shape": list(final_out.shape),
        "state_shape": list(state_np.shape),
        "prefix_summary_shape": list(prefix_summary_np.shape),
        "weight_shape": list(weight_np.shape),
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

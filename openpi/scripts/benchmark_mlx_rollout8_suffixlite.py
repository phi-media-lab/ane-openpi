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


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None) -> mx.array:
    y = mx.matmul(x, mx.transpose(weight))
    return y if bias is None else y + bias


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _sinusoidal_pos_embedding(time_value: mx.array, dimension: int, min_period: float, max_period: float) -> mx.array:
    fraction = mx.linspace(0.0, 1.0, dimension // 2)
    period = min_period * (max_period / min_period) ** fraction
    scaling = (1.0 / period) * (2.0 * math.pi)
    sin_input = time_value[:, None] * scaling[None, :]
    return mx.concatenate([mx.sin(sin_input), mx.cos(sin_input)], axis=1)


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)

    print("stage=load_model")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    if model.pi05:
        raise ValueError("suffixlite prototype currently only supports non-pi05 configs")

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
    width = int(model.action_in_proj.out_features)

    state_np = flat_ctx.state.detach().cpu().float().numpy().astype(np.float32)
    prefix_summary_np = _summary_from_flat_ctx(flat_ctx)
    prefix_summary_dim = int(prefix_summary_np.shape[1])
    x_init_np = model.sample_noise((batch_size, action_horizon, action_dim), torch.device("cpu")).cpu().numpy().astype(np.float32)

    state_w = mx.array(model.state_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    state_b = mx.array(model.state_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    action_in_w = mx.array(model.action_in_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    action_in_b = mx.array(model.action_in_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    mlp_in_w = mx.array(model.action_time_mlp_in.weight.detach().cpu().float().numpy().astype(np.float32))
    mlp_in_b = mx.array(model.action_time_mlp_in.bias.detach().cpu().float().numpy().astype(np.float32))
    mlp_out_w = mx.array(model.action_time_mlp_out.weight.detach().cpu().float().numpy().astype(np.float32))
    mlp_out_b = mx.array(model.action_time_mlp_out.bias.detach().cpu().float().numpy().astype(np.float32))
    action_out_w = mx.array(model.action_out_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    action_out_b = mx.array(model.action_out_proj.bias.detach().cpu().float().numpy().astype(np.float32))

    # Reuse a real model weight slice as a frozen bridge from prefix summary to hidden width.
    prefix_bridge_np = model.action_time_mlp_in.weight[:, :prefix_summary_dim].detach().cpu().float().numpy().astype(np.float32)
    prefix_bridge_w = mx.array(prefix_bridge_np)

    state_mx = mx.array(state_np)
    prefix_summary_mx = mx.array(prefix_summary_np)
    x_init = mx.array(x_init_np)
    dt = mx.array(np.float32(-1.0 / args.rollout_steps))
    schedule = mx.array(np.linspace(1.0, 1.0 - (args.rollout_steps - 1) / args.rollout_steps, args.rollout_steps, dtype=np.float32))
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    def suffixlite_rollout(
        x_init_mx: mx.array,
        state_input_mx: mx.array,
        prefix_summary_input_mx: mx.array,
        state_w_mx: mx.array,
        state_b_mx: mx.array,
        action_in_w_mx: mx.array,
        action_in_b_mx: mx.array,
        mlp_in_w_mx: mx.array,
        mlp_in_b_mx: mx.array,
        mlp_out_w_mx: mx.array,
        mlp_out_b_mx: mx.array,
        prefix_bridge_w_mx: mx.array,
        action_out_w_mx: mx.array,
        action_out_b_mx: mx.array,
        schedule_mx: mx.array,
        dt_mx: mx.array,
    ) -> mx.array:
        x_t = x_init_mx
        state_emb = _linear(state_input_mx, state_w_mx, state_b_mx)
        prefix_bias = _linear(prefix_summary_input_mx, prefix_bridge_w_mx, None)
        for time_value in schedule_mx:
            timestep = mx.broadcast_to(mx.reshape(time_value, (1,)), (x_t.shape[0],))
            time_emb = _sinusoidal_pos_embedding(timestep, width, min_period=4e-3, max_period=4.0)
            action_emb = _linear(x_t, action_in_w_mx, action_in_b_mx)
            time_expanded = mx.broadcast_to(time_emb[:, None, :], action_emb.shape)
            action_time = mx.concatenate([action_emb, time_expanded], axis=2)
            action_time = _linear(action_time, mlp_in_w_mx, mlp_in_b_mx)
            action_time = _silu(action_time)
            action_time = _linear(action_time, mlp_out_w_mx, mlp_out_b_mx)

            # This replaces the missing transformer with a lightweight frozen hidden core.
            hidden = _silu(action_time + state_emb[:, None, :] + prefix_bias[:, None, :])
            v_t = _linear(hidden, action_out_w_mx, action_out_b_mx)
            x_t = x_t + dt_mx * v_t
        return x_t

    compiled = mx.compile(suffixlite_rollout)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_out = compiled(
        x_init,
        state_mx,
        prefix_summary_mx,
        state_w,
        state_b,
        action_in_w,
        action_in_b,
        mlp_in_w,
        mlp_in_b,
        mlp_out_w,
        mlp_out_b,
        prefix_bridge_w,
        action_out_w,
        action_out_b,
        schedule,
        dt,
    )
    mx.eval(first_out)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_out = None
    for _ in range(args.benchmark_iters):
        final_out = compiled(
            x_init,
            state_mx,
            prefix_summary_mx,
            state_w,
            state_b,
            action_in_w,
            action_in_b,
            mlp_in_w,
            mlp_in_b,
            mlp_out_w,
            mlp_out_b,
            prefix_bridge_w,
            action_out_w,
            action_out_b,
            schedule,
            dt,
        )
    mx.eval(final_out)
    bench_sec = time.perf_counter() - start

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "rollout_steps": args.rollout_steps,
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_rollout8_suffixlite",
        "surrogate_notes": [
            "Uses real checkpoint and real prepared prefix to derive frozen constants.",
            "Implements the real non-pi05 suffix embedding path with real state/action/time weights.",
            "Replaces the missing transformer attention core with a lightweight frozen hidden core.",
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
        "width": width,
        "action_dim": action_dim,
        "action_horizon": action_horizon,
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

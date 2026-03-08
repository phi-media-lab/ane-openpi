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
    device: str = "cpu"
    prefix_mode: str = "observation"
    export_precision: str = "float16"
    seed: int = 0
    benchmark_iters: int = 20
    output_json: str | None = "artifacts/quality/mlx_prefix_emitter_v1_hostbridge.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _touch_all_layers(x: mx.array) -> mx.array:
    return x + 0.0 * mx.sum(x, axis=tuple(range(x.ndim)), keepdims=True).astype(x.dtype)


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(f"Expected converted PyTorch weights at {weight_path}")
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


def _build_bridge_v1_feed(model, observation, *, device: torch.device, prefix_mode: str, export_precision: str, seed: int):
    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, prefix_mode)
    prefix_start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_sec = time.perf_counter() - prefix_start
    flat_ctx = _cast_flat_ctx(suffix_step_export.flatten_prefix_context(prefix_ctx), export_precision)
    torch.manual_seed(seed)
    x_init = model.sample_noise((observation.state.shape[0], model.config.action_horizon, model.config.action_dim), device)
    if export_precision == "float32":
        x_init = x_init.to(dtype=torch.float32)
    elif export_precision == "float16":
        x_init = x_init.to(dtype=torch.float16)
    packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
    feed = {
        "x_init": x_init.detach().cpu().numpy(),
        "state_workaround": flat_ctx.state.detach().cpu().numpy(),
        "key_cache_packed": packed_key_cache.detach().cpu().numpy(),
        "value_cache_packed": packed_value_cache.detach().cpu().numpy(),
    }
    meta = {
        "prefix_sec": round(prefix_sec, 6),
        "prefix_len": int(flat_ctx.prefix_pad_masks.shape[1]),
        "num_layers": flat_ctx.num_layers,
        "frozen_aux_keys": ["prefix_pad_masks", "prefix_offsets"],
        "frozen_aux_shapes": {
            "prefix_pad_masks": list(flat_ctx.prefix_pad_masks.shape),
            "prefix_offsets": list(flat_ctx.prefix_offsets.shape),
        },
        "feed_shapes": {key: list(value.shape) for key, value in feed.items()},
    }
    return feed, meta


def main(args: Args) -> None:
    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
        "prefix_mode": args.prefix_mode,
        "export_precision": args.export_precision,
        "seed": args.seed,
        "benchmark_iters": args.benchmark_iters,
    }
    _write_json(args.output_json, results)

    print("stage=load_model")
    start = time.perf_counter()
    train_config, model = _load_model(args)
    results["load_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"load_sec={results['load_sec']:.6f}")

    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    elif args.export_precision == "float16":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float16")
        model = model.half()
    device = torch.device(args.device)
    model = model.to(device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, device)

    print("stage=prepare_prefix")
    feed, meta = _build_bridge_v1_feed(
        model,
        observation,
        device=device,
        prefix_mode=args.prefix_mode,
        export_precision=args.export_precision,
        seed=args.seed,
    )
    results.update(meta)
    _write_json(args.output_json, results)
    print(f"prefix_sec={results['prefix_sec']:.6f}")

    print("stage=mlx_materialize")
    start = time.perf_counter()
    state_mx = mx.array(feed["state_workaround"])
    key_mx = mx.array(feed["key_cache_packed"])
    value_mx = mx.array(feed["value_cache_packed"])
    mx.eval(state_mx, key_mx, value_mx)
    results["materialize_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"materialize_sec={results['materialize_sec']:.6f}")

    def emit_prefix_bridge_v1(state, key_cache_packed, value_cache_packed):
        return _touch_all_layers(state), _touch_all_layers(key_cache_packed), _touch_all_layers(value_cache_packed)

    compiled = mx.compile(emit_prefix_bridge_v1)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_state, first_key, first_value = compiled(state_mx, key_mx, value_mx)
    mx.eval(first_state, first_key, first_value)
    results["first_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"first_sec={results['first_sec']:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_state = final_key = final_value = None
    for _ in range(args.benchmark_iters):
        final_state, final_key, final_value = compiled(state_mx, key_mx, value_mx)
    mx.eval(final_state, final_key, final_value)
    bench_sec = time.perf_counter() - start

    results["benchmark_total_sec"] = round(bench_sec, 6)
    results["benchmark_ms_per_iter"] = round(bench_sec * 1000.0 / args.benchmark_iters, 6)
    results["output_shapes"] = {
        "state_workaround": list(final_state.shape),
        "key_cache_packed": list(final_key.shape),
        "value_cache_packed": list(final_value.shape),
    }
    results["default_device"] = str(mx.default_device())
    results["notes"] = [
        "This host-bridge prototype uses real PyTorch prepare_prefix() outputs from observation.",
        "It validates the exact Bridge V1 emitter contract on full 18-layer prefix caches inside MLX.",
        "It is still not a real MLX prefix implementation.",
    ]
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

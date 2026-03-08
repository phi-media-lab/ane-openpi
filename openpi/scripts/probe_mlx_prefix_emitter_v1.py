import dataclasses
import json
import pathlib
import time

import mlx.core as mx
import numpy as np
import tyro


@dataclasses.dataclass(frozen=True)
class Args:
    feed_npz: str = "artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_v1.npz"
    benchmark_iters: int = 20
    output_json: str | None = "artifacts/quality/mlx_prefix_emitter_v1_probe.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _touch_all_layers(x: mx.array) -> mx.array:
    # Force the compiled graph to depend on every layer without changing the value.
    return x + 0.0 * mx.sum(x, axis=tuple(range(x.ndim)), keepdims=True).astype(x.dtype)


def main(args: Args) -> None:
    feed_path = pathlib.Path(args.feed_npz).resolve()
    with np.load(feed_path, allow_pickle=False) as data:
        feed = {name: np.array(data[name], copy=True) for name in data.files}

    required = {"state_workaround", "key_cache_packed", "value_cache_packed"}
    missing = sorted(required.difference(feed))
    if missing:
        raise ValueError(f"Emitter V1 probe requires feed keys: {missing}")

    state_np = feed["state_workaround"]
    key_np = feed["key_cache_packed"]
    value_np = feed["value_cache_packed"]

    print("stage=mlx_materialize")
    start = time.perf_counter()
    state_mx = mx.array(state_np)
    key_mx = mx.array(key_np)
    value_mx = mx.array(value_np)
    mx.eval(state_mx, key_mx, value_mx)
    materialize_sec = time.perf_counter() - start
    print(f"materialize_sec={materialize_sec:.6f}")

    def emit_prefix_bridge_v1(state, key_cache_packed, value_cache_packed):
        state_out = _touch_all_layers(state)
        key_out = _touch_all_layers(key_cache_packed)
        value_out = _touch_all_layers(value_cache_packed)
        return state_out, key_out, value_out

    compiled = mx.compile(emit_prefix_bridge_v1)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_state, first_key, first_value = compiled(state_mx, key_mx, value_mx)
    mx.eval(first_state, first_key, first_value)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_state = final_key = final_value = None
    for _ in range(args.benchmark_iters):
        final_state, final_key, final_value = compiled(state_mx, key_mx, value_mx)
    mx.eval(final_state, final_key, final_value)
    bench_sec = time.perf_counter() - start

    results = {
        "feed_npz": str(feed_path),
        "default_device": str(mx.default_device()),
        "benchmark_iters": args.benchmark_iters,
        "materialize_sec": round(materialize_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "output_shapes": {
            "state_workaround": list(final_state.shape),
            "key_cache_packed": list(final_key.shape),
            "value_cache_packed": list(final_value.shape),
        },
        "layer_count": int(key_np.shape[0]),
        "prefix_len": int(key_np.shape[-2]),
        "head_dim": int(key_np.shape[-1]),
        "notes": [
            "This is a Bridge V1 emitter skeleton, not a real MLX prefix implementation.",
            "It validates the exact 3-output contract that a future MLX prefix emitter must produce.",
            "The compiled function touches every layer and returns state + packed KV in Bridge V1 layout.",
        ],
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

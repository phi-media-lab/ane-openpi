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
    output_json: str | None = "artifacts/quality/mlx_bridge_v1_probe.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _nbytes(arr: np.ndarray) -> int:
    return int(arr.size * arr.dtype.itemsize)


def main(args: Args) -> None:
    feed_path = pathlib.Path(args.feed_npz).resolve()
    with np.load(feed_path, allow_pickle=False) as data:
        feed = {name: np.array(data[name], copy=True) for name in data.files}

    required = {"x_init", "state_workaround", "key_cache_packed", "value_cache_packed"}
    missing = sorted(required.difference(feed))
    if missing:
        raise ValueError(f"Bridge V1 feed is missing required keys: {missing}")

    cpu_bytes = {name: _nbytes(value) for name, value in feed.items()}

    print("stage=mlx_materialize")
    start = time.perf_counter()
    mlx_feed = {name: mx.array(value) for name, value in feed.items()}
    mx.eval(*mlx_feed.values())
    materialize_sec = time.perf_counter() - start
    print(f"materialize_sec={materialize_sec:.6f}")

    def passthrough(x_init, state, key_cache, value_cache):
        state_scalar = mx.sum(state).astype(x_init.dtype)
        kv_scalar = (mx.sum(key_cache) + mx.sum(value_cache)).astype(x_init.dtype)
        # Keep the full Bridge V1 boundary alive in one compiled call.
        return x_init + 0.0 * state_scalar + 0.0 * kv_scalar

    compiled = mx.compile(passthrough)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_out = compiled(
        mlx_feed["x_init"],
        mlx_feed["state_workaround"],
        mlx_feed["key_cache_packed"],
        mlx_feed["value_cache_packed"],
    )
    mx.eval(first_out)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_out = None
    for _ in range(args.benchmark_iters):
        final_out = compiled(
            mlx_feed["x_init"],
            mlx_feed["state_workaround"],
            mlx_feed["key_cache_packed"],
            mlx_feed["value_cache_packed"],
        )
    mx.eval(final_out)
    bench_sec = time.perf_counter() - start

    results = {
        "feed_npz": str(feed_path),
        "default_device": str(mx.default_device()),
        "benchmark_iters": args.benchmark_iters,
        "materialize_sec": round(materialize_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "feed_shapes": {name: list(value.shape) for name, value in feed.items()},
        "feed_dtypes": {name: str(value.dtype) for name, value in feed.items()},
        "feed_bytes": cpu_bytes,
        "total_feed_bytes": int(sum(cpu_bytes.values())),
        "output_shape": list(final_out.shape) if final_out is not None else None,
        "notes": [
            "This probe does not implement prefix generation in MLX.",
            "It verifies that the full Bridge V1 dynamic tensor boundary can be materialized and passed through a compiled MLX kernel.",
        ],
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

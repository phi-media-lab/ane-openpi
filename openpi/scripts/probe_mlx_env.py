import dataclasses
import json
import pathlib
import time

import mlx.core as mx
import tyro


@dataclasses.dataclass(frozen=True)
class Args:
    shape: tuple[int, int, int] = (1, 50, 32)
    steps: int = 8
    benchmark_iters: int = 10
    output_json: str | None = None


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def main(args: Args) -> None:
    def kernel(x):
        for _ in range(args.steps):
            x = x + 0.1 * mx.tanh(x)
        return x

    compiled = mx.compile(kernel)
    x = mx.random.normal(args.shape)

    start = time.perf_counter()
    y = compiled(x)
    mx.eval(y)
    first_sec = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(args.benchmark_iters):
        y = compiled(x)
    mx.eval(y)
    bench_sec = time.perf_counter() - start

    results = {
        "default_device": str(mx.default_device()),
        "shape": list(args.shape),
        "steps": args.steps,
        "benchmark_iters": args.benchmark_iters,
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

import dataclasses
import json
import pathlib
import time
from typing import Literal

import coremltools as ct
import numpy as np
import tyro


DEFAULT_E5RT_CACHE_DIR = (
    pathlib.Path.home() / "Library" / "Caches" / "org.python.python" / "com.apple.e5rt.e5bundlecache"
)


@dataclasses.dataclass(frozen=True)
class Args:
    model_path: str
    compute_unit: Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"] = "cpu_and_ne"
    seed: int = 0
    input_fill: Literal["zeros", "ones", "normal"] = "normal"
    warmup_iters: int = 0
    benchmark_iters: int = 3
    output_json: str | None = None
    e5rt_cache_dir: str = str(DEFAULT_E5RT_CACHE_DIR)


def _compute_unit(name: str) -> ct.ComputeUnit:
    mapping = {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }
    return mapping[name]


def _dir_size_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _spec_shape_to_tuple(spec) -> tuple[int, ...]:
    fixed_shape = tuple(int(dim) for dim in spec.type.multiArrayType.shape)
    if fixed_shape:
        return fixed_shape

    dims = []
    for dim in spec.type.multiArrayType.shapeRange.sizeRanges:
        if dim.upperBound > 0:
            dims.append(int(dim.upperBound))
        elif dim.lowerBound > 0:
            dims.append(int(dim.lowerBound))
        else:
            raise ValueError(f"Unsupported symbolic dimension range: {dim}")
    return tuple(dims)


def _make_feed(mlmodel: ct.models.MLModel, *, seed: int, input_fill: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feed: dict[str, np.ndarray] = {}
    for spec in mlmodel.get_spec().description.input:
        shape = _spec_shape_to_tuple(spec)
        data_type = spec.type.multiArrayType.dataType
        if data_type in (
            ct.proto.FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.FLOAT32,
            ct.proto.FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.FLOAT16,
            ct.proto.FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.DOUBLE,
        ):
            dtype = np.float32
            if input_fill == "zeros":
                value = np.zeros(shape, dtype=dtype)
            elif input_fill == "ones":
                value = np.ones(shape, dtype=dtype)
            else:
                value = rng.standard_normal(shape, dtype=dtype)
        else:
            dtype = np.int32
            if input_fill == "zeros":
                value = np.zeros(shape, dtype=dtype)
            elif input_fill == "ones":
                value = np.ones(shape, dtype=dtype)
            else:
                value = rng.integers(low=0, high=16, size=shape, dtype=dtype)
        feed[spec.name] = value
    return feed


def _result_base(args: Args, model_path: pathlib.Path, cache_dir: pathlib.Path) -> dict[str, object]:
    return {
        "model_path": str(model_path.resolve()),
        "compute_unit": args.compute_unit,
        "seed": args.seed,
        "input_fill": args.input_fill,
        "warmup_iters": args.warmup_iters,
        "benchmark_iters": args.benchmark_iters,
        "e5rt_cache_dir": str(cache_dir),
    }


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def main(args: Args) -> None:
    model_path = pathlib.Path(args.model_path)
    cache_dir = pathlib.Path(args.e5rt_cache_dir)
    results = _result_base(args, model_path, cache_dir)

    cache_before = _dir_size_bytes(cache_dir)
    results["cache_bytes_before"] = cache_before
    _write_json(args.output_json, results)

    load_start = time.perf_counter()
    mlmodel = ct.models.MLModel(str(model_path), compute_units=_compute_unit(args.compute_unit))
    load_sec = time.perf_counter() - load_start
    results["load_sec"] = round(load_sec, 6)
    results["inputs"] = [
        {"name": spec.name, "shape": list(_spec_shape_to_tuple(spec))}
        for spec in mlmodel.get_spec().description.input
    ]
    results["outputs"] = [spec.name for spec in mlmodel.get_spec().description.output]
    results["cache_bytes_after_load"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=load load_sec={load_sec:.6f}")

    feed = _make_feed(mlmodel, seed=args.seed, input_fill=args.input_fill)
    results["feed_shapes"] = {name: list(value.shape) for name, value in feed.items()}
    _write_json(args.output_json, results)

    first_start = time.perf_counter()
    first_out = mlmodel.predict(feed)
    first_predict_sec = time.perf_counter() - first_start
    results["first_predict_sec"] = round(first_predict_sec, 6)
    results["first_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in first_out.items()}
    results["cache_bytes_after_first_predict"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=first_predict first_predict_sec={first_predict_sec:.6f}")

    if args.warmup_iters > 0:
        warmup_start = time.perf_counter()
        for _ in range(args.warmup_iters):
            _ = mlmodel.predict(feed)
        warmup_sec = time.perf_counter() - warmup_start
        results["warmup_total_sec"] = round(warmup_sec, 6)
        results["warmup_ms_per_iter"] = round(warmup_sec * 1000.0 / args.warmup_iters, 6)
        _write_json(args.output_json, results)
        print(f"stage=warmup warmup_total_sec={warmup_sec:.6f}")

    bench_start = time.perf_counter()
    for _ in range(args.benchmark_iters):
        final_out = mlmodel.predict(feed)
    benchmark_sec = time.perf_counter() - bench_start
    results["benchmark_total_sec"] = round(benchmark_sec, 6)
    results["benchmark_ms_per_iter"] = round(benchmark_sec * 1000.0 / args.benchmark_iters, 6)
    results["final_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in final_out.items()}
    results["cache_bytes_after_benchmark"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=benchmark benchmark_total_sec={benchmark_sec:.6f}")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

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
    compiled_model_path: str | None = None
    feed_npz: str | None = None
    compute_unit: Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"] = "cpu_only"
    seed: int = 0
    input_fill: Literal["zeros", "ones", "normal"] = "normal"
    warmup_iters: int = 0
    benchmark_iters: int = 3
    force_recompile: bool = False
    skip_predict: bool = False
    output_json: str | None = None
    e5rt_cache_dir: str = str(DEFAULT_E5RT_CACHE_DIR)


def _compute_unit(name: str) -> ct.ComputeUnit:
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


def _dir_size_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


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


def _make_feed(spec_inputs, *, seed: int, input_fill: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feed: dict[str, np.ndarray] = {}
    for spec in spec_inputs:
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


def main(args: Args) -> None:
    model_path = pathlib.Path(args.model_path).resolve()
    cache_dir = pathlib.Path(args.e5rt_cache_dir)
    source_model = ct.models.MLModel(str(model_path), skip_model_load=True)
    spec = source_model.get_spec()

    compiled_path = pathlib.Path(args.compiled_model_path).resolve() if args.compiled_model_path else model_path.with_suffix(".mlmodelc")
    if compiled_path.suffix != ".mlmodelc":
        compiled_path = compiled_path.with_suffix(".mlmodelc")

    results: dict[str, object] = {
        "model_path": str(model_path),
        "compiled_model_path": str(compiled_path),
        "feed_npz": args.feed_npz,
        "compute_unit": args.compute_unit,
        "seed": args.seed,
        "input_fill": args.input_fill,
        "warmup_iters": args.warmup_iters,
        "benchmark_iters": args.benchmark_iters,
        "force_recompile": args.force_recompile,
        "skip_predict": args.skip_predict,
        "e5rt_cache_dir": str(cache_dir),
        "inputs": [{"name": s.name, "shape": list(_spec_shape_to_tuple(s))} for s in spec.description.input],
        "outputs": [s.name for s in spec.description.output],
        "cache_bytes_before": _dir_size_bytes(cache_dir),
    }
    _write_json(args.output_json, results)

    compile_needed = args.force_recompile or not compiled_path.exists()
    results["compile_needed"] = compile_needed
    if compile_needed:
        compiled_path.parent.mkdir(parents=True, exist_ok=True)
        compile_start = time.perf_counter()
        compiled_result = pathlib.Path(ct.models.utils.compile_model(str(model_path), str(compiled_path))).resolve()
        compile_sec = time.perf_counter() - compile_start
        results["compile_sec"] = round(compile_sec, 6)
        results["compiled_model_path"] = str(compiled_result)
    else:
        results["compile_sec"] = 0.0
    results["cache_bytes_after_compile"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=compile compile_needed={compile_needed} compile_sec={results['compile_sec']:.6f}")

    load_start = time.perf_counter()
    compiled_model = ct.models.CompiledMLModel(str(compiled_path), compute_units=_compute_unit(args.compute_unit))
    load_sec = time.perf_counter() - load_start
    results["load_sec"] = round(load_sec, 6)
    results["cache_bytes_after_load"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=load load_sec={load_sec:.6f}")

    if args.skip_predict:
        print(json.dumps(results, indent=2))
        return

    if args.feed_npz is not None:
        feed_path = pathlib.Path(args.feed_npz).resolve()
        with np.load(feed_path, allow_pickle=False) as data:
            full_feed = {name: np.array(data[name], copy=True) for name in data.files}
        missing_inputs = [spec.name for spec in spec.description.input if spec.name not in full_feed]
        if missing_inputs:
            raise ValueError(f"Precomputed feed is missing model inputs: {missing_inputs}")
        feed = {spec.name: full_feed[spec.name] for spec in spec.description.input}
        results["feed_source"] = "precomputed_npz"
        results["feed_keys"] = sorted(full_feed.keys())
    else:
        feed = _make_feed(spec.description.input, seed=args.seed, input_fill=args.input_fill)
        results["feed_source"] = "generated"
    results["feed_shapes"] = {name: list(value.shape) for name, value in feed.items()}
    _write_json(args.output_json, results)

    first_start = time.perf_counter()
    first_out = compiled_model.predict(feed)
    first_predict_sec = time.perf_counter() - first_start
    results["first_predict_sec"] = round(first_predict_sec, 6)
    results["first_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in first_out.items()}
    results["cache_bytes_after_first_predict"] = _dir_size_bytes(cache_dir)
    _write_json(args.output_json, results)
    print(f"stage=first_predict first_predict_sec={first_predict_sec:.6f}")

    if args.warmup_iters > 0:
        warmup_start = time.perf_counter()
        for _ in range(args.warmup_iters):
            _ = compiled_model.predict(feed)
        warmup_sec = time.perf_counter() - warmup_start
        results["warmup_total_sec"] = round(warmup_sec, 6)
        results["warmup_ms_per_iter"] = round(warmup_sec * 1000.0 / args.warmup_iters, 6)
        _write_json(args.output_json, results)
        print(f"stage=warmup warmup_total_sec={warmup_sec:.6f}")

    bench_start = time.perf_counter()
    for _ in range(args.benchmark_iters):
        final_out = compiled_model.predict(feed)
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

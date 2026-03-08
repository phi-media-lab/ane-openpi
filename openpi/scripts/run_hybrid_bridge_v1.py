import dataclasses
import json
import pathlib
import time

import coremltools as ct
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
    """Run the Bridge V1 path: prepare_prefix -> packed_const_aux feed -> ANE/Core ML rollout8."""

    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.mlpackage"
    compiled_model_path: str | None = None
    observation_path: str | None = None
    device: str = "cpu"
    prefix_mode: str = "observation"
    export_precision: str = "float16"
    compute_unit: str = "cpu_and_ne"
    seed: int = 0
    warmup_iters: int = 1
    benchmark_iters: int = 3
    feed_npz: str | None = None
    save_feed_npz: str | None = None
    output_json: str | None = None


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _compute_unit(name: str) -> ct.ComputeUnit:
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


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


def _build_bridge_v1_feed(
    model: pi0_pytorch.PI0Pytorch,
    observation,
    *,
    device: torch.device,
    prefix_mode: str,
    export_precision: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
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
        "model_path": str(pathlib.Path(args.model_path).resolve()),
        "compiled_model_path": str(pathlib.Path(args.compiled_model_path).resolve()) if args.compiled_model_path else None,
        "observation_path": args.observation_path,
        "device": args.device,
        "prefix_mode": args.prefix_mode,
        "export_precision": args.export_precision,
        "compute_unit": args.compute_unit,
        "seed": args.seed,
        "warmup_iters": args.warmup_iters,
        "benchmark_iters": args.benchmark_iters,
        "feed_npz": args.feed_npz,
        "save_feed_npz": args.save_feed_npz,
    }
    _write_json(args.output_json, results)

    if args.feed_npz is not None:
        with np.load(pathlib.Path(args.feed_npz).resolve(), allow_pickle=False) as data:
            feed = {name: np.array(data[name], copy=True) for name in data.files}
        results["feed_source"] = "precomputed_npz"
        results["feed_shapes"] = {key: list(value.shape) for key, value in feed.items()}
        _write_json(args.output_json, results)
    else:
        device = torch.device(args.device)
        start = time.perf_counter()
        train_config, model = _load_model(args)
        results["load_sec"] = round(time.perf_counter() - start, 6)
        _write_json(args.output_json, results)
        print(f"stage=load_model load_sec={results['load_sec']:.6f}")

        if args.export_precision == "float32":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
            model = model.float()
        elif args.export_precision == "float16":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("float16")
            model = model.half()
        model = model.to(device)
        model.eval()

        if args.observation_path is not None:
            observation = observation_io.load_observation_npz(args.observation_path, device)
        else:
            observation = observation_io.build_fake_observation(train_config.model, 1, device)

        feed, meta = _build_bridge_v1_feed(
            model,
            observation,
            device=device,
            prefix_mode=args.prefix_mode,
            export_precision=args.export_precision,
            seed=args.seed,
        )
        results.update(meta)
        results["feed_source"] = "runtime_prepare_prefix"
        _write_json(args.output_json, results)
        print(f"stage=prepare_prefix prefix_sec={results['prefix_sec']:.6f}")

        if args.save_feed_npz is not None:
            out_npz = pathlib.Path(args.save_feed_npz).resolve()
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_npz, **feed)
            results["saved_feed_npz"] = str(out_npz)
            results["saved_feed_npz_bytes"] = out_npz.stat().st_size
            _write_json(args.output_json, results)

    model_path = pathlib.Path(args.model_path).resolve()
    compiled_path = pathlib.Path(args.compiled_model_path).resolve() if args.compiled_model_path else model_path.with_suffix(".mlmodelc")
    if compiled_path.suffix != ".mlmodelc":
        compiled_path = compiled_path.with_suffix(".mlmodelc")

    if not compiled_path.exists():
        compile_start = time.perf_counter()
        compiled_result = pathlib.Path(ct.models.utils.compile_model(str(model_path), str(compiled_path))).resolve()
        results["compile_sec"] = round(time.perf_counter() - compile_start, 6)
        compiled_path = compiled_result
        results["compiled_model_path"] = str(compiled_path)
        _write_json(args.output_json, results)
        print(f"stage=compile compile_sec={results['compile_sec']:.6f}")
    else:
        results["compile_sec"] = 0.0
        results["compiled_model_path"] = str(compiled_path)
        _write_json(args.output_json, results)

    load_start = time.perf_counter()
    compiled_model = ct.models.CompiledMLModel(str(compiled_path), compute_units=_compute_unit(args.compute_unit))
    results["runtime_load_sec"] = round(time.perf_counter() - load_start, 6)
    _write_json(args.output_json, results)
    print(f"stage=load runtime_load_sec={results['runtime_load_sec']:.6f}")

    source_model = ct.models.MLModel(str(model_path), skip_model_load=True)
    input_names = [spec.name for spec in source_model.get_spec().description.input]
    missing = [name for name in input_names if name not in feed]
    if missing:
        raise ValueError(f"Bridge V1 feed is missing model inputs: {missing}")
    runtime_feed = {name: feed[name] for name in input_names}

    first_start = time.perf_counter()
    first_out = compiled_model.predict(runtime_feed)
    results["first_predict_sec"] = round(time.perf_counter() - first_start, 6)
    results["first_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in first_out.items()}
    _write_json(args.output_json, results)
    print(f"stage=first_predict first_predict_sec={results['first_predict_sec']:.6f}")

    if args.warmup_iters > 0:
        warmup_start = time.perf_counter()
        for _ in range(args.warmup_iters):
            _ = compiled_model.predict(runtime_feed)
        results["warmup_total_sec"] = round(time.perf_counter() - warmup_start, 6)
        results["warmup_ms_per_iter"] = round(results["warmup_total_sec"] * 1000.0 / args.warmup_iters, 6)
        _write_json(args.output_json, results)

    bench_start = time.perf_counter()
    final_out = None
    for _ in range(args.benchmark_iters):
        final_out = compiled_model.predict(runtime_feed)
    total_ms = (time.perf_counter() - bench_start) * 1000.0
    results["benchmark_total_ms"] = round(total_ms, 6)
    results["benchmark_ms_per_iter"] = round(total_ms / args.benchmark_iters, 6)
    if final_out is not None:
        results["final_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in final_out.items()}
    _write_json(args.output_json, results)
    print(f"stage=benchmark benchmark_ms_per_iter={results['benchmark_ms_per_iter']:.6f}")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

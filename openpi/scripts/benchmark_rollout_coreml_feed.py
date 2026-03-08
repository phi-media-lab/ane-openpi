import dataclasses
import json
import pathlib
import time
from typing import Literal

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
    """Benchmark a rollout Core ML package with a real prefix feed built once from PyTorch."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage"
    feed_npz: str | None = None
    device: str = "cpu"
    observation_path: str | None = None
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "observation"
    export_precision: Literal["float32", "bfloat16"] = "float32"
    seed: int = 0
    warmup_iters: int = 1
    benchmark_iters: int = 3
    compute_units: tuple[Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"], ...] = (
        "cpu_only",
        "cpu_and_ne",
    )
    output_json: str | None = None


def _compute_unit(name: str) -> ct.ComputeUnit:
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Expected converted PyTorch weights at {weight_path}. "
                "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
            )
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
    if export_precision != "float32":
        return flat_ctx
    return suffix_step_export.FlatPrefixContext(
        prefix_pad_masks=flat_ctx.prefix_pad_masks,
        prefix_offsets=flat_ctx.prefix_offsets,
        state=flat_ctx.state.to(dtype=torch.float32),
        key_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.key_cache),
        value_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.value_cache),
    )


def _build_feed(x_init: torch.Tensor, flat_ctx: suffix_step_export.FlatPrefixContext, input_names: list[str]) -> dict[str, object]:
    full_feed = {
        "x_init": x_init.detach().cpu().numpy(),
        "prefix_pad_masks": flat_ctx.prefix_pad_masks.detach().cpu().numpy().astype("int32"),
        "prefix_offsets": flat_ctx.prefix_offsets.detach().cpu().numpy().astype("int32"),
        "state_workaround": flat_ctx.state.detach().cpu().numpy(),
        "state": flat_ctx.state.detach().cpu().numpy(),
    }
    for idx, tensor in enumerate(flat_ctx.key_cache):
        full_feed[f"key_cache_{idx}"] = tensor.detach().cpu().numpy()
    for idx, tensor in enumerate(flat_ctx.value_cache):
        full_feed[f"value_cache_{idx}"] = tensor.detach().cpu().numpy()
    missing = [name for name in input_names if name not in full_feed]
    if missing:
        raise ValueError(f"Missing Core ML inputs: {missing}")
    return {name: full_feed[name] for name in input_names}


def main(args: Args) -> None:
    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "model_path": args.model_path,
        "feed_npz": args.feed_npz,
        "observation_path": args.observation_path,
        "prefix_mode": args.prefix_mode,
        "warmup_iters": args.warmup_iters,
        "benchmark_iters": args.benchmark_iters,
    }
    _write_json(args.output_json, results)

    if args.feed_npz is None:
        device = torch.device(args.device)
        start = time.perf_counter()
        train_config, model = _load_model(args)
        load_sec = time.perf_counter() - start
        results["load_sec"] = round(load_sec, 6)
        _write_json(args.output_json, results)
        print(f"stage=load_model load_sec={load_sec:.6f}")

        if args.export_precision == "float32":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
            model = model.float()
        model = model.to(device)
        model.eval()

        if args.observation_path is not None:
            observation = observation_io.load_observation_npz(args.observation_path, device)
        else:
            observation = observation_io.build_fake_observation(train_config.model, args.batch_size, device)

        images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, args.prefix_mode)
        start = time.perf_counter()
        prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
        prefix_sec = time.perf_counter() - start
        results["prefix_sec"] = round(prefix_sec, 6)
        _write_json(args.output_json, results)
        print(f"stage=prepare_prefix prefix_sec={prefix_sec:.6f}")

        flat_ctx = _cast_flat_ctx(suffix_step_export.flatten_prefix_context(prefix_ctx), args.export_precision)
        results["prefix_len"] = int(flat_ctx.prefix_pad_masks.shape[1])
        results["num_layers"] = flat_ctx.num_layers
        _write_json(args.output_json, results)

        torch.manual_seed(args.seed)
        x_init = model.sample_noise(
            (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
            device,
        )
        if args.export_precision == "float32":
            x_init = x_init.to(dtype=torch.float32)
        precomputed_feed = _build_feed(x_init, flat_ctx, ["x_init", "prefix_pad_masks", "prefix_offsets", "state_workaround", *[f"key_cache_{i}" for i in range(flat_ctx.num_layers)], *[f"value_cache_{i}" for i in range(flat_ctx.num_layers)]])
    else:
        results["feed_source"] = "precomputed_npz"
        feed_path = pathlib.Path(args.feed_npz).resolve()
        with np.load(feed_path, allow_pickle=False) as data:
            precomputed_feed = {name: np.array(data[name], copy=True) for name in data.files}
        results["feed_keys"] = sorted(precomputed_feed.keys())
        if "prefix_pad_masks" in precomputed_feed:
            results["prefix_len"] = int(precomputed_feed["prefix_pad_masks"].shape[1])
        num_layers = len([name for name in precomputed_feed if name.startswith("key_cache_")])
        results["num_layers"] = num_layers
        _write_json(args.output_json, results)

    for compute_unit_name in args.compute_units:
        cu_result: dict[str, object] = {}
        results[compute_unit_name] = cu_result
        _write_json(args.output_json, results)
        print(f"stage=coreml_load compute_unit={compute_unit_name}")

        start = time.perf_counter()
        mlmodel = ct.models.MLModel(args.model_path, compute_units=_compute_unit(compute_unit_name))
        load_runtime_sec = time.perf_counter() - start
        input_names = [spec.name for spec in mlmodel.get_spec().description.input]
        output_names = [spec.name for spec in mlmodel.get_spec().description.output]
        if len(output_names) != 1:
            raise ValueError(f"Expected one rollout output, got outputs={output_names}")
        missing = [name for name in input_names if name not in precomputed_feed]
        if missing:
            raise ValueError(f"Precomputed feed is missing model inputs: {missing}")
        feed = {name: precomputed_feed[name] for name in input_names}

        cu_result["runtime_load_sec"] = round(load_runtime_sec, 6)
        cu_result["input_names"] = input_names
        _write_json(args.output_json, results)

        start = time.perf_counter()
        first_out = mlmodel.predict(feed)[output_names[0]]
        first_predict_sec = time.perf_counter() - start
        cu_result["first_predict_sec"] = round(first_predict_sec, 6)
        cu_result["first_output_shape"] = list(first_out.shape)
        _write_json(args.output_json, results)
        print(f"stage=first_predict compute_unit={compute_unit_name} first_predict_sec={first_predict_sec:.6f}")

        for _ in range(args.warmup_iters):
            _ = mlmodel.predict(feed)

        start = time.perf_counter()
        final_out = None
        for _ in range(args.benchmark_iters):
            final_out = mlmodel.predict(feed)[output_names[0]]
        total_ms = (time.perf_counter() - start) * 1000.0
        assert final_out is not None
        cu_result["ms_per_iter"] = round(total_ms / args.benchmark_iters, 6)
        cu_result["benchmark_total_ms"] = round(total_ms, 6)
        cu_result["final_output_shape"] = list(final_out.shape)
        _write_json(args.output_json, results)
        print(f"stage=benchmark compute_unit={compute_unit_name} ms_per_iter={total_ms / args.benchmark_iters:.6f}")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

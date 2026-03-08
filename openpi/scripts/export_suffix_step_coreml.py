import dataclasses
import json
import pathlib
import time
from typing import Literal

import jax
import numpy as np
import torch
import tyro

from openpi.models import model as _model
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Export the isolated suffix_step as a tensor-only subgraph for Core ML or TorchScript."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    device: str = "cpu"
    batch_size: int = 1
    observation_path: str | None = None
    prefix_mode: Literal["observation", "text_only"] = "text_only"
    prefix_binding: Literal["flat_inputs", "frozen_prefix", "packed_inputs", "packed_inputs_const_aux"] = "flat_inputs"
    export_target: Literal["suffix_step", "rollout"] = "suffix_step"
    rollout_steps: int = 5
    export_format: Literal["torchscript", "coreml"] = "torchscript"
    export_precision: Literal["float16", "float32", "bfloat16"] = "float32"
    output_path: str = "artifacts/suffix_step.ts"
    metadata_path: str | None = None
    progress_path: str | None = None


def _to_torch(tree, device: torch.device):
    return jax.tree.map(lambda x: torch.from_numpy(np.array(x, copy=True)).to(device), tree)


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = pathlib.Path(download.maybe_download(args.checkpoint_dir))
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Expected a converted PyTorch checkpoint at {weight_path}. "
                "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
            )
        model = train_config.model.load_pytorch(train_config, str(weight_path))
    return train_config, model


def _build_fake_observation(model_config: _model.BaseModelConfig, batch_size: int, device: torch.device):
    fake_obs = model_config.fake_obs(batch_size).to_dict()
    for key, image in fake_obs["image"].items():
        fake_obs["image"][key] = np.full(image.shape, 255, dtype=np.uint8)
    fake_obs.pop("tokenized_prompt", None)
    fake_obs.pop("tokenized_prompt_mask", None)
    return _model.Observation.from_dict(_to_torch(fake_obs, device))


def _prepare_prefix_inputs(
    model: pi0_pytorch.PI0Pytorch,
    observation: _model.Observation[torch.Tensor],
    device: torch.device,
    prefix_mode: str,
):
    if prefix_mode == "observation":
        return model._preprocess_observation(observation, train=False)  # noqa: SLF001

    batch_size = observation.state.shape[0]
    lang_tokens = torch.ones((batch_size, model.config.max_token_len), dtype=torch.long, device=device)
    lang_masks = torch.zeros((batch_size, model.config.max_token_len), dtype=torch.bool, device=device)
    lang_masks[:, 0] = True
    return [], [], lang_tokens, lang_masks, observation.state


def _build_example_inputs(
    model: pi0_pytorch.PI0Pytorch,
    observation: _model.Observation[torch.Tensor],
    *,
    device: torch.device,
    prefix_mode: str,
):
    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, prefix_mode)
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)
    x_t = model.sample_noise((observation.state.shape[0], model.config.action_horizon, model.config.action_dim), device)
    timestep = torch.ones((observation.state.shape[0],), dtype=torch.float32, device=device)
    return flat_ctx, x_t, timestep


def _cast_flat_ctx(flat_ctx: suffix_step_export.FlatPrefixContext, dtype: torch.dtype):
    return suffix_step_export.FlatPrefixContext(
        prefix_pad_masks=flat_ctx.prefix_pad_masks,
        prefix_offsets=flat_ctx.prefix_offsets,
        state=flat_ctx.state.to(dtype=dtype),
        key_cache=tuple(t.to(dtype=dtype) for t in flat_ctx.key_cache),
        value_cache=tuple(t.to(dtype=dtype) for t in flat_ctx.value_cache),
    )


def _write_metadata(metadata_path: pathlib.Path, flat_ctx: suffix_step_export.FlatPrefixContext) -> None:
    packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
    metadata = {
        "num_layers": flat_ctx.num_layers,
        "prefix_pad_masks_shape": list(flat_ctx.prefix_pad_masks.shape),
        "prefix_offsets_shape": list(flat_ctx.prefix_offsets.shape),
        "state_shape": list(flat_ctx.state.shape),
        "key_cache_shapes": [list(t.shape) for t in flat_ctx.key_cache],
        "value_cache_shapes": [list(t.shape) for t in flat_ctx.value_cache],
        "packed_key_cache_shape": list(packed_key_cache.shape),
        "packed_value_cache_shape": list(packed_value_cache.shape),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2))


def _write_progress(progress_path: pathlib.Path | None, payload: dict[str, object]) -> None:
    if progress_path is None:
        return
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps(payload, indent=2) + "\n")


def _export_torchscript(wrapper: torch.nn.Module, example_args: tuple[torch.Tensor, ...], output_path: pathlib.Path) -> None:
    traced = torch.jit.trace(wrapper, example_args, check_trace=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))


def _export_coreml(
    wrapper: torch.nn.Module,
    example_args: tuple[torch.Tensor, ...],
    output_path: pathlib.Path,
    *,
    input_names: list[str],
) -> None:
    try:
        import coremltools as ct
    except ImportError as exc:
        raise ImportError(
            "coremltools is not installed. Install it in the active environment before using --export-format coreml."
        ) from exc

    traced = torch.jit.trace(wrapper, example_args, check_trace=False)
    inputs = []
    uses_fp16_inputs = False
    for name, tensor in zip(input_names, example_args, strict=True):
        if tensor.dtype == torch.float16:
            dtype = np.float16
            uses_fp16_inputs = True
        elif tensor.dtype in (torch.float32, torch.bfloat16):
            dtype = np.float32
        else:
            dtype = np.int32
        inputs.append(ct.TensorType(name=name, shape=tensor.shape, dtype=dtype))

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=inputs,
        outputs=[ct.TensorType(name="v_t")],
        minimum_deployment_target=ct.target.macOS13 if uses_fp16_inputs else None,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))


def main(args: Args) -> None:
    started_at = time.perf_counter()
    progress_path = pathlib.Path(args.progress_path) if args.progress_path else None
    progress: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "device": args.device,
        "observation_path": args.observation_path,
        "prefix_mode": args.prefix_mode,
        "prefix_binding": args.prefix_binding,
        "export_target": args.export_target,
        "rollout_steps": args.rollout_steps,
        "export_format": args.export_format,
        "export_precision": args.export_precision,
        "output_path": args.output_path,
        "metadata_path": args.metadata_path,
        "stage": "start",
    }
    _write_progress(progress_path, progress)

    def mark(stage: str, **kwargs: object) -> None:
        progress["stage"] = stage
        progress["elapsed_sec"] = round(time.perf_counter() - started_at, 6)
        progress.update(kwargs)
        _write_progress(progress_path, progress)
        print(f"stage={stage} elapsed_sec={progress['elapsed_sec']:.6f}", flush=True)

    device = torch.device(args.device)
    mark("before_load_model")
    train_config, model = _load_model(args)
    mark("after_load_model")
    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    elif args.export_precision == "float16":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float16")
        model = model.half()
    model = model.to(device)
    model.eval()
    mark("after_prepare_model")

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, device)
    else:
        observation = _build_fake_observation(train_config.model, args.batch_size, device)
    mark("after_load_observation")
    flat_ctx, x_t, timestep = _build_example_inputs(model, observation, device=device, prefix_mode=args.prefix_mode)
    mark(
        "after_build_example_inputs",
        num_layers=flat_ctx.num_layers,
        prefix_pad_masks_shape=list(flat_ctx.prefix_pad_masks.shape),
        state_shape=list(flat_ctx.state.shape),
    )
    if args.export_precision == "float32":
        flat_ctx = _cast_flat_ctx(flat_ctx, torch.float32)
        x_t = x_t.to(dtype=torch.float32)
        timestep = timestep.to(dtype=torch.float32)
    elif args.export_precision == "float16":
        flat_ctx = _cast_flat_ctx(flat_ctx, torch.float16)
        x_t = x_t.to(dtype=torch.float16)
        timestep = timestep.to(dtype=torch.float16)
    mark("after_cast_inputs")

    if args.export_target == "suffix_step":
        if args.prefix_binding == "flat_inputs":
            wrapper = suffix_step_export.SuffixStepCoreMLWrapper(model, flat_ctx.num_layers).to(device)
            example_args = flat_ctx.as_wrapper_args(x_t, timestep)
            input_names = ["x_t", "timestep", "prefix_pad_masks", "prefix_offsets", "state"]
            input_names += [f"key_cache_{i}" for i in range(flat_ctx.num_layers)]
            input_names += [f"value_cache_{i}" for i in range(flat_ctx.num_layers)]
        elif args.prefix_binding in {"packed_inputs", "packed_inputs_const_aux"}:
            raise ValueError("packed_inputs and packed_inputs_const_aux are only supported for export_target=rollout.")
        else:
            wrapper = suffix_step_export.FrozenPrefixSuffixStepCoreMLWrapper(model, flat_ctx).to(device)
            example_args = (x_t, timestep)
            input_names = ["x_t", "timestep"]
    else:
        if args.prefix_binding == "frozen_prefix":
            wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, flat_ctx, args.rollout_steps).to(device)
            example_args = (x_t,)
            input_names = ["x_init"]
        elif args.prefix_binding == "packed_inputs":
            wrapper = suffix_step_export.PackedPrefixSuffixRolloutCoreMLWrapper(
                model, flat_ctx.num_layers, args.rollout_steps
            ).to(device)
            packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
            example_args = (
                x_t,
                flat_ctx.prefix_pad_masks,
                flat_ctx.prefix_offsets,
                flat_ctx.state,
                packed_key_cache,
                packed_value_cache,
            )
            input_names = ["x_init", "prefix_pad_masks", "prefix_offsets", "state", "key_cache_packed", "value_cache_packed"]
        elif args.prefix_binding == "packed_inputs_const_aux":
            wrapper = suffix_step_export.PackedPrefixSuffixRolloutConstAuxCoreMLWrapper(
                model, flat_ctx, args.rollout_steps
            ).to(device)
            packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
            example_args = (
                x_t,
                flat_ctx.state,
                packed_key_cache,
                packed_value_cache,
            )
            input_names = ["x_init", "state", "key_cache_packed", "value_cache_packed"]
        else:
            wrapper = suffix_step_export.DynamicPrefixSuffixRolloutCoreMLWrapper(
                model, flat_ctx.num_layers, args.rollout_steps
            ).to(device)
            example_args = (
                x_t,
                flat_ctx.prefix_pad_masks,
                flat_ctx.prefix_offsets,
                flat_ctx.state,
                *flat_ctx.key_cache,
                *flat_ctx.value_cache,
            )
            input_names = ["x_init", "prefix_pad_masks", "prefix_offsets", "state"]
            input_names += [f"key_cache_{i}" for i in range(flat_ctx.num_layers)]
            input_names += [f"value_cache_{i}" for i in range(flat_ctx.num_layers)]
    wrapper.eval()
    output_path = pathlib.Path(args.output_path)

    if args.export_format == "torchscript":
        mark("before_export_torchscript")
        _export_torchscript(wrapper, example_args, output_path)
    else:
        mark("before_export_coreml")
        _export_coreml(wrapper, example_args, output_path, input_names=input_names)
    mark("after_export")

    metadata_path = pathlib.Path(args.metadata_path) if args.metadata_path else output_path.with_suffix(".json")
    _write_metadata(metadata_path, flat_ctx)
    if args.export_target == "rollout":
        metadata = json.loads(metadata_path.read_text())
        metadata["export_target"] = args.export_target
        metadata["rollout_steps"] = args.rollout_steps
        metadata_path.write_text(json.dumps(metadata, indent=2))
    mark("done", metadata_path=str(metadata_path))
    print(f"Exported suffix_step wrapper to {output_path}")
    print(f"Wrote input metadata to {metadata_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))

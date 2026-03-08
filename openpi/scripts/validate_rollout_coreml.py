import dataclasses
import json
from typing import Literal

import coremltools as ct
import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Validate a rollout Core ML package against the PyTorch rollout wrapper."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/rollout5_debug_frozen.mlpackage"
    device: str = "cpu"
    observation_path: str | None = None
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "observation"
    prefix_binding: Literal["frozen_prefix", "flat_inputs"] = "frozen_prefix"
    rollout_steps: int = 5
    export_precision: Literal["float32", "bfloat16"] = "float32"
    compute_unit: Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"] = "all"
    seed: int = 0
    output_json: str | None = None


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


def _compute_unit(name: str) -> ct.ComputeUnit:
    mapping = {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }
    return mapping[name]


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


def _build_full_feed(
    x_init: torch.Tensor,
    flat_ctx: suffix_step_export.FlatPrefixContext,
) -> dict[str, object]:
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
    return full_feed


def main(args: Args) -> None:
    device = torch.device(args.device)
    train_config, model = _load_model(args)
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
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    flat_ctx = _cast_flat_ctx(suffix_step_export.flatten_prefix_context(prefix_ctx), args.export_precision)

    if args.prefix_binding == "frozen_prefix":
        wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, flat_ctx, args.rollout_steps).to(device)
    else:
        wrapper = suffix_step_export.DynamicPrefixSuffixRolloutCoreMLWrapper(
            model,
            flat_ctx.num_layers,
            args.rollout_steps,
        ).to(device)
    wrapper.eval()

    torch.manual_seed(args.seed)
    x_init = model.sample_noise(
        (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
        device,
    )
    if args.export_precision == "float32":
        x_init = x_init.to(dtype=torch.float32)

    with torch.no_grad():
        if args.prefix_binding == "frozen_prefix":
            torch_out = wrapper(x_init).detach().cpu().numpy()
        else:
            torch_out = wrapper(x_init, flat_ctx.prefix_pad_masks, flat_ctx.prefix_offsets, flat_ctx.state, *flat_ctx.key_cache, *flat_ctx.value_cache).detach().cpu().numpy()

    mlmodel = ct.models.MLModel(args.model_path, compute_units=_compute_unit(args.compute_unit))
    input_names = [spec.name for spec in mlmodel.get_spec().description.input]
    output_names = [spec.name for spec in mlmodel.get_spec().description.output]
    if len(output_names) != 1:
        raise ValueError(f"Expected exactly one rollout output, got {output_names}")

    full_feed = _build_full_feed(x_init, flat_ctx)
    missing_inputs = [name for name in input_names if name not in full_feed]
    if missing_inputs:
        raise ValueError(f"Missing Core ML inputs for rollout package: {missing_inputs}")
    coreml_out = mlmodel.predict({name: full_feed[name] for name in input_names})[output_names[0]]
    diff = torch_out - coreml_out
    abs_diff = abs(diff)
    results = {
        "torch_shape": list(torch_out.shape),
        "coreml_shape": list(coreml_out.shape),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "rms_diff": float((diff**2).mean() ** 0.5),
        "rollout_steps": args.rollout_steps,
        "prefix_binding": args.prefix_binding,
        "compute_unit": args.compute_unit,
        "model_path": args.model_path,
        "observation_path": args.observation_path,
    }

    for key, value in results.items():
        print(f"{key}={value}")

    if args.output_json is not None:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main(tyro.cli(Args))

import dataclasses
from typing import Literal

import coremltools as ct
import jax
import numpy as np
import torch
import tyro

from openpi.models import model as _model
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Validate the exported Core ML suffix_step against the PyTorch wrapper output."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/suffix_step_debug.mlpackage"
    device: str = "cpu"
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "text_only"
    prefix_binding: Literal["flat_inputs", "frozen_prefix"] = "flat_inputs"
    export_precision: Literal["float32", "bfloat16"] = "float32"
    compute_unit: Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"] = "all"


def _to_torch(tree, device: torch.device):
    return jax.tree.map(lambda x: torch.from_numpy(np.array(x, copy=True)).to(device), tree)


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = f"{checkpoint_dir}/model.safetensors"
        model = train_config.model.load_pytorch(train_config, weight_path)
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


def _compute_unit(name: str) -> ct.ComputeUnit:
    mapping = {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }
    return mapping[name]


def main(args: Args) -> None:
    device = torch.device(args.device)
    train_config, model = _load_model(args)
    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    model = model.to(device)
    model.eval()

    observation = _build_fake_observation(train_config.model, args.batch_size, device)
    flat_ctx, x_t, timestep = _build_example_inputs(model, observation, device=device, prefix_mode=args.prefix_mode)
    if args.export_precision == "float32":
        flat_ctx = _cast_flat_ctx(flat_ctx, torch.float32)
        x_t = x_t.to(dtype=torch.float32)
        timestep = timestep.to(dtype=torch.float32)

    if args.prefix_binding == "flat_inputs":
        wrapper = suffix_step_export.SuffixStepCoreMLWrapper(model, flat_ctx.num_layers).to(device)
        example_args = flat_ctx.as_wrapper_args(x_t, timestep)
    else:
        wrapper = suffix_step_export.FrozenPrefixSuffixStepCoreMLWrapper(model, flat_ctx).to(device)
        example_args = (x_t, timestep)
    wrapper.eval()
    with torch.no_grad():
        torch_out = wrapper(*example_args).detach().cpu().numpy()

    mlmodel = ct.models.MLModel(args.model_path, compute_units=_compute_unit(args.compute_unit))
    input_names = [spec.name for spec in mlmodel.get_spec().description.input]
    feed = {
        "x_t": x_t.detach().cpu().numpy(),
        "timestep": timestep.detach().cpu().numpy(),
    }
    if args.prefix_binding == "flat_inputs":
        feed["prefix_pad_masks"] = flat_ctx.prefix_pad_masks.detach().cpu().numpy().astype(np.int32)
        feed["prefix_offsets"] = flat_ctx.prefix_offsets.detach().cpu().numpy().astype(np.int32)
        feed["state_workaround" if "state_workaround" in input_names else "state"] = flat_ctx.state.detach().cpu().numpy()
        for idx, tensor in enumerate(flat_ctx.key_cache):
            feed[f"key_cache_{idx}"] = tensor.detach().cpu().numpy()
        for idx, tensor in enumerate(flat_ctx.value_cache):
            feed[f"value_cache_{idx}"] = tensor.detach().cpu().numpy()

    coreml_out = mlmodel.predict(feed)["v_t"]
    diff = np.abs(torch_out - coreml_out)
    print(f"torch_shape={list(torch_out.shape)}")
    print(f"coreml_shape={list(coreml_out.shape)}")
    print(f"max_abs_diff={diff.max():.8f}")
    print(f"mean_abs_diff={diff.mean():.8f}")
    print(f"rms_diff={np.sqrt(np.mean(np.square(torch_out - coreml_out))):.8f}")


if __name__ == "__main__":
    main(tyro.cli(Args))

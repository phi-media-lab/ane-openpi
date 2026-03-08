import dataclasses
import time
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
    """Benchmark Core ML suffix_step latency across compute units."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/suffix_step_debug_frozen.mlpackage"
    device: str = "cpu"
    batch_size: int = 1
    prefix_mode: Literal["observation", "text_only"] = "text_only"
    prefix_binding: Literal["flat_inputs", "frozen_prefix"] = "frozen_prefix"
    export_precision: Literal["float32", "bfloat16"] = "float32"
    warmup_iters: int = 2
    benchmark_iters: int = 10
    compute_units: tuple[Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"], ...] = (
        "cpu_only",
        "cpu_and_gpu",
        "cpu_and_ne",
        "all",
    )


def _prepare_feed(args: Args):
    device = torch.device(args.device)
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = f"{checkpoint_dir}/model.safetensors"
        model = train_config.model.load_pytorch(train_config, weight_path)
    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    model = model.to(device)
    model.eval()

    fake_obs = train_config.model.fake_obs(args.batch_size).to_dict()
    for key, image in fake_obs["image"].items():
        fake_obs["image"][key] = np.full(image.shape, 255, dtype=np.uint8)
    fake_obs.pop("tokenized_prompt", None)
    fake_obs.pop("tokenized_prompt_mask", None)
    observation = _model.Observation.from_dict(
        jax.tree.map(lambda x: torch.from_numpy(np.array(x, copy=True)).to(device), fake_obs)
    )

    if args.prefix_mode == "observation":
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    else:
        lang_tokens = torch.ones((args.batch_size, model.config.max_token_len), dtype=torch.long, device=device)
        lang_masks = torch.zeros((args.batch_size, model.config.max_token_len), dtype=torch.bool, device=device)
        lang_masks[:, 0] = True
        images, img_masks, state = [], [], observation.state

    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)
    x_t = model.sample_noise((args.batch_size, model.config.action_horizon, model.config.action_dim), device)
    timestep = torch.ones((args.batch_size,), dtype=torch.float32, device=device)
    if args.export_precision == "float32":
        flat_ctx = suffix_step_export.FlatPrefixContext(
            prefix_pad_masks=flat_ctx.prefix_pad_masks,
            prefix_offsets=flat_ctx.prefix_offsets,
            state=flat_ctx.state.to(dtype=torch.float32),
            key_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.key_cache),
            value_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.value_cache),
        )
        x_t = x_t.to(dtype=torch.float32)
        timestep = timestep.to(dtype=torch.float32)

    full_feed = {
        "x_t": x_t.detach().cpu().numpy(),
        "x_init": x_t.detach().cpu().numpy(),
        "timestep": timestep.detach().cpu().numpy(),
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
    full_feed = _prepare_feed(args)
    for compute_unit_name in args.compute_units:
        mlmodel = ct.models.MLModel(args.model_path, compute_units=_compute_unit(compute_unit_name))
        input_names = [spec.name for spec in mlmodel.get_spec().description.input]
        feed = {name: full_feed[name] for name in input_names}
        for _ in range(args.warmup_iters):
            _ = mlmodel.predict(feed)
        start = time.perf_counter()
        for _ in range(args.benchmark_iters):
            _ = mlmodel.predict(feed)
        total_ms = (time.perf_counter() - start) * 1000.0
        print(
            f"compute_unit={compute_unit_name} total_ms={total_ms:.3f} "
            f"ms_per_iter={total_ms / args.benchmark_iters:.3f} benchmark_iters={args.benchmark_iters}"
        )


def _compute_unit(name: str) -> ct.ComputeUnit:
    mapping = {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }
    return mapping[name]


if __name__ == "__main__":
    main(tyro.cli(Args))

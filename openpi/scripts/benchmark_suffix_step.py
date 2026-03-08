import dataclasses
import logging
import pathlib
import time
from typing import Literal

import jax
import numpy as np
import torch
import tyro

from openpi.models import model as _model
from openpi.models_pytorch import pi0_pytorch
from openpi.shared import download
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Benchmark the repeated suffix denoise step with a precomputed prefix context."""

    config_name: str = "pi05_droid"
    checkpoint_dir: str | None = None
    device: str = "cpu"
    batch_size: int = 1
    warmup_iters: int = 5
    benchmark_iters: int = 50
    unroll_repeats: int = 10
    num_flow_steps: int = 10
    seed: int = 0
    prefix_mode: Literal["observation", "text_only"] = "text_only"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _to_torch(tree, device: torch.device):
    return jax.tree.map(lambda x: torch.from_numpy(np.array(x, copy=True)).to(device), tree)


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
        checkpoint_label = "random-init"
    else:
        checkpoint_dir = pathlib.Path(download.maybe_download(args.checkpoint_dir))
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Expected a converted PyTorch checkpoint at {weight_path}. "
                "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
            )
        model = train_config.model.load_pytorch(train_config, str(weight_path))
        checkpoint_label = str(checkpoint_dir)
    return train_config, model, checkpoint_label


def _build_fake_observation(model_config: _model.BaseModelConfig, batch_size: int, device: torch.device):
    fake_obs = model_config.fake_obs(batch_size)
    fake_obs_dict = fake_obs.to_dict()
    # PyTorch observation conversion expects uint8 images in NHWC and will convert them to NCHW.
    for key, image in fake_obs_dict["image"].items():
        fake_obs_dict["image"][key] = np.full(image.shape, 255, dtype=np.uint8)
    fake_obs_dict.pop("tokenized_prompt", None)
    fake_obs_dict.pop("tokenized_prompt_mask", None)
    return _model.Observation.from_dict(_to_torch(fake_obs_dict, device))


def _benchmark_suffix_step(
    model: pi0_pytorch.PI0Pytorch,
    observation: _model.Observation[torch.Tensor],
    *,
    device: torch.device,
    warmup_iters: int,
    benchmark_iters: int,
    num_flow_steps: int,
    prefix_mode: str,
):
    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, prefix_mode)

    _sync_device(device)
    prefix_start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    _sync_device(device)
    prefix_ms = (time.perf_counter() - prefix_start) * 1000.0

    noise = model.sample_noise(
        (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
        device,
    )
    dt = torch.tensor(-1.0 / num_flow_steps, dtype=torch.float32, device=device)
    schedule = torch.linspace(1.0, 1.0 + (num_flow_steps - 1) * dt.item(), steps=num_flow_steps, device=device)

    x_t = noise.clone()
    for i in range(warmup_iters):
        timestep = schedule[i % num_flow_steps].expand(observation.state.shape[0])
        v_t = model.suffix_step(prefix_ctx, x_t, timestep)
        x_t = x_t + dt * v_t
    _sync_device(device)

    x_t = noise.clone()
    step_start = time.perf_counter()
    for i in range(benchmark_iters):
        timestep = schedule[i % num_flow_steps].expand(observation.state.shape[0])
        v_t = model.suffix_step(prefix_ctx, x_t, timestep)
        x_t = x_t + dt * v_t
    _sync_device(device)
    total_step_ms = (time.perf_counter() - step_start) * 1000.0

    return {
        "prefix_ms": prefix_ms,
        "suffix_total_ms": total_step_ms,
        "suffix_ms_per_iter": total_step_ms / benchmark_iters,
        "suffix_steps_measured": benchmark_iters,
    }


def _benchmark_unrolled_inference(
    model: pi0_pytorch.PI0Pytorch,
    observation: _model.Observation[torch.Tensor],
    *,
    device: torch.device,
    warmup_iters: int,
    unroll_repeats: int,
    num_flow_steps: int,
    prefix_mode: str,
):
    def run_unrolled_once():
        images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, prefix_mode)
        prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
        noise = model.sample_noise(
            (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
            device,
        )
        dt = torch.tensor(-1.0 / num_flow_steps, dtype=torch.float32, device=device)
        schedule = torch.linspace(1.0, 1.0 + (num_flow_steps - 1) * dt.item(), steps=num_flow_steps, device=device)
        x_t = noise
        for time_value in schedule:
            v_t = model.suffix_step(prefix_ctx, x_t, time_value.expand(observation.state.shape[0]))
            x_t = x_t + dt * v_t
        return x_t

    for _ in range(warmup_iters):
        _ = run_unrolled_once()
    _sync_device(device)

    start = time.perf_counter()
    for _ in range(unroll_repeats):
        _ = run_unrolled_once()
    _sync_device(device)
    total_ms = (time.perf_counter() - start) * 1000.0
    return {
        "unroll_total_ms": total_ms,
        "unroll_ms_per_run": total_ms / unroll_repeats,
        "num_flow_steps": num_flow_steps,
        "unroll_repeats": unroll_repeats,
    }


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


def main(args: Args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    train_config, model, checkpoint_label = _load_model(args)
    model = model.to(device)
    model.eval()

    observation = _build_fake_observation(train_config.model, args.batch_size, device)
    suffix_metrics = _benchmark_suffix_step(
        model,
        observation,
        device=device,
        warmup_iters=args.warmup_iters,
        benchmark_iters=args.benchmark_iters,
        num_flow_steps=args.num_flow_steps,
        prefix_mode=args.prefix_mode,
    )
    unroll_metrics = _benchmark_unrolled_inference(
        model,
        observation,
        device=device,
        warmup_iters=args.warmup_iters,
        unroll_repeats=args.unroll_repeats,
        num_flow_steps=args.num_flow_steps,
        prefix_mode=args.prefix_mode,
    )

    logging.info(
        "config=%s checkpoint=%s device=%s batch_size=%d prefix_mode=%s",
        args.config_name,
        checkpoint_label,
        device,
        args.batch_size,
        args.prefix_mode,
    )
    for name, value in {**suffix_metrics, **unroll_metrics}.items():
        if isinstance(value, float):
            logging.info("%s=%.3f", name, value)
        else:
            logging.info("%s=%s", name, value)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))

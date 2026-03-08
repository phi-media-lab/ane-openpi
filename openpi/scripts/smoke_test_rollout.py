import dataclasses
import time

import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Smoke test split prefix/rollout execution against sample_actions()."""

    config_name: str = "debug"
    checkpoint_dir: str | None = None
    device: str = "cpu"
    observation_path: str | None = None
    batch_size: int = 1
    rollout_steps: str = "5,10"
    seed: int = 0
    prefix_mode: str = "observation"
    template_output_path: str | None = None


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


def _load_observation(args: Args, train_config, device: torch.device):
    if args.template_output_path is not None:
        written = observation_io.write_fake_observation_npz(
            train_config.model, args.template_output_path, batch_size=args.batch_size
        )
        print(f"wrote_observation_template={written}")

    if args.observation_path is not None:
        return observation_io.load_observation_npz(args.observation_path, device)
    return observation_io.build_fake_observation(train_config.model, args.batch_size, device)


def _prepare_prefix_inputs(model, observation, device: torch.device, prefix_mode: str):
    if prefix_mode == "observation":
        return model._preprocess_observation(observation, train=False)  # noqa: SLF001

    batch_size = observation.state.shape[0]
    lang_tokens = torch.ones((batch_size, model.config.max_token_len), dtype=torch.long, device=device)
    lang_masks = torch.zeros((batch_size, model.config.max_token_len), dtype=torch.bool, device=device)
    lang_masks[:, 0] = True
    return [], [], lang_tokens, lang_masks, observation.state


def _rollout_with_prefix(model, prefix_ctx, x_init: torch.Tensor, num_steps: int) -> torch.Tensor:
    batch_size = x_init.shape[0]
    x_t = x_init.clone()
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=x_init.device)
    time_value = torch.tensor(1.0, dtype=torch.float32, device=x_init.device)
    while time_value >= -dt / 2:
        v_t = model.suffix_step(prefix_ctx, x_t, time_value.expand(batch_size))
        x_t = x_t + dt * v_t
        time_value += dt
    return x_t


def main(args: Args) -> None:
    device = torch.device(args.device)
    train_config, model = _load_model(args)
    model = model.to(device)
    model.eval()

    observation = _load_observation(args, train_config, device)
    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, args.prefix_mode)

    start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_ms = (time.perf_counter() - start) * 1000.0
    print(f"prefix_ms={prefix_ms:.3f}")
    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)

    torch.manual_seed(args.seed)
    rollout_steps = [int(value) for value in args.rollout_steps.split(",") if value]
    actions_shape = (observation.state.shape[0], model.config.action_horizon, model.config.action_dim)
    base_noise = model.sample_noise(actions_shape, device)

    for num_steps in rollout_steps:
        with torch.no_grad():
            start = time.perf_counter()
            split_out = _rollout_with_prefix(model, prefix_ctx, base_noise, num_steps)
            split_ms = (time.perf_counter() - start) * 1000.0

            wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, flat_ctx, num_steps).to(device)
            wrapper.eval()
            start = time.perf_counter()
            wrapper_out = wrapper(base_noise.clone())
            wrapper_ms = (time.perf_counter() - start) * 1000.0

        diff = (split_out - wrapper_out).abs()
        print(
            f"rollout_steps={num_steps} split_ms={split_ms:.3f} wrapper_ms={wrapper_ms:.3f} "
            f"max_abs_diff={diff.max().item():.8f} mean_abs_diff={diff.mean().item():.8f} "
            f"output_shape={list(split_out.shape)}"
        )


if __name__ == "__main__":
    main(tyro.cli(Args))

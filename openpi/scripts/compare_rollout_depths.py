import dataclasses
import json
import pathlib
import time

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
    """Compare PyTorch rollout outputs across rollout depths using one fixed prefix and one fixed noise sample."""

    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    device: str = "cpu"
    observation_path: str | None = None
    observation_paths: str | None = None
    batch_size: int = 1
    prefix_mode: str = "observation"
    compare_steps: str = "5,6,8,10"
    reference_steps: int = 10
    seed: int = 0
    export_precision: str = "float32"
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


def _per_horizon_mean_abs(diff: np.ndarray) -> list[float]:
    # Reduce over batch and action dim, keep action horizon for a simple error curve.
    return diff.mean(axis=(0, 2)).tolist()


def _load_observation_paths(args: Args) -> list[str | None]:
    if args.observation_paths:
        return [value for value in (item.strip() for item in args.observation_paths.split(",")) if value]
    return [args.observation_path]


def _compare_single_observation(
    *,
    model,
    train_config,
    device: torch.device,
    args: Args,
    observation_path: str | None,
    steps: list[int],
) -> dict[str, object]:
    if observation_path is not None:
        observation = observation_io.load_observation_npz(observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, args.batch_size, device)

    images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, args.prefix_mode)

    start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_sec = time.perf_counter() - start
    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)

    if args.export_precision == "float32":
        flat_ctx = suffix_step_export.FlatPrefixContext(
            prefix_pad_masks=flat_ctx.prefix_pad_masks,
            prefix_offsets=flat_ctx.prefix_offsets,
            state=flat_ctx.state.to(dtype=torch.float32),
            key_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.key_cache),
            value_cache=tuple(t.to(dtype=torch.float32) for t in flat_ctx.value_cache),
        )

    torch.manual_seed(args.seed)
    x_init = model.sample_noise(
        (observation.state.shape[0], model.config.action_horizon, model.config.action_dim),
        device,
    )
    if args.export_precision == "float32":
        x_init = x_init.to(dtype=torch.float32)

    outputs: dict[int, np.ndarray] = {}
    runtimes_sec: dict[int, float] = {}

    with torch.no_grad():
        for num_steps in steps:
            wrapper = suffix_step_export.FrozenPrefixSuffixRolloutCoreMLWrapper(model, flat_ctx, num_steps).to(device)
            wrapper.eval()
            start = time.perf_counter()
            outputs[num_steps] = wrapper(x_init.clone()).detach().cpu().numpy()
            runtimes_sec[num_steps] = time.perf_counter() - start
            print(f"observation={observation_path or 'fake'} rollout_steps={num_steps} runtime_sec={runtimes_sec[num_steps]:.6f}")

    reference = outputs[args.reference_steps]
    comparisons: dict[str, object] = {}
    for num_steps in steps:
        diff = outputs[num_steps] - reference
        abs_diff = np.abs(diff)
        comparisons[str(num_steps)] = {
            "runtime_sec": round(runtimes_sec[num_steps], 6),
            "output_shape": list(outputs[num_steps].shape),
            "max_abs_diff": float(abs_diff.max()),
            "mean_abs_diff": float(abs_diff.mean()),
            "rms_diff": float(np.sqrt(np.mean(diff**2))),
            "per_horizon_mean_abs_diff": _per_horizon_mean_abs(abs_diff),
        }

    return {
        "observation_path": observation_path,
        "prefix_sec": round(prefix_sec, 6),
        "comparisons": comparisons,
    }


def _summarize_observations(observation_results: list[dict[str, object]], steps: list[int]) -> dict[str, object]:
    aggregate: dict[str, object] = {"num_observations": len(observation_results), "comparisons": {}}
    for num_steps in steps:
        key = str(num_steps)
        max_abs = [obs["comparisons"][key]["max_abs_diff"] for obs in observation_results]
        mean_abs = [obs["comparisons"][key]["mean_abs_diff"] for obs in observation_results]
        rms = [obs["comparisons"][key]["rms_diff"] for obs in observation_results]
        runtimes = [obs["comparisons"][key]["runtime_sec"] for obs in observation_results]
        prefix = [obs["prefix_sec"] for obs in observation_results]
        aggregate["comparisons"][key] = {
            "avg_max_abs_diff": float(np.mean(max_abs)),
            "avg_mean_abs_diff": float(np.mean(mean_abs)),
            "avg_rms_diff": float(np.mean(rms)),
            "avg_runtime_sec": float(np.mean(runtimes)),
            "avg_prefix_sec": float(np.mean(prefix)),
        }
    return aggregate


def main(args: Args) -> None:
    device = torch.device(args.device)

    print("stage=load_model")
    start = time.perf_counter()
    train_config, model = _load_model(args)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    if args.export_precision == "float32":
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model = model.float()
    model = model.to(device)
    model.eval()

    steps = [int(value) for value in args.compare_steps.split(",") if value]
    if args.reference_steps not in steps:
        steps.append(args.reference_steps)
    steps = sorted(set(steps))

    observation_paths = _load_observation_paths(args)

    print("stage=rollout_compare")
    observation_results = [
        _compare_single_observation(
            model=model,
            train_config=train_config,
            device=device,
            args=args,
            observation_path=observation_path,
            steps=steps,
        )
        for observation_path in observation_paths
    ]

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "observation_paths": observation_paths,
        "prefix_mode": args.prefix_mode,
        "seed": args.seed,
        "compare_steps": steps,
        "reference_steps": args.reference_steps,
        "load_sec": round(load_sec, 6),
        "observation_results": observation_results,
        "aggregate": _summarize_observations(observation_results, steps),
    }

    if args.output_json is not None:
        output_path = pathlib.Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

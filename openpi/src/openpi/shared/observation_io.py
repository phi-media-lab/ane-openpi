import pathlib

import jax
import numpy as np
import torch

from openpi.models import model as _model


def to_torch(tree, device: torch.device):
    def _convert(x):
        array = np.array(x, copy=True)
        if np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32, copy=False)
        return torch.from_numpy(array).to(device)

    return jax.tree.map(_convert, tree)


def build_fake_observation(
    model_config: _model.BaseModelConfig,
    batch_size: int,
    device: torch.device,
    *,
    image_fill: int = 255,
) -> _model.Observation[torch.Tensor]:
    fake_obs = model_config.fake_obs(batch_size).to_dict()
    for key, image in fake_obs["image"].items():
        fake_obs["image"][key] = np.full(image.shape, image_fill, dtype=np.uint8)
    return _model.Observation.from_dict(to_torch(fake_obs, device))


def observation_dict_to_arrays(observation_dict: dict[str, object]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}

    state = observation_dict.get("state")
    if state is None:
        raise ValueError("Observation payload is missing required key: state")
    arrays["state"] = np.array(state, copy=True)

    images = observation_dict.get("image")
    if not isinstance(images, dict) or not images:
        raise ValueError("Observation payload must contain a non-empty image dict")
    for key, image in images.items():
        arrays[f"image.{key}"] = np.array(image, copy=True)

    image_masks = observation_dict.get("image_mask", {})
    if image_masks is not None:
        if not isinstance(image_masks, dict):
            raise ValueError("image_mask must be a dict when provided")
        for key, mask in image_masks.items():
            arrays[f"image_mask.{key}"] = np.array(mask, copy=True)

    optional_keys = ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask")
    for key in optional_keys:
        value = observation_dict.get(key)
        if value is not None:
            arrays[key] = np.array(value, copy=True)

    return arrays


def batchify_observation_dict(observation_dict: dict[str, object]) -> dict[str, object]:
    batched: dict[str, object] = dict(observation_dict)

    batched["state"] = np.expand_dims(np.asarray(observation_dict["state"]), axis=0)

    images = observation_dict.get("image")
    if isinstance(images, dict):
        batched["image"] = {key: np.expand_dims(np.asarray(value), axis=0) for key, value in images.items()}

    image_masks = observation_dict.get("image_mask")
    if isinstance(image_masks, dict):
        batched["image_mask"] = {key: np.expand_dims(np.asarray(value), axis=0) for key, value in image_masks.items()}

    for key in ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask"):
        value = observation_dict.get(key)
        if value is not None:
            batched[key] = np.expand_dims(np.asarray(value), axis=0)

    return batched


def write_observation_dict_npz(
    observation_dict: dict[str, object],
    path: str | pathlib.Path,
) -> pathlib.Path:
    arrays = observation_dict_to_arrays(observation_dict)
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **arrays)
    return output_path.resolve()


def write_fake_observation_npz(
    model_config: _model.BaseModelConfig,
    path: str | pathlib.Path,
    *,
    batch_size: int = 1,
    image_fill: int = 255,
) -> pathlib.Path:
    fake_obs = model_config.fake_obs(batch_size).to_dict()
    for key, image in fake_obs["image"].items():
        fake_obs["image"][key] = np.full(image.shape, image_fill, dtype=np.uint8)
    return write_observation_dict_npz(fake_obs, path)


def summarize_observation_npz(path: str | pathlib.Path) -> dict[str, object]:
    npz_path = pathlib.Path(path).resolve()
    summary: dict[str, object] = {"path": str(npz_path), "keys": {}}
    with np.load(npz_path, allow_pickle=False) as data:
        for key in data.files:
            value = data[key]
            summary["keys"][key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
    return summary


def load_observation_npz(path: str | pathlib.Path, device: torch.device) -> _model.Observation[torch.Tensor]:
    npz_path = pathlib.Path(path).resolve()
    with np.load(npz_path, allow_pickle=False) as data:
        payload: dict[str, object] = {"image": {}, "image_mask": {}}
        for key in data.files:
            value = np.array(data[key], copy=True)
            if key.startswith("image."):
                payload["image"][key.removeprefix("image.")] = value
            elif key.startswith("image_mask."):
                payload["image_mask"][key.removeprefix("image_mask.")] = value
            else:
                payload[key] = value

    if "state" not in payload:
        raise ValueError(f"Observation file {npz_path} is missing required key: state")
    if not payload["image"]:
        raise ValueError(f"Observation file {npz_path} does not contain any image.* arrays")

    return _model.Observation.from_dict(to_torch(payload, device))

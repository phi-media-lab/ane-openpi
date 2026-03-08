import dataclasses
import json
import pathlib
import time

import torch
import tyro

from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as training_config


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str = "/Users/fbsh/.cache/openpi/openpi-assets/checkpoints/pi0_base_pytorch_bf16"
    observation_path: str = "artifacts/observations/aloha_sim_row000000.npz"
    device: str = "cpu"
    output_path: str = "artifacts/prefix_profiles/aloha_sim_row000000_prefix_profile.json"


def _shape(tensor: torch.Tensor) -> list[int]:
    return list(tensor.shape)


def main(args: Args) -> None:
    device = torch.device(args.device)
    train_cfg = training_config.get_config(args.config_name)
    weight_dir = pathlib.Path(download.maybe_download(args.checkpoint_dir))
    weight_path = weight_dir / "model.safetensors"

    load_start = time.perf_counter()
    model = train_cfg.model.load_pytorch(train_cfg, str(weight_path))
    model.to(device)
    model.eval()
    load_sec = time.perf_counter() - load_start

    observation = observation_io.load_observation_npz(args.observation_path, device)

    preprocess_start = time.perf_counter()
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    preprocess_sec = time.perf_counter() - preprocess_start

    prefix_start = time.perf_counter()
    prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
    prefix_sec = time.perf_counter() - prefix_start

    flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)
    key_shape = _shape(flat_ctx.key_cache[0]) if flat_ctx.key_cache else None
    value_shape = _shape(flat_ctx.value_cache[0]) if flat_ctx.value_cache else None

    result = {
        "config_name": args.config_name,
        "checkpoint_dir": str(weight_dir),
        "observation_path": str(pathlib.Path(args.observation_path).resolve()),
        "device": args.device,
        "load_sec": load_sec,
        "preprocess_sec": preprocess_sec,
        "prefix_sec": prefix_sec,
        "state_shape": _shape(state),
        "lang_tokens_shape": _shape(lang_tokens),
        "lang_masks_shape": _shape(lang_masks),
        "image_shapes": [_shape(value) for value in images],
        "image_mask_shapes": [_shape(value) for value in img_masks],
        "prefix_pad_masks_shape": _shape(prefix_ctx.prefix_pad_masks),
        "prefix_offsets_shape": _shape(prefix_ctx.prefix_offsets),
        "prefix_len": int(prefix_ctx.prefix_len),
        "prefix_active_tokens": prefix_ctx.prefix_offsets.squeeze(-1).tolist(),
        "num_layers": flat_ctx.num_layers,
        "key_cache_shape": key_shape,
        "value_cache_shape": value_shape,
    }

    output_path = pathlib.Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print(f"wrote_profile={output_path.resolve()}")


if __name__ == "__main__":
    main(tyro.cli(Args))

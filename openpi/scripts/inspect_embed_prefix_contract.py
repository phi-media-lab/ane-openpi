import dataclasses
import json
import math
import pathlib
import time

import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    observation_path: str | None = None
    device: str = "cpu"
    output_json: str = "artifacts/quality/embed_prefix_contract_pi0_base_aloha_obs.json"


def _write_json(path: str, payload: dict[str, object]) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(train_config, checkpoint_dir: str | None):
    if checkpoint_dir is None:
        return pi0_pytorch.PI0Pytorch(train_config.model)

    checkpoint_dir = download.maybe_download(checkpoint_dir)
    weight_path = checkpoint_dir / "model.safetensors"
    if not weight_path.exists():
        raise FileNotFoundError(f"Expected converted PyTorch weights at {weight_path}")
    return train_config.model.load_pytorch(train_config, str(weight_path))


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)
    device = torch.device(args.device)

    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
    }
    _write_json(args.output_json, results)

    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, device)

    preprocess_start = time.perf_counter()
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    preprocess_sec = time.perf_counter() - preprocess_start

    image_embed_shapes = []
    image_embed_dtypes = []
    image_token_counts = []
    image_mask_values = []
    image_embed_sec_list = []
    image_keys = list(observation.images.keys())
    for img, img_mask, key in zip(images, img_masks, image_keys, strict=True):
        t0 = time.perf_counter()
        img_emb = model.paligemma_with_expert.embed_image(img)
        dt = time.perf_counter() - t0
        image_embed_sec_list.append(round(dt, 6))
        image_embed_shapes.append({"key": key, "shape": list(img_emb.shape)})
        image_embed_dtypes.append({"key": key, "dtype": str(img_emb.dtype)})
        image_token_counts.append({"key": key, "tokens": int(img_emb.shape[1])})
        image_mask_values.append({"key": key, "shape": list(img_mask.shape), "active": img_mask.detach().cpu().tolist()})

    lang_start = time.perf_counter()
    lang_emb = model.paligemma_with_expert.embed_language_tokens(lang_tokens)
    lang_emb_dim = lang_emb.shape[-1]
    lang_emb = lang_emb * math.sqrt(lang_emb_dim)
    lang_sec = time.perf_counter() - lang_start

    embed_start = time.perf_counter()
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    embed_sec = time.perf_counter() - embed_start

    results.update(
        {
            "load_sec": round(load_sec, 6),
            "preprocess_sec": round(preprocess_sec, 6),
            "embed_prefix_sec": round(embed_sec, 6),
            "image_embed_secs": image_embed_sec_list,
            "lang_embed_sec": round(lang_sec, 6),
            "state_shape": list(state.shape),
            "state_dtype": str(state.dtype),
            "image_input_shapes": [{"key": key, "shape": list(img.shape), "dtype": str(img.dtype)} for key, img in zip(image_keys, images, strict=True)],
            "image_mask_shapes": image_mask_values,
            "image_embed_shapes": image_embed_shapes,
            "image_embed_dtypes": image_embed_dtypes,
            "image_token_counts": image_token_counts,
            "num_image_streams": len(images),
            "lang_tokens_shape": list(lang_tokens.shape),
            "lang_tokens_dtype": str(lang_tokens.dtype),
            "lang_masks_shape": list(lang_masks.shape),
            "lang_masks_dtype": str(lang_masks.dtype),
            "lang_active_tokens": lang_masks.to(dtype=torch.int32).sum(dim=1).detach().cpu().tolist(),
            "lang_embed_shape": list(lang_emb.shape),
            "lang_embed_dtype": str(lang_emb.dtype),
            "prefix_embs_shape": list(prefix_embs.shape),
            "prefix_embs_dtype": str(prefix_embs.dtype),
            "prefix_pad_masks_shape": list(prefix_pad_masks.shape),
            "prefix_pad_masks_dtype": str(prefix_pad_masks.dtype),
            "prefix_att_masks_shape": list(prefix_att_masks.shape),
            "prefix_att_masks_dtype": str(prefix_att_masks.dtype),
            "prefix_len": int(prefix_embs.shape[1]),
            "prefix_active_tokens": prefix_pad_masks.to(dtype=torch.int32).sum(dim=1).detach().cpu().tolist(),
            "notes": [
                "This artifact isolates the real embed_prefix() contract before any prefix-only transformer/cache generation.",
                "It is the source-of-truth contract for deciding what part of embed_prefix should migrate to MLX.",
            ],
        }
    )
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

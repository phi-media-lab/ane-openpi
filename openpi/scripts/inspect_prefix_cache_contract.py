import dataclasses
import json
import pathlib
import time

import torch
import tyro

import openpi.models.gemma as _gemma
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import suffix_step_export
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    observation_path: str | None = None
    feed_json: str | None = None
    device: str = "cpu"
    prefix_mode: str = "observation"
    export_precision: str = "float16"
    output_json: str = "artifacts/quality/prefix_cache_contract_pi0_base_aloha_obs.json"


def _write_json(path: str, payload: dict[str, object]) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(args: Args):
    train_config = _config.get_config(args.config_name)
    if args.checkpoint_dir is None:
        model = pi0_pytorch.PI0Pytorch(train_config.model)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        weight_path = checkpoint_dir / "model.safetensors"
        if not weight_path.exists():
            raise FileNotFoundError(f"Expected converted PyTorch weights at {weight_path}")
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


def main(args: Args) -> None:
    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "feed_json": args.feed_json,
        "device": args.device,
        "prefix_mode": args.prefix_mode,
        "export_precision": args.export_precision,
    }
    _write_json(args.output_json, results)

    train_config = _config.get_config(args.config_name)
    action_expert_config = _gemma.get_config(train_config.model.action_expert_variant)
    paligemma_config = _gemma.get_config(train_config.model.paligemma_variant)

    if args.feed_json is not None:
        feed_meta = json.loads(pathlib.Path(args.feed_json).read_text())
        results["feed_meta_source"] = str(pathlib.Path(args.feed_json).resolve())
        results["load_sec"] = 0.0
        results["prefix_sec"] = float(feed_meta.get("prefix_sec", 0.0))
        prefix_len = int(feed_meta["prefix_len"])
        num_layers = int(feed_meta["num_layers"])
        state_shape = list(feed_meta["feed_shapes"]["state_workaround"])
        key_shape = list(feed_meta["feed_shapes"]["key_cache_packed"])
        value_shape = list(feed_meta["feed_shapes"]["value_cache_packed"])
        state_dtype = args.export_precision
        packed_key_cache_shape = key_shape
        packed_value_cache_shape = value_shape
        packed_key_cache_dtype = args.export_precision
        packed_value_cache_dtype = args.export_precision
        prefix_offsets_shape = list(feed_meta.get("frozen_aux_shapes", {}).get("prefix_offsets", [1, 1]))
        prefix_pad_masks_shape = list(feed_meta.get("frozen_aux_shapes", {}).get("prefix_pad_masks", [1, prefix_len]))
        notes = [
            "This artifact was derived from an existing Bridge V1 feed artifact plus train config.",
            "It avoids re-running prepare_prefix() and serves as the source-of-truth contract for MLX emitter work.",
        ]
    else:
        start = time.perf_counter()
        train_config, model = _load_model(args)
        results["load_sec"] = round(time.perf_counter() - start, 6)

        if args.export_precision == "float32":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
            model = model.float()
        elif args.export_precision == "float16":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("float16")
            model = model.half()

        device = torch.device(args.device)
        model = model.to(device)
        model.eval()

        if args.observation_path is not None:
            observation = observation_io.load_observation_npz(args.observation_path, device)
        else:
            observation = observation_io.build_fake_observation(train_config.model, 1, device)

        images, img_masks, lang_tokens, lang_masks, state = _prepare_prefix_inputs(model, observation, device, args.prefix_mode)

        prefix_start = time.perf_counter()
        prefix_ctx = model.prepare_prefix(images, img_masks, lang_tokens, lang_masks, state)
        results["prefix_sec"] = round(time.perf_counter() - prefix_start, 6)

        flat_ctx = suffix_step_export.flatten_prefix_context(prefix_ctx)
        packed_key_cache, packed_value_cache = flat_ctx.pack_kv_cache()
        prefix_len = int(flat_ctx.prefix_pad_masks.shape[1])
        num_layers = flat_ctx.num_layers
        state_shape = list(flat_ctx.state.shape)
        state_dtype = str(flat_ctx.state.dtype)
        packed_key_cache_shape = list(packed_key_cache.shape)
        packed_value_cache_shape = list(packed_value_cache.shape)
        packed_key_cache_dtype = str(packed_key_cache.dtype)
        packed_value_cache_dtype = str(packed_value_cache.dtype)
        prefix_offsets_shape = list(flat_ctx.prefix_offsets.shape)
        prefix_pad_masks_shape = list(flat_ctx.prefix_pad_masks.shape)
        key_shape = list(packed_key_cache.shape)
        value_shape = list(packed_value_cache.shape)
        notes = [
            "This artifact describes the real prefix cache contract produced by PI0Pytorch.prepare_prefix().",
            "Bridge V1 only needs state_workaround, key_cache_packed, and value_cache_packed as dynamic outputs.",
            "prefix_pad_masks and prefix_offsets are frozen auxiliaries in the current recommended hybrid bridge.",
        ]

    layer_specs = []
    hidden_size = int(paligemma_config.width)
    num_attention_heads = int(paligemma_config.num_heads)
    num_key_value_heads = int(paligemma_config.num_kv_heads)
    head_dim = int(paligemma_config.head_dim)
    num_key_value_groups = int(num_attention_heads // num_key_value_heads)
    q_proj_weight_shape = [num_attention_heads * head_dim, hidden_size]
    k_proj_weight_shape = [num_key_value_heads * head_dim, hidden_size]
    v_proj_weight_shape = [num_key_value_heads * head_dim, hidden_size]
    o_proj_weight_shape = [hidden_size, num_attention_heads * head_dim]
    per_layer_key_shape = key_shape[1:]
    per_layer_value_shape = value_shape[1:]

    for idx in range(num_layers):
        layer_specs.append(
            {
                "layer_idx": idx,
                "key_shape": per_layer_key_shape,
                "value_shape": per_layer_value_shape,
                "key_dtype": packed_key_cache_dtype,
                "value_dtype": packed_value_cache_dtype,
                "q_proj_weight_shape": q_proj_weight_shape,
                "k_proj_weight_shape": k_proj_weight_shape,
                "v_proj_weight_shape": v_proj_weight_shape,
                "o_proj_weight_shape": o_proj_weight_shape,
                "head_dim": head_dim,
                "num_key_value_groups": num_key_value_groups,
                "num_key_value_heads": num_key_value_heads,
                "num_attention_heads": num_attention_heads,
            }
        )

    results.update(
        {
            "prefix_len": prefix_len,
            "prefix_offsets_shape": prefix_offsets_shape,
            "prefix_pad_masks_shape": prefix_pad_masks_shape,
            "state_shape": state_shape,
            "state_dtype": state_dtype,
            "num_layers": num_layers,
            "packed_key_cache_shape": packed_key_cache_shape,
            "packed_value_cache_shape": packed_value_cache_shape,
            "packed_key_cache_dtype": packed_key_cache_dtype,
            "packed_value_cache_dtype": packed_value_cache_dtype,
            "bridge_v1_dynamic_shapes": {
                "state_workaround": state_shape,
                "key_cache_packed": packed_key_cache_shape,
                "value_cache_packed": packed_value_cache_shape,
            },
            "paligemma_language_model": {
                "variant": train_config.model.paligemma_variant,
                "num_hidden_layers": int(paligemma_config.depth),
                "hidden_size": hidden_size,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
            },
            "action_expert_model": {
                "variant": train_config.model.action_expert_variant,
                "num_hidden_layers": int(action_expert_config.depth),
                "hidden_size": int(action_expert_config.width),
                "num_attention_heads": int(action_expert_config.num_heads),
                "num_key_value_heads": int(action_expert_config.num_kv_heads),
                "head_dim": int(action_expert_config.head_dim),
            },
            "layer_specs": layer_specs,
            "notes": notes,
        }
    )
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

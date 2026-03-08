import dataclasses
import json
import pathlib
import time

import mlx.core as mx
import numpy as np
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
    stream_key: str = "base_0_rgb"
    output_json: str | None = "artifacts/quality/mlx_embed_image_compile_probe.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def _load_model(train_config, checkpoint_dir: str | None):
    if checkpoint_dir is None:
        return pi0_pytorch.PI0Pytorch(train_config.model)

    checkpoint_dir = download.maybe_download(checkpoint_dir)
    weight_path = checkpoint_dir / "model.safetensors"
    if not weight_path.exists():
        raise FileNotFoundError(f"Expected converted PyTorch weights at {weight_path}")
    return train_config.model.load_pytorch(train_config, str(weight_path))


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None) -> mx.array:
    y = mx.matmul(x, mx.transpose(weight))
    return y if bias is None else y + bias


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    mean = mx.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    var = mx.mean(centered * centered, axis=-1, keepdims=True)
    return centered * mx.rsqrt(var + eps) * weight + bias


def _gelu_pytorch_tanh(x: mx.array) -> mx.array:
    coeff = np.float32(np.sqrt(2.0 / np.pi))
    return 0.5 * x * (1.0 + mx.tanh(coeff * (x + 0.044715 * x * x * x)))


def _attention(q: mx.array, k: mx.array, v: mx.array, scaling: float) -> mx.array:
    scores = mx.matmul(q, mx.swapaxes(k, -1, -2)) * scaling
    probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
    out = mx.matmul(probs, v)
    return mx.swapaxes(out, 1, 2)


def _extract_stream(images, img_masks, image_keys, stream_key: str):
    for img, img_mask, key in zip(images, img_masks, image_keys, strict=True):
        if key == stream_key:
            return img, img_mask
    raise KeyError(stream_key)


def _probe(name: str, fn, *args) -> dict[str, object]:
    start = time.perf_counter()
    try:
        compiled = mx.compile(fn)
        out = compiled(*args)
        if isinstance(out, tuple):
            mx.eval(*out)
        else:
            mx.eval(out)
        return {
            "name": name,
            "status": "compiled",
            "first_sec": round(time.perf_counter() - start, 6),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "status": "failed",
            "error": str(exc),
        }


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(args.device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, torch.device(args.device))
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, torch.device(args.device))

    images, img_masks, _, _, _ = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    image_keys = list(observation.images.keys())
    image, image_mask = _extract_stream(images, img_masks, image_keys, args.stream_key)

    vision_model = model.paligemma_with_expert.paligemma.vision_tower.vision_model
    projector = model.paligemma_with_expert.paligemma.multi_modal_projector
    layer0 = vision_model.encoder.layers[0]
    image_np = image.detach().cpu().float().numpy().astype(np.float32)
    image_mx = mx.array(image_np)

    patch_embedding = vision_model.embeddings.patch_embedding
    patch_weight_mx = mx.array(patch_embedding.weight.detach().cpu().float().numpy().astype(np.float32).reshape(patch_embedding.weight.shape[0], -1))
    patch_bias_mx = mx.array(patch_embedding.bias.detach().cpu().float().numpy().astype(np.float32))
    pos_emb_mx = mx.array(vision_model.embeddings.position_embedding.weight.detach().cpu().float().numpy().astype(np.float32)[None, :, :])
    post_ln_w = mx.array(vision_model.post_layernorm.weight.detach().cpu().float().numpy().astype(np.float32))
    post_ln_b = mx.array(vision_model.post_layernorm.bias.detach().cpu().float().numpy().astype(np.float32))
    proj_w = mx.array(projector.linear.weight.detach().cpu().float().numpy().astype(np.float32))
    proj_b = mx.array(projector.linear.bias.detach().cpu().float().numpy().astype(np.float32))

    batch_size = int(image.shape[0])
    channels = int(image.shape[1])
    hidden_size = int(vision_model.config.hidden_size)
    num_heads = int(vision_model.config.num_attention_heads)
    head_dim = hidden_size // num_heads
    patch_size = int(vision_model.config.patch_size)
    grid_size = int(vision_model.config.image_size // vision_model.config.patch_size)
    seq_len = int(vision_model.embeddings.position_embedding.weight.shape[0])
    ln_eps = float(vision_model.config.layer_norm_eps)
    scaling = head_dim**-0.5

    ln1_w = mx.array(layer0.layer_norm1.weight.detach().cpu().float().numpy().astype(np.float32))
    ln1_b = mx.array(layer0.layer_norm1.bias.detach().cpu().float().numpy().astype(np.float32))
    ln2_w = mx.array(layer0.layer_norm2.weight.detach().cpu().float().numpy().astype(np.float32))
    ln2_b = mx.array(layer0.layer_norm2.bias.detach().cpu().float().numpy().astype(np.float32))
    q_w = mx.array(layer0.self_attn.q_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    q_b = mx.array(layer0.self_attn.q_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    k_w = mx.array(layer0.self_attn.k_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    k_b = mx.array(layer0.self_attn.k_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    v_w = mx.array(layer0.self_attn.v_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    v_b = mx.array(layer0.self_attn.v_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    o_w = mx.array(layer0.self_attn.out_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    o_b = mx.array(layer0.self_attn.out_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    fc1_w = mx.array(layer0.mlp.fc1.weight.detach().cpu().float().numpy().astype(np.float32))
    fc1_b = mx.array(layer0.mlp.fc1.bias.detach().cpu().float().numpy().astype(np.float32))
    fc2_w = mx.array(layer0.mlp.fc2.weight.detach().cpu().float().numpy().astype(np.float32))
    fc2_b = mx.array(layer0.mlp.fc2.bias.detach().cpu().float().numpy().astype(np.float32))

    def embeddings_only(image_input):
        patches = image_input.reshape((batch_size, channels, grid_size, patch_size, grid_size, patch_size))
        patches = patches.transpose((0, 2, 4, 1, 3, 5))
        patches = patches.reshape((batch_size, seq_len, channels * patch_size * patch_size))
        return _linear(patches, patch_weight_mx, patch_bias_mx) + pos_emb_mx

    hidden_seed = embeddings_only(image_mx)
    mx.eval(hidden_seed)

    def layer0_only(hidden):
        residual = hidden
        x = _layer_norm(hidden, ln1_w, ln1_b, ln_eps)
        q = _linear(x, q_w, q_b).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
        k = _linear(x, k_w, k_b).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
        v = _linear(x, v_w, v_b).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
        attn = _attention(q, k, v, scaling).reshape((batch_size, seq_len, hidden_size))
        hidden = residual + _linear(attn, o_w, o_b)
        residual = hidden
        x = _layer_norm(hidden, ln2_w, ln2_b, ln_eps)
        mlp = _linear(_gelu_pytorch_tanh(_linear(x, fc1_w, fc1_b)), fc2_w, fc2_b)
        return residual + mlp

    def head_only(hidden):
        vision_hidden = _layer_norm(hidden, post_ln_w, post_ln_b, ln_eps)
        return _linear(vision_hidden, proj_w, proj_b)

    def full_path(image_input):
        hidden = embeddings_only(image_input)
        hidden = layer0_only(hidden)
        return head_only(hidden)

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "stream_key": args.stream_key,
        "stream_active": bool(image_mask.detach().cpu().numpy().astype(bool).all()),
        "default_device": str(mx.default_device()),
        "load_sec": round(load_sec, 6),
        "vision_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": int(vision_model.config.num_hidden_layers),
            "num_attention_heads": num_heads,
            "patch_size": patch_size,
            "num_patches": seq_len,
        },
        "probes": [
            _probe("embeddings_only", embeddings_only, image_mx),
            _probe("layer0_only", layer0_only, hidden_seed),
            _probe("head_only", head_only, hidden_seed),
            _probe("full_path_1layer", full_path, image_mx),
        ],
    }

    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

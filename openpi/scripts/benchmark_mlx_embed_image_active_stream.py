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
    benchmark_iters: int = 3
    output_json: str | None = "artifacts/quality/mlx_embed_image_active_stream.json"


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
        raise FileNotFoundError(
            f"Expected converted PyTorch weights at {weight_path}. "
            "Convert a JAX checkpoint first with examples/convert_jax_model_to_pytorch.py."
        )
    return train_config.model.load_pytorch(train_config, str(weight_path))


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None) -> mx.array:
    y = mx.matmul(x, mx.transpose(weight))
    return y if bias is None else y + bias


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    mean = mx.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    var = mx.mean(centered * centered, axis=-1, keepdims=True)
    normed = centered * mx.rsqrt(var + eps)
    return normed * weight + bias


def _gelu_pytorch_tanh(x: mx.array) -> mx.array:
    coeff = np.float32(np.sqrt(2.0 / np.pi))
    return 0.5 * x * (1.0 + mx.tanh(coeff * (x + 0.044715 * x * x * x)))


def _attention(q: mx.array, k: mx.array, v: mx.array, scaling: float) -> mx.array:
    scores = mx.matmul(q, mx.swapaxes(k, -1, -2)) * scaling
    probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
    out = mx.matmul(probs, v)
    return mx.swapaxes(out, 1, 2)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual_t = torch.from_numpy(np.asarray(actual, dtype=np.float32).copy())
    predicted_t = torch.from_numpy(np.asarray(predicted, dtype=np.float32).copy())
    diff = predicted_t - actual_t
    abs_diff = torch.abs(diff)
    return {
        "max_abs_diff": round(float(torch.max(abs_diff).item()), 8),
        "mean_abs_diff": round(float(torch.mean(abs_diff).item()), 8),
        "rms_diff": round(float(torch.sqrt(torch.mean(diff * diff)).item()), 8),
    }


def _extract_stream(images, img_masks, image_keys, stream_key: str):
    for img, img_mask, key in zip(images, img_masks, image_keys, strict=True):
        if key == stream_key:
            return img, img_mask
    raise KeyError(f"Stream {stream_key!r} not found in observation image keys: {image_keys}")


def main(args: Args) -> None:
    train_config = _config.get_config(args.config_name)

    print("stage=load_model")
    start = time.perf_counter()
    model = _load_model(train_config, args.checkpoint_dir)
    load_sec = time.perf_counter() - start
    print(f"load_sec={load_sec:.6f}")

    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(args.device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, torch.device(args.device))
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, torch.device(args.device))

    print("stage=prepare_inputs")
    images, img_masks, _, _, _ = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    image_keys = list(observation.images.keys())
    image, image_mask = _extract_stream(images, img_masks, image_keys, args.stream_key)

    with torch.no_grad():
        vision_start = time.perf_counter()
        vision_outputs = model.paligemma_with_expert.paligemma.vision_tower(image)
        vision_ref = vision_outputs.last_hidden_state.detach().cpu().float().numpy().astype(np.float32)
        vision_sec = time.perf_counter() - vision_start

        embed_start = time.perf_counter()
        image_ref = model.paligemma_with_expert.embed_image(image)
        embed_sec = time.perf_counter() - embed_start
        image_ref = image_ref.detach().cpu().float().numpy().astype(np.float32)

    vision_model = model.paligemma_with_expert.paligemma.vision_tower.vision_model
    projector = model.paligemma_with_expert.paligemma.multi_modal_projector

    patch_embedding = vision_model.embeddings.patch_embedding
    patch_weight = patch_embedding.weight.detach().cpu().float().numpy().astype(np.float32)
    patch_bias = patch_embedding.bias.detach().cpu().float().numpy().astype(np.float32)
    position_embedding = (
        vision_model.embeddings.position_embedding.weight.detach().cpu().float().numpy().astype(np.float32)
    )

    def _layer_constants(layer):
        attn = layer.self_attn
        mlp = layer.mlp
        return {
            "ln1_w": mx.array(layer.layer_norm1.weight.detach().cpu().float().numpy().astype(np.float32)),
            "ln1_b": mx.array(layer.layer_norm1.bias.detach().cpu().float().numpy().astype(np.float32)),
            "ln2_w": mx.array(layer.layer_norm2.weight.detach().cpu().float().numpy().astype(np.float32)),
            "ln2_b": mx.array(layer.layer_norm2.bias.detach().cpu().float().numpy().astype(np.float32)),
            "q_w": mx.array(attn.q_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "q_b": mx.array(attn.q_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "k_w": mx.array(attn.k_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "k_b": mx.array(attn.k_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "v_w": mx.array(attn.v_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "v_b": mx.array(attn.v_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "o_w": mx.array(attn.out_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "o_b": mx.array(attn.out_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "fc1_w": mx.array(mlp.fc1.weight.detach().cpu().float().numpy().astype(np.float32)),
            "fc1_b": mx.array(mlp.fc1.bias.detach().cpu().float().numpy().astype(np.float32)),
            "fc2_w": mx.array(mlp.fc2.weight.detach().cpu().float().numpy().astype(np.float32)),
            "fc2_b": mx.array(mlp.fc2.bias.detach().cpu().float().numpy().astype(np.float32)),
        }

    print("stage=build_constants")
    start = time.perf_counter()
    image_np = image.detach().cpu().float().numpy().astype(np.float32)
    image_mx = mx.array(image_np)
    patch_weight_mx = mx.array(patch_weight.reshape(patch_weight.shape[0], -1))
    patch_bias_mx = mx.array(patch_bias)
    pos_emb_mx = mx.array(position_embedding[None, :, :])
    layer_constants = [_layer_constants(layer) for layer in vision_model.encoder.layers]
    post_ln_w = mx.array(vision_model.post_layernorm.weight.detach().cpu().float().numpy().astype(np.float32))
    post_ln_b = mx.array(vision_model.post_layernorm.bias.detach().cpu().float().numpy().astype(np.float32))
    proj_w = mx.array(projector.linear.weight.detach().cpu().float().numpy().astype(np.float32))
    proj_b = mx.array(projector.linear.bias.detach().cpu().float().numpy().astype(np.float32))
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    batch_size = int(image.shape[0])
    channels = int(image.shape[1])
    hidden_size = int(vision_model.config.hidden_size)
    num_heads = int(vision_model.config.num_attention_heads)
    head_dim = hidden_size // num_heads
    patch_size = int(vision_model.config.patch_size)
    grid_size = int(vision_model.config.image_size // vision_model.config.patch_size)
    seq_len = int(position_embedding.shape[0])
    ln_eps = float(vision_model.config.layer_norm_eps)
    scaling = head_dim**-0.5

    def _vision_forward(image_input: mx.array):
        patches = image_input.reshape((batch_size, channels, grid_size, patch_size, grid_size, patch_size))
        patches = patches.transpose((0, 2, 4, 1, 3, 5))
        patches = patches.reshape((batch_size, seq_len, channels * patch_size * patch_size))

        hidden = _linear(patches, patch_weight_mx, patch_bias_mx) + pos_emb_mx

        for c in layer_constants:
            residual = hidden
            x = _layer_norm(hidden, c["ln1_w"], c["ln1_b"], ln_eps)
            q = _linear(x, c["q_w"], c["q_b"]).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
            k = _linear(x, c["k_w"], c["k_b"]).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
            v = _linear(x, c["v_w"], c["v_b"]).reshape((batch_size, seq_len, num_heads, head_dim)).transpose((0, 2, 1, 3))
            attn = _attention(q, k, v, scaling).reshape((batch_size, seq_len, hidden_size))
            hidden = residual + _linear(attn, c["o_w"], c["o_b"])

            residual = hidden
            x = _layer_norm(hidden, c["ln2_w"], c["ln2_b"], ln_eps)
            mlp = _linear(_gelu_pytorch_tanh(_linear(x, c["fc1_w"], c["fc1_b"])), c["fc2_w"], c["fc2_b"])
            hidden = residual + mlp

        vision_hidden = _layer_norm(hidden, post_ln_w, post_ln_b, ln_eps)
        image_features = _linear(vision_hidden, proj_w, proj_b)
        return vision_hidden, image_features

    print("stage=mlx_first")
    run_fn = _vision_forward
    compile_mode = "eager"
    compile_error = None
    start = time.perf_counter()
    try:
        compiled = mx.compile(_vision_forward)
        vision_first, image_first = compiled(image_mx)
        mx.eval(vision_first, image_first)
        run_fn = compiled
        compile_mode = "compiled"
    except Exception as exc:  # noqa: BLE001
        compile_error = str(exc)
        vision_first, image_first = run_fn(image_mx)
        mx.eval(vision_first, image_first)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_vision = final_image = None
    for _ in range(args.benchmark_iters):
        final_vision, final_image = run_fn(image_mx)
    mx.eval(final_vision, final_image)
    bench_sec = time.perf_counter() - start

    pred_vision = np.array(final_vision)
    pred_image = np.array(final_image)

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
        "stream_key": args.stream_key,
        "stream_active": bool(image_mask.detach().cpu().numpy().astype(bool).all()),
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_embed_image_active_stream_full_vision_tower",
        "notes": [
            "This prototype implements the full active-image SigLIP vision path plus multimodal projector in MLX for one stream.",
            "It intentionally excludes multi-stream policy and prefix assembly, which were already isolated separately.",
        ],
        "compile_mode": compile_mode,
        "compile_error": compile_error,
        "load_sec": round(load_sec, 6),
        "vision_ref_sec": round(vision_sec, 6),
        "embed_ref_sec": round(embed_sec, 6),
        "build_sec": round(build_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "image_shape": list(image.shape),
        "vision_hidden_shape": list(pred_vision.shape),
        "image_features_shape": list(pred_image.shape),
        "vision_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": len(layer_constants),
            "num_attention_heads": num_heads,
            "head_dim": head_dim,
            "intermediate_size": int(vision_model.config.intermediate_size),
            "image_size": int(vision_model.config.image_size),
            "patch_size": patch_size,
            "num_patches": int(position_embedding.shape[0]),
        },
        "vision_hidden_metrics": _metrics(vision_ref, pred_vision),
        "image_features_metrics": _metrics(image_ref, pred_image),
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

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
    benchmark_iters: int = 20
    output_json: str | None = "artifacts/quality/mlx_prefix_layer0_kv.json"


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


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    mean_sq = mx.mean(x * x, axis=-1, keepdims=True)
    normed = x * mx.rsqrt(mean_sq + eps)
    return normed * (1.0 + weight)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([-x2, x1], axis=-1)


def _apply_rope_to_k(k: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    cos_e = cos[:, None, :, :]
    sin_e = sin[:, None, :, :]
    return (k * cos_e) + (_rotate_half(k) * sin_e)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    diff = predicted.astype(np.float32) - actual.astype(np.float32)
    return {
        "max_abs_diff": round(float(np.max(np.abs(diff))), 8),
        "mean_abs_diff": round(float(np.mean(np.abs(diff))), 8),
        "rms_diff": round(float(np.sqrt(np.mean(diff * diff))), 8),
    }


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

    print("stage=embed_prefix")
    images, img_masks, lang_tokens, lang_masks, _ = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    start = time.perf_counter()
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = pi0_pytorch.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    (_, _), past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    prefix_sec = time.perf_counter() - start
    print(f"prefix_sec={prefix_sec:.6f}")

    target_key = past_key_values.key_cache[0].detach().cpu().float().numpy().astype(np.float32)
    target_value = past_key_values.value_cache[0].detach().cpu().float().numpy().astype(np.float32)

    layer = model.paligemma_with_expert.paligemma.language_model.layers[0]
    attn = layer.self_attn
    prefix_embs_np = prefix_embs.detach().cpu().float().numpy().astype(np.float32)
    prefix_position_ids_np = prefix_position_ids.detach().cpu().numpy().astype(np.int32)

    print("stage=build_constants")
    start = time.perf_counter()
    hidden_mx = mx.array(prefix_embs_np)
    pos_ids_mx = mx.array(prefix_position_ids_np)
    input_ln_w = mx.array(layer.input_layernorm.weight.detach().cpu().float().numpy().astype(np.float32))
    k_w = mx.array(attn.k_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    v_w = mx.array(attn.v_proj.weight.detach().cpu().float().numpy().astype(np.float32))
    k_b = None if attn.k_proj.bias is None else mx.array(attn.k_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    v_b = None if attn.v_proj.bias is None else mx.array(attn.v_proj.bias.detach().cpu().float().numpy().astype(np.float32))
    head_dim = int(attn.head_dim)
    num_kv_heads = int(attn.k_proj.weight.shape[0] // head_dim)
    rotary_dummy = torch.zeros(
        prefix_embs.shape[0],
        prefix_embs.shape[1],
        head_dim,
        dtype=prefix_embs.dtype,
        device=prefix_embs.device,
    )
    cos_torch, sin_torch = model.paligemma_with_expert.paligemma.language_model.rotary_emb(
        rotary_dummy, prefix_position_ids
    )
    cos_mx = mx.array(cos_torch.detach().cpu().float().numpy().astype(np.float32))
    sin_mx = mx.array(sin_torch.detach().cpu().float().numpy().astype(np.float32))
    rms_eps = float(layer.input_layernorm.eps)
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    def layer0_prefix_kv(
        hidden_input: mx.array,
        position_ids_input: mx.array,
        input_ln_w_mx: mx.array,
        k_w_mx: mx.array,
        k_b_mx: mx.array | None,
        v_w_mx: mx.array,
        v_b_mx: mx.array | None,
        cos_input: mx.array,
        sin_input: mx.array,
    ) -> tuple[mx.array, mx.array]:
        hidden_norm = _rms_norm(hidden_input, input_ln_w_mx, rms_eps)
        k = _linear(hidden_norm, k_w_mx, k_b_mx)
        v = _linear(hidden_norm, v_w_mx, v_b_mx)
        batch_size, prefix_len, _ = hidden_norm.shape
        k = k.reshape((batch_size, prefix_len, num_kv_heads, head_dim)).transpose((0, 2, 1, 3))
        v = v.reshape((batch_size, prefix_len, num_kv_heads, head_dim)).transpose((0, 2, 1, 3))
        k = _apply_rope_to_k(k, cos_input, sin_input)
        return k, v

    compiled = mx.compile(layer0_prefix_kv)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_key, first_value = compiled(hidden_mx, pos_ids_mx, input_ln_w, k_w, k_b, v_w, v_b, cos_mx, sin_mx)
    mx.eval(first_key, first_value)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_key = final_value = None
    for _ in range(args.benchmark_iters):
        final_key, final_value = compiled(hidden_mx, pos_ids_mx, input_ln_w, k_w, k_b, v_w, v_b, cos_mx, sin_mx)
    mx.eval(final_key, final_value)
    bench_sec = time.perf_counter() - start

    pred_key = np.array(final_key)
    pred_value = np.array(final_value)
    key_metrics = _metrics(target_key, pred_key)
    value_metrics = _metrics(target_value, pred_value)

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_prefix_layer0_kv",
        "notes": [
            "This prototype uses real PyTorch embed_prefix() outputs as the prefix hidden-state source.",
            "It implements only prefix-side layer0 K/V generation for the paligemma language model.",
            "It does not yet replace image/language embedding generation or multi-layer cache propagation.",
        ],
        "load_sec": round(load_sec, 6),
        "prefix_sec": round(prefix_sec, 6),
        "build_sec": round(build_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "prefix_hidden_shape": list(prefix_embs_np.shape),
        "prefix_position_ids_shape": list(prefix_position_ids_np.shape),
        "target_key_shape": list(target_key.shape),
        "target_value_shape": list(target_value.shape),
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "key_metrics": key_metrics,
        "value_metrics": value_metrics,
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

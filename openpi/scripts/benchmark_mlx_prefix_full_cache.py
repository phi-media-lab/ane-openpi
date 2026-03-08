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
    benchmark_iters: int = 3
    output_json: str | None = "artifacts/quality/mlx_prefix_full_cache.json"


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


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    cos_e = cos[:, None, :, :]
    sin_e = sin[:, None, :, :]
    return (q * cos_e) + (_rotate_half(q) * sin_e), (k * cos_e) + (_rotate_half(k) * sin_e)


def _repeat_kv(hidden_states: mx.array, n_rep: int) -> mx.array:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = mx.expand_dims(hidden_states, axis=2)
    expanded = mx.broadcast_to(expanded, (batch, num_kv_heads, n_rep, seq_len, head_dim))
    return expanded.reshape((batch, num_kv_heads * n_rep, seq_len, head_dim))


def _gelu_pytorch_tanh(x: mx.array) -> mx.array:
    coeff = np.float32(np.sqrt(2.0 / np.pi))
    return 0.5 * x * (1.0 + mx.tanh(coeff * (x + 0.044715 * x * x * x)))


def _attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    attention_mask: mx.array,
    scaling: float,
    num_key_value_groups: int,
) -> mx.array:
    k_full = _repeat_kv(k, num_key_value_groups)
    v_full = _repeat_kv(v, num_key_value_groups)
    scores = mx.matmul(q, mx.swapaxes(k_full, -1, -2)) * scaling
    scores = scores + attention_mask[:, :, :, : k_full.shape[-2]]
    probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
    out = mx.matmul(probs, v_full)
    return mx.swapaxes(out, 1, 2)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    diff = predicted.astype(np.float32) - actual.astype(np.float32)
    return {
        "max_abs_diff": round(float(np.max(np.abs(diff))), 8),
        "mean_abs_diff": round(float(np.mean(np.abs(diff))), 8),
        "rms_diff": round(float(np.sqrt(np.mean(diff * diff))), 8),
    }


def _aggregate_layer_metrics(layer_metrics: list[dict[str, float]]) -> dict[str, float]:
    return {
        "avg_max_abs_diff": round(float(np.mean([m["max_abs_diff"] for m in layer_metrics])), 8),
        "avg_mean_abs_diff": round(float(np.mean([m["mean_abs_diff"] for m in layer_metrics])), 8),
        "avg_rms_diff": round(float(np.mean([m["rms_diff"] for m in layer_metrics])), 8),
        "worst_max_abs_diff": round(float(np.max([m["max_abs_diff"] for m in layer_metrics])), 8),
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

    target_key = np.stack([k.detach().cpu().float().numpy().astype(np.float32) for k in past_key_values.key_cache], axis=0)
    target_value = np.stack([v.detach().cpu().float().numpy().astype(np.float32) for v in past_key_values.value_cache], axis=0)

    prefix_hidden_np = prefix_embs.detach().cpu().float().numpy().astype(np.float32)
    attn_mask_np = prefix_att_2d_masks_4d.detach().cpu().float().numpy().astype(np.float32)

    language_model = model.paligemma_with_expert.paligemma.language_model
    rotary_dummy = torch.zeros(
        prefix_embs.shape[0],
        prefix_embs.shape[1],
        language_model.layers[0].self_attn.head_dim,
        dtype=prefix_embs.dtype,
        device=prefix_embs.device,
    )
    cos_torch, sin_torch = language_model.rotary_emb(rotary_dummy, prefix_position_ids)

    def layer_constants(layer):
        attn = layer.self_attn
        mlp = layer.mlp
        q_out = attn.q_proj.weight.shape[0]
        k_out = attn.k_proj.weight.shape[0]
        v_out = attn.v_proj.weight.shape[0]
        o_out = attn.o_proj.weight.shape[0]
        return {
            "input_ln_w": mx.array(layer.input_layernorm.weight.detach().cpu().float().numpy().astype(np.float32)),
            "post_ln_w": mx.array(layer.post_attention_layernorm.weight.detach().cpu().float().numpy().astype(np.float32)),
            "q_w": mx.array(attn.q_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "k_w": mx.array(attn.k_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "v_w": mx.array(attn.v_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "o_w": mx.array(attn.o_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "q_b": mx.array(np.zeros((q_out,), dtype=np.float32))
            if attn.q_proj.bias is None
            else mx.array(attn.q_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "k_b": mx.array(np.zeros((k_out,), dtype=np.float32))
            if attn.k_proj.bias is None
            else mx.array(attn.k_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "v_b": mx.array(np.zeros((v_out,), dtype=np.float32))
            if attn.v_proj.bias is None
            else mx.array(attn.v_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "o_b": mx.array(np.zeros((o_out,), dtype=np.float32))
            if attn.o_proj.bias is None
            else mx.array(attn.o_proj.bias.detach().cpu().float().numpy().astype(np.float32)),
            "gate_w": mx.array(mlp.gate_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "up_w": mx.array(mlp.up_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
            "down_w": mx.array(mlp.down_proj.weight.detach().cpu().float().numpy().astype(np.float32)),
        }

    print("stage=build_constants")
    start = time.perf_counter()
    layer_constants_list = [layer_constants(layer) for layer in language_model.layers]
    hidden_mx = mx.array(prefix_hidden_np)
    attn_mask_mx = mx.array(attn_mask_np)
    cos_mx = mx.array(cos_torch.detach().cpu().float().numpy().astype(np.float32))
    sin_mx = mx.array(sin_torch.detach().cpu().float().numpy().astype(np.float32))
    build_sec = time.perf_counter() - start
    print(f"build_sec={build_sec:.6f}")

    head_dim = int(language_model.layers[0].self_attn.head_dim)
    num_heads = int(language_model.layers[0].self_attn.q_proj.weight.shape[0] // head_dim)
    num_kv_heads = int(language_model.layers[0].self_attn.k_proj.weight.shape[0] // head_dim)
    num_kv_groups = int(language_model.layers[0].self_attn.num_key_value_groups)
    scaling = float(language_model.layers[0].self_attn.scaling)
    rms_eps = float(language_model.layers[0].input_layernorm.eps)

    def run_layer(
        hidden: mx.array,
        attn_mask: mx.array,
        cos: mx.array,
        sin: mx.array,
        c: dict[str, mx.array],
    ):
        residual = hidden
        hidden_norm = _rms_norm(hidden, c["input_ln_w"], rms_eps)
        q = _linear(hidden_norm, c["q_w"], c["q_b"]).reshape((hidden.shape[0], hidden.shape[1], num_heads, head_dim)).transpose((0, 2, 1, 3))
        k = _linear(hidden_norm, c["k_w"], c["k_b"]).reshape((hidden.shape[0], hidden.shape[1], num_kv_heads, head_dim)).transpose((0, 2, 1, 3))
        v = _linear(hidden_norm, c["v_w"], c["v_b"]).reshape((hidden.shape[0], hidden.shape[1], num_kv_heads, head_dim)).transpose((0, 2, 1, 3))
        q, k = _apply_rope(q, k, cos, sin)
        attn_out = _attention(q, k, v, attn_mask, scaling, num_kv_groups)
        attn_out = attn_out.reshape((hidden.shape[0], hidden.shape[1], -1))
        attn_out = _linear(attn_out, c["o_w"], c["o_b"])
        hidden = residual + attn_out

        residual = hidden
        hidden_norm = _rms_norm(hidden, c["post_ln_w"], rms_eps)
        mlp_hidden = _gelu_pytorch_tanh(_linear(hidden_norm, c["gate_w"], None)) * _linear(hidden_norm, c["up_w"], None)
        mlp_out = _linear(mlp_hidden, c["down_w"], None)
        hidden = residual + mlp_out
        return hidden, k, v

    def full_prefix_cache(hidden_input: mx.array, attn_mask: mx.array, cos: mx.array, sin: mx.array):
        hidden = hidden_input
        key_caches = []
        value_caches = []
        for c in layer_constants_list:
            hidden, key_cache, value_cache = run_layer(hidden, attn_mask, cos, sin, c)
            key_caches.append(key_cache)
            value_caches.append(value_cache)
        return hidden, mx.stack(key_caches, axis=0), mx.stack(value_caches, axis=0)

    print("stage=mlx_first")
    start = time.perf_counter()
    first_hidden, first_key, first_value = full_prefix_cache(hidden_mx, attn_mask_mx, cos_mx, sin_mx)
    mx.eval(first_hidden, first_key, first_value)
    first_sec = time.perf_counter() - start
    print(f"first_sec={first_sec:.6f}")

    print("stage=mlx_benchmark")
    start = time.perf_counter()
    final_hidden = final_key = final_value = None
    for _ in range(args.benchmark_iters):
        final_hidden, final_key, final_value = full_prefix_cache(hidden_mx, attn_mask_mx, cos_mx, sin_mx)
    mx.eval(final_hidden, final_key, final_value)
    bench_sec = time.perf_counter() - start

    pred_key = np.array(final_key)
    pred_value = np.array(final_value)
    key_layer_metrics = [_metrics(target_key[idx], pred_key[idx]) for idx in range(pred_key.shape[0])]
    value_layer_metrics = [_metrics(target_value[idx], pred_value[idx]) for idx in range(pred_value.shape[0])]

    results = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "observation_path": args.observation_path,
        "device": args.device,
        "benchmark_iters": args.benchmark_iters,
        "default_device": str(mx.default_device()),
        "prototype": "native_mlx_prefix_full_cache",
        "notes": [
            "This prototype uses real PyTorch embed_prefix() outputs as the prefix hidden-state source.",
            "It implements full 18-layer prefix-side attention/MLP propagation for the paligemma language model.",
            "It still does not replace image/language embedding generation.",
        ],
        "load_sec": round(load_sec, 6),
        "prefix_sec": round(prefix_sec, 6),
        "build_sec": round(build_sec, 6),
        "first_sec": round(first_sec, 6),
        "benchmark_total_sec": round(bench_sec, 6),
        "benchmark_ms_per_iter": round(bench_sec * 1000.0 / args.benchmark_iters, 6),
        "prefix_hidden_shape": list(prefix_hidden_np.shape),
        "attention_mask_shape": list(attn_mask_np.shape),
        "packed_key_shape": list(pred_key.shape),
        "packed_value_shape": list(pred_value.shape),
        "key_metrics_aggregate": _aggregate_layer_metrics(key_layer_metrics),
        "value_metrics_aggregate": _aggregate_layer_metrics(value_layer_metrics),
        "layer0_key_metrics": key_layer_metrics[0],
        "layer0_value_metrics": value_layer_metrics[0],
        "layer17_key_metrics": key_layer_metrics[-1],
        "layer17_value_metrics": value_layer_metrics[-1],
    }
    _write_json(args.output_json, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

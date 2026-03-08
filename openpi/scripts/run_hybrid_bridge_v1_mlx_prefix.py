import dataclasses
import json
import pathlib
import time

import coremltools as ct
import mlx.core as mx
import numpy as np
import torch
import tyro

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import download
from openpi.shared import observation_io
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    """Run host-bridge MLX prefix cache generation into Bridge V1 ANE rollout8."""

    config_name: str = "pi0_aloha_sim"
    checkpoint_dir: str | None = None
    model_path: str = "artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.mlpackage"
    compiled_model_path: str | None = None
    observation_path: str | None = None
    device: str = "cpu"
    compute_unit: str = "cpu_and_ne"
    seed: int = 0
    warmup_iters: int = 1
    benchmark_iters: int = 3
    save_feed_npz: str | None = None
    output_json: str | None = "artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_cpu_and_ne.json"


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def _compute_unit(name: str) -> ct.ComputeUnit:
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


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


def _full_prefix_cache_mlx(model, observation, *, device: torch.device, seed: int):
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)  # noqa: SLF001

    prefix_start = time.perf_counter()
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = pi0_pytorch.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    prefix_sec = time.perf_counter() - prefix_start

    prefix_hidden_np = prefix_embs.detach().cpu().float().numpy().astype(np.float32)
    attn_mask_np = prefix_att_2d_masks_4d.detach().cpu().float().numpy().astype(np.float32)
    state_np = state.detach().cpu().numpy().astype(np.float16)
    prefix_pad_masks_np = prefix_pad_masks.detach().cpu().numpy().astype(np.int32)
    prefix_offsets_np = torch.sum(prefix_pad_masks, dim=-1, dtype=torch.int64)[:, None].detach().cpu().numpy().astype(np.int32)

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

    build_start = time.perf_counter()
    layer_constants_list = [layer_constants(layer) for layer in language_model.layers]
    hidden_mx = mx.array(prefix_hidden_np)
    attn_mask_mx = mx.array(attn_mask_np)
    cos_mx = mx.array(cos_torch.detach().cpu().float().numpy().astype(np.float32))
    sin_mx = mx.array(sin_torch.detach().cpu().float().numpy().astype(np.float32))
    build_sec = time.perf_counter() - build_start

    head_dim = int(language_model.layers[0].self_attn.head_dim)
    num_heads = int(language_model.layers[0].self_attn.q_proj.weight.shape[0] // head_dim)
    num_kv_heads = int(language_model.layers[0].self_attn.k_proj.weight.shape[0] // head_dim)
    num_kv_groups = int(language_model.layers[0].self_attn.num_key_value_groups)
    scaling = float(language_model.layers[0].self_attn.scaling)
    rms_eps = float(language_model.layers[0].input_layernorm.eps)

    def run_layer(hidden: mx.array, attn_mask: mx.array, cos: mx.array, sin: mx.array, c: dict[str, mx.array]):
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

    emitter_start = time.perf_counter()
    hidden = hidden_mx
    key_caches = []
    value_caches = []
    for c in layer_constants_list:
        hidden, key_cache, value_cache = run_layer(hidden, attn_mask_mx, cos_mx, sin_mx, c)
        key_caches.append(key_cache)
        value_caches.append(value_cache)
    packed_key = mx.stack(key_caches, axis=0)
    packed_value = mx.stack(value_caches, axis=0)
    mx.eval(hidden, packed_key, packed_value)
    emitter_sec = time.perf_counter() - emitter_start

    torch.manual_seed(seed)
    x_init = model.sample_noise((observation.state.shape[0], model.config.action_horizon, model.config.action_dim), device)
    x_init_np = x_init.to(dtype=torch.float16).detach().cpu().numpy()

    feed = {
        "x_init": x_init_np,
        "state_workaround": state_np,
        "key_cache_packed": np.array(packed_key, copy=True).astype(np.float16),
        "value_cache_packed": np.array(packed_value, copy=True).astype(np.float16),
    }
    meta = {
        "prefix_sec": round(prefix_sec, 6),
        "mlx_build_sec": round(build_sec, 6),
        "mlx_emitter_sec": round(emitter_sec, 6),
        "prefix_len": int(prefix_pad_masks_np.shape[1]),
        "num_layers": int(feed["key_cache_packed"].shape[0]),
        "feed_shapes": {key: list(value.shape) for key, value in feed.items()},
        "frozen_aux_keys": ["prefix_pad_masks", "prefix_offsets"],
        "frozen_aux_shapes": {
            "prefix_pad_masks": list(prefix_pad_masks_np.shape),
            "prefix_offsets": list(prefix_offsets_np.shape),
        },
        "notes": [
            "This host-bridge path still uses PyTorch embed_prefix() to supply prefix hidden states.",
            "MLX generates the full 18-layer packed KV cache that is consumed by Bridge V1.",
        ],
    }
    return feed, meta


def main(args: Args) -> None:
    results: dict[str, object] = {
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "model_path": str(pathlib.Path(args.model_path).resolve()),
        "compiled_model_path": str(pathlib.Path(args.compiled_model_path).resolve()) if args.compiled_model_path else None,
        "observation_path": args.observation_path,
        "device": args.device,
        "compute_unit": args.compute_unit,
        "seed": args.seed,
        "warmup_iters": args.warmup_iters,
        "benchmark_iters": args.benchmark_iters,
        "save_feed_npz": args.save_feed_npz,
        "bridge_mode": "mlx_full_prefix_hostbridge",
    }
    _write_json(args.output_json, results)

    device = torch.device(args.device)
    start = time.perf_counter()
    train_config, model = _load_model(args)
    results["load_sec"] = round(time.perf_counter() - start, 6)
    _write_json(args.output_json, results)
    print(f"stage=load_model load_sec={results['load_sec']:.6f}")

    model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    model = model.float().to(device)
    model.eval()

    if args.observation_path is not None:
        observation = observation_io.load_observation_npz(args.observation_path, device)
    else:
        observation = observation_io.build_fake_observation(train_config.model, 1, device)

    feed, meta = _full_prefix_cache_mlx(model, observation, device=device, seed=args.seed)
    results.update(meta)
    _write_json(args.output_json, results)
    print(f"stage=mlx_prefix prefix_sec={results['prefix_sec']:.6f} mlx_emitter_sec={results['mlx_emitter_sec']:.6f}")

    if args.save_feed_npz is not None:
        out_npz = pathlib.Path(args.save_feed_npz).resolve()
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_npz, **feed)
        results["saved_feed_npz"] = str(out_npz)
        results["saved_feed_npz_bytes"] = out_npz.stat().st_size
        _write_json(args.output_json, results)

    model_path = pathlib.Path(args.model_path).resolve()
    compiled_path = pathlib.Path(args.compiled_model_path).resolve() if args.compiled_model_path else model_path.with_suffix(".mlmodelc")
    if compiled_path.suffix != ".mlmodelc":
        compiled_path = compiled_path.with_suffix(".mlmodelc")

    if not compiled_path.exists():
        compile_start = time.perf_counter()
        compiled_result = pathlib.Path(ct.models.utils.compile_model(str(model_path), str(compiled_path))).resolve()
        results["compile_sec"] = round(time.perf_counter() - compile_start, 6)
        compiled_path = compiled_result
        results["compiled_model_path"] = str(compiled_path)
        _write_json(args.output_json, results)
        print(f"stage=compile compile_sec={results['compile_sec']:.6f}")
    else:
        results["compile_sec"] = 0.0
        results["compiled_model_path"] = str(compiled_path)
        _write_json(args.output_json, results)

    load_start = time.perf_counter()
    compiled_model = ct.models.CompiledMLModel(str(compiled_path), compute_units=_compute_unit(args.compute_unit))
    results["runtime_load_sec"] = round(time.perf_counter() - load_start, 6)
    _write_json(args.output_json, results)
    print(f"stage=load runtime_load_sec={results['runtime_load_sec']:.6f}")

    source_model = ct.models.MLModel(str(model_path), skip_model_load=True)
    input_names = [spec.name for spec in source_model.get_spec().description.input]
    missing = [name for name in input_names if name not in feed]
    if missing:
        raise ValueError(f"Bridge V1 feed is missing model inputs: {missing}")
    runtime_feed = {name: feed[name] for name in input_names}

    first_start = time.perf_counter()
    first_out = compiled_model.predict(runtime_feed)
    results["first_predict_sec"] = round(time.perf_counter() - first_start, 6)
    results["first_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in first_out.items()}
    _write_json(args.output_json, results)
    print(f"stage=first_predict first_predict_sec={results['first_predict_sec']:.6f}")

    if args.warmup_iters > 0:
        warmup_start = time.perf_counter()
        for _ in range(args.warmup_iters):
            _ = compiled_model.predict(runtime_feed)
        results["warmup_total_sec"] = round(time.perf_counter() - warmup_start, 6)
        results["warmup_ms_per_iter"] = round(results["warmup_total_sec"] * 1000.0 / args.warmup_iters, 6)
        _write_json(args.output_json, results)

    bench_start = time.perf_counter()
    final_out = None
    for _ in range(args.benchmark_iters):
        final_out = compiled_model.predict(runtime_feed)
    total_ms = (time.perf_counter() - bench_start) * 1000.0
    results["benchmark_total_ms"] = round(total_ms, 6)
    results["benchmark_ms_per_iter"] = round(total_ms / args.benchmark_iters, 6)
    results["final_output_shapes"] = {name: list(np.asarray(value).shape) for name, value in final_out.items()}
    _write_json(args.output_json, results)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))

# MLX Prefix Layer0 KV Prototype

日期：2026-03-07

## 目标

验证 `MLX` 是否能在 prefix-side 正确复现 `paligemma.language_model` 第 0 层的 K/V cache 生成。

## 路径

脚本：

- `openpi/scripts/benchmark_mlx_prefix_layer0_kv.py`

当前原型：

- 使用真实 `pi0_base_pytorch_bf16` checkpoint
- 使用真实 `aloha_obs` observation
- 使用真实 `embed_prefix()` 输出作为 prefix hidden-state source
- 在 MLX 中实现：
  - first-layer input RMSNorm
  - `k_proj`
  - `v_proj`
  - real rotary embedding constants from the loaded model
  - layer0 K/V cache emission

不包含：

- image/language embedding generation 的 MLX 复现
- 多层 cache propagation
- 完整 `prepare_prefix()` 替代

## 结果

产物：

- `openpi/artifacts/quality/mlx_prefix_layer0_kv.json`

关键数字：

- `load_sec = 163.033557`
- `prefix_sec = 67.353674`
- `first_sec = 0.128601`
- `benchmark_ms_per_iter = 0.835844`

shape：

- `prefix_hidden_shape = [1, 816, 2048]`
- `target_key_shape = [1, 1, 816, 256]`
- `target_value_shape = [1, 1, 816, 256]`

误差：

- key
  - `max_abs_diff = 1.097e-05`
  - `mean_abs_diff = 3.4e-07`
  - `rms_diff = 6e-07`
- value
  - `max_abs_diff = 1.001e-05`
  - `mean_abs_diff = 2.6e-07`
  - `rms_diff = 5.9e-07`

## 结论

这说明：

- `MLX` 已经可以在真实 prefix hidden-state 上，精确复现第 0 层 K/V cache 生成
- 当前剩余问题已经不再是：
  - RMSNorm / projection / RoPE 等基础算子语义是否可复现
- 当前剩余问题收缩成：
  - 多层 hidden-state propagation
  - full 18-layer packed KV generation

## 下一步

最合理的下一步是：

1. 做 layer0 -> layer1 的 prefix hidden-state propagation 原型
2. 然后再扩到 full 18-layer cache emitter

不建议回头继续扩 suffix-side prototype。

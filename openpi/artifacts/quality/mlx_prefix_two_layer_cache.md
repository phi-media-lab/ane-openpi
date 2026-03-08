# MLX Prefix Two-Layer Cache Prototype

日期：2026-03-07

## 目标

验证 `MLX` 是否能在真实 prefix hidden-state 上，正确复现 `paligemma.language_model` 前两层的 prefix-only propagation 与 layer1 cache 生成。

## 路径

脚本：

- `openpi/scripts/benchmark_mlx_prefix_two_layer_cache.py`

当前原型：

- 使用真实 `pi0_base_pytorch_bf16` checkpoint
- 使用真实 `aloha_obs` observation
- 使用真实 `embed_prefix()` 输出作为 prefix hidden-state source
- 在 MLX 中实现：
  - layer0 attention + residual + MLP
  - layer1 attention + residual + MLP
  - 对齐真实 rotary embedding constants
  - 输出 layer0/layer1 K/V cache

不包含：

- image/language embedding generation 的 MLX 复现
- 第 2 层以上的 hidden-state propagation
- 完整 `prepare_prefix()` 替代

## 结果

产物：

- `openpi/artifacts/quality/mlx_prefix_two_layer_cache.json`

关键数字：

- `load_sec = 161.154234`
- `prefix_sec = 64.005175`
- `first_sec = 1.184185`
- `benchmark_ms_per_iter = 262.637358`

误差：

- layer0 key
  - `max_abs_diff = 1.097e-05`
  - `mean_abs_diff = 3.4e-07`
- layer0 value
  - `max_abs_diff = 9.06e-06`
  - `mean_abs_diff = 2.6e-07`
- layer1 key
  - `max_abs_diff = 1.621e-05`
  - `mean_abs_diff = 5.1e-07`
- layer1 value
  - `max_abs_diff = 7.41e-06`
  - `mean_abs_diff = 5.6e-07`

## 结论

这说明：

- `MLX` 不只是能复现 layer0 K/V
- 它已经能在真实 prefix hidden-state 上正确完成前两层的 attention/MLP propagation，并发出 layer1 cache
- 当前剩余问题已经不再是两层内的语义正确性
- 当前剩余问题收缩成：
  - full 18-layer hidden-state propagation
  - 完整 `key_cache_packed/value_cache_packed` 发射

## 下一步

最合理的下一步是：

1. 不再继续做更多单层或双层 correctness 原型
2. 直接开始 full 18-layer prefix cache propagation 设计/实现
3. 以 Bridge V1 的 packed KV 输出为最终验收口径

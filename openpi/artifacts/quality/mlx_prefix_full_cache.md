# MLX Prefix Full Cache Prototype

日期：2026-03-07

## 目标

验证 `MLX` 是否能在真实 prefix hidden-state 上，完成完整 18 层 prefix-only propagation，并生成 Bridge V1 所需的完整 packed KV cache。

## 路径

脚本：

- `openpi/scripts/benchmark_mlx_prefix_full_cache.py`

当前原型：

- 使用真实 `pi0_base_pytorch_bf16` checkpoint
- 使用真实 `aloha_obs` observation
- 使用真实 `embed_prefix()` 输出作为 prefix hidden-state source
- 在 MLX 中实现完整 18 层：
  - attention
  - residual
  - MLP
  - packed key/value cache emission

不包含：

- image/language embedding generation 的 MLX 复现
- 直接从 observation 到 prefix hidden-state 的 MLX 端生成

## 结果

产物：

- `openpi/artifacts/quality/mlx_prefix_full_cache.json`

关键数字：

- `load_sec = 163.385117`
- `prefix_sec = 66.606675`
- `build_sec = 64.137705`
- `first_sec = 68.145429`
- `benchmark_ms_per_iter = 9319.463028`

输出 shape：

- `packed_key_shape = [18, 1, 1, 816, 256]`
- `packed_value_shape = [18, 1, 1, 816, 256]`

聚合误差：

- key aggregate
  - `avg_max_abs_diff = 2.793e-05`
  - `avg_mean_abs_diff = 1.04e-06`
  - `worst_max_abs_diff = 9.155e-05`
- value aggregate
  - `avg_max_abs_diff = 4.619e-05`
  - `avg_mean_abs_diff = 2.05e-06`
  - `worst_max_abs_diff = 0.00023627`

边界层误差：

- layer0 key `max_abs_diff = 1.097e-05`
- layer17 key `max_abs_diff = 9.155e-05`
- layer0 value `max_abs_diff = 9.06e-06`
- layer17 value `max_abs_diff = 0.00023627`

## 结论

这说明：

- `MLX` 已经能在真实 prefix hidden-state 上完成完整 18 层 propagation
- 并发出与 Bridge V1 完全对齐的 packed KV cache
- 误差没有随层数出现失控放大

当前剩余问题已经不再是 prefix cache generation 的语义正确性。
当前剩余问题收缩成：

- image/language embedding generation 是否也要迁到 MLX
- 如何把这个 full-cache emitter 接到 Bridge V1 runtime driver
- 是否值得为性能继续做 MLX compiled/full-kernel 优化

## 下一步

最合理的下一步是：

1. 不再继续做更多 correctness 原型
2. 直接做 `MLX prefix emitter -> Bridge V1 driver` 集成
3. 然后再决定是否值得继续追 MLX 性能优化

# MLX Embed Prefix Assembly Prototype

日期：2026-03-08

## 目标

验证 `MLX` 是否能在 host-side image embeddings 已存在的前提下，正确复现 `embed_prefix()` 的 assembly 部分：

- language token embedding
- image/lang concat
- `prefix_embs`
- `prefix_pad_masks`
- `prefix_att_masks`

## 路径

脚本：

- `openpi/scripts/benchmark_mlx_embed_prefix_assembly.py`

当前原型：

- 使用真实 `pi0_base_pytorch_bf16` checkpoint
- 使用真实 `aloha_obs` observation
- 图像 embedding 仍由 host-side PyTorch 生成
- language token embedding 与 prefix assembly 在 MLX 中完成

## 结果

产物：

- `openpi/artifacts/quality/mlx_embed_prefix_assembly.json`

关键数字：

- `load_sec = 161.220892`
- `prefix_sec = 1.481317`
- `build_sec = 15.777911`
- `first_sec = 0.863221`
- `benchmark_ms_per_iter = 0.067273`

误差：

- embeddings
  - `max_abs_diff = 3.052e-05`
  - `mean_abs_diff = 4e-08`
  - `rms_diff = 2.4e-07`
- pad mask
  - `all_equal = true`
- att mask
  - `all_equal = true`

## 结论

这说明：

- `embed_prefix()` 的 assembly 部分已经能被 `MLX` 正确承接
- 当前剩余问题不再是：
  - language token embedding
  - concat / mask / att-mask 结构拼装
- 当前剩余问题已经收缩成：
  - active image stream 的 vision path 是否迁到 `MLX`
  - inactive image streams 采用什么 cheap path

## 下一步

最合理的下一步是：

1. 不再继续做 `embed_prefix` assembly correctness 原型
2. 直接针对 active image stream 做 `MLX` vision path 原型
3. 再决定 inactive image streams 的表示策略

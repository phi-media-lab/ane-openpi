# MLX Active Image Stream Vision Path

日期：2026-03-08

## 目标

验证当前唯一 active 的图像流 `base_0_rgb` 是否可以在 `MLX` 中复现完整 `embed_image()` 路径：

- SigLIP patch embedding
- 27-layer vision encoder
- post-layernorm
- multimodal projector

输出目标：`image_features [1, 256, 2048]`

对应脚本：

- `openpi/scripts/benchmark_mlx_embed_image_active_stream.py`

对应结果：

- `openpi/artifacts/quality/mlx_embed_image_active_stream.json`

## 结果

真实配置：

- `stream_key = base_0_rgb`
- `hidden_size = 1152`
- `num_hidden_layers = 27`
- `num_attention_heads = 16`
- `patch_size = 14`
- `num_patches = 256`

时延：

- `load_sec = 168.121633`
- `vision_ref_sec = 10.670244`
- `embed_ref_sec = 0.476992`
- `build_sec = 0.666062`
- `first_sec = 0.955769`
- `benchmark_ms_per_iter = 231.413667`

运行方式：

- `default_device = Device(gpu, 0)`
- `compile_mode = eager`
- `mlx.compile` 当前未跑通，报错：
  - `Attempting to eval an array during function transformations like compile or vmap is not allowed.`

数值对齐：

- vision hidden:
  - `max_abs_diff = 3.4142e-04`
  - `mean_abs_diff = 2.11e-06`
  - `rms_diff = 3.62e-06`
- image features:
  - `max_abs_diff = 1.2589e-04`
  - `mean_abs_diff = 1.45e-06`
  - `rms_diff = 2.69e-06`

## 结论

active image stream 的完整 vision path 语义已经对齐。

这意味着当前 `MLX embed_prefix` 的剩余问题不再是：

- active 图像塔能不能正确复现

而是：

- inactive image streams 如何走 cheap path
- active stream 是否值得继续追 `mlx.compile` 和性能优化
- 是否需要把其余两路图像塔也迁到 `MLX`

## 一句话

`base_0_rgb` 的 full vision tower + projector 已经在 `MLX` 中跑通并与 PyTorch 对齐；当前剩余问题是多路策略和性能，而不是语义正确性。

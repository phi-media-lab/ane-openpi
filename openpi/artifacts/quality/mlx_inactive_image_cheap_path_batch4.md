# MLX Inactive Image Cheap Path Batch4

日期：2026-03-08

## 目标

把 inactive image stream cheap path 从单 sample 扩到 4 条真实 observation，确认这不是偶然成立。

对应脚本：

- `openpi/scripts/benchmark_mlx_inactive_image_cheap_path.py`

对应结果：

- `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.json`

## 设置

4 条 observation：

- `aloha_sim_row000000.npz`
- `aloha_sim_row001024.npz`
- `aloha_sim_row002048.npz`
- `aloha_sim_row004096.npz`

cheap path：

- `base_0_rgb` 继续走真实 `embed_image()`
- `left_wrist_0_rgb` / `right_wrist_0_rgb` 用 `zero [1, 256, 2048]`
- `prefix_pad_masks` 保持不变

## 聚合结果

- `num_observations = 4`
- `avg_prefix_ref_sec = 60.584738`
- `avg_prefix_cheap_sec = 59.1374695`
- `avg_rollout_ref_sec = 8.33879475`
- `avg_rollout_cheap_sec = 1.31116375`

active prefix cache：

- `avg_key_cache_active_max_abs_diff = 0.0`
- `avg_value_cache_active_max_abs_diff = 0.0`

rollout：

- `avg_rollout_max_abs_diff = 0.0`
- `avg_rollout_mean_abs_diff = 0.0`
- `avg_rollout_rms_diff = 0.0`
- `all_zero_rollout_diff = true`

## 结论

在当前 4 条真实 observation 上：

- inactive image streams 的 cheap zero path 没有改变 active prefix cache
- 也没有改变 `rollout8` 输出

因此，这条策略已经不再只是单 sample 现象，可以作为当前默认策略写入架构判断。

## 一句话

`MLX embed_prefix` 当前不需要默认迁移 inactive 两路图像塔；在 batch4 真实 observation 上，cheap zero path 仍然完全不改变 `rollout8` 结果。

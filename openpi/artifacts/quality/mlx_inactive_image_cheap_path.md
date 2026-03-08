# MLX Inactive Image Cheap Path

日期：2026-03-08

## 目标

验证当前 observation 下的 inactive 图像流是否可以不跑真实 `embed_image()`，而直接使用零占位 embedding，且不改变：

- active prefix cache
- `rollout8` 最终输出

对应脚本：

- `openpi/scripts/benchmark_mlx_inactive_image_cheap_path.py`

对应结果：

- `openpi/artifacts/quality/mlx_inactive_image_cheap_path.json`

## 设置

真实 observation：

- `base_0_rgb`: active
- `left_wrist_0_rgb`: inactive
- `right_wrist_0_rgb`: inactive

cheap path：

- active stream 继续走真实 `embed_image()`
- inactive streams 直接用 `zero [1, 256, 2048]`
- `prefix_pad_masks` 保持不变

## 结果

时延：

- `prefix_ref_sec = 68.016325`
- `prefix_cheap_sec = 65.884991`
- `rollout_ref_sec = 10.268205`
- `rollout_cheap_sec = 1.732096`

prefix cache 对比：

- active slice key cache:
  - `max_abs_diff = 0.0`
- active slice value cache:
  - `max_abs_diff = 0.0`
- inactive slice当然发生变化：
  - key `max_abs_diff = 16.38183022`
  - value `max_abs_diff = 28.03966522`

rollout 对比：

- `max_abs_diff = 0.0`
- `mean_abs_diff = 0.0`
- `rms_diff = 0.0`

## 结论

在当前 observation 和当前 bridge/rollout 口径下：

- inactive image streams 可以安全走 cheap zero path
- 这不会改变 active prefix cache
- 也不会改变 `rollout8` 输出

因此，`MLX embed_prefix` 当前不需要默认迁移 inactive 两路 vision tower。

## 一句话

当前 sample 上，inactive 图像流可以直接 zero-fill，而不改变最终 `rollout8` 结果；`MLX embed_prefix` 剩余主问题已经收缩成 active stream 的性能优化，而不是多路语义正确性。

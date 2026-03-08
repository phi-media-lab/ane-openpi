# MLX Embed Prefix Design

日期：2026-03-08

## 1. 目标

定义 `MLX embed_prefix()` 替代的实现边界。

这里讨论的不是整个 `prepare_prefix()`，而是更前面的 prefix embedding 阶段：

- 多路图像 embedding
- 语言 token embedding
- `prefix_embs`
- `prefix_pad_masks`
- `prefix_att_masks`

目标是回答：

> `embed_prefix()` 里哪些部分值得迁到 `MLX`，哪些部分短期可以继续 host-side 保留。

## 2. 真实 contract

对应产物：

- `openpi/scripts/inspect_embed_prefix_contract.py`
- `openpi/artifacts/quality/embed_prefix_contract_pi0_base_aloha_obs.json`

在当前 `pi0_base + aloha_obs` 下，真实 contract 是：

### 输入

- state
  - `[1, 32]`
- 图像流 3 路
  - `base_0_rgb [1, 3, 224, 224]`
  - `left_wrist_0_rgb [1, 3, 224, 224]`
  - `right_wrist_0_rgb [1, 3, 224, 224]`
- 图像 mask 3 路
  - 每路 `[1]`
- 语言 token
  - `lang_tokens [1, 48]`
- 语言 mask
  - `lang_masks [1, 48]`

### 中间结果

- 每路 image embedding
  - `[1, 256, 2048]`
- 语言 embedding
  - `[1, 48, 2048]`

### 输出

- `prefix_embs [1, 816, 2048]`
- `prefix_pad_masks [1, 816]`
- `prefix_att_masks [1, 816]`

### 当前 observation 下的 active token

- `prefix_len = 816`
- `prefix_active_tokens = 260`
- `lang_active_tokens = 4`

这意味着：

- 结构长度由 3 路图像固定撑到 `816`
- 但当前 active 内容只有：
  - 1 路有效图像流
  - 4 个有效语言 token

## 3. 当前成本分布

从真实 contract 提取结果看：

- `embed_prefix_sec = 1.946449`
- 单路图像 embedding 耗时：
  - `base_0_rgb = 11.247871`
  - `left_wrist_0_rgb = 0.624799`
  - `right_wrist_0_rgb = 0.483301`
- `lang_embed_sec = 0.002049`

解释：

- 真正重的是图像塔，尤其是唯一 active 的主视角 `base_0_rgb`
- 语言 embedding 和 mask 拼装基本不构成成本

因此，如果考虑 `MLX embed_prefix()`，最关键的决策不是 token embedding，而是：

- 图像塔要不要迁
- 哪些图像流必须迁
- inactive 图像流是否要保留 full structural length 但允许 cheap path

## 4. 推荐拆分

### Phase A: MLX Prefix Assembly

目标：

- 不碰图像塔
- 先把下面这些迁到 `MLX`：
  - 语言 token embedding
  - image/lang concat
  - `prefix_pad_masks`
  - `prefix_att_masks`
  - `prefix_offsets`

输入：

- host-side image embeddings
- language tokens / masks

输出：

- `prefix_embs`
- `prefix_pad_masks`
- `prefix_att_masks`

价值：

- 先把 `embed_prefix()` 的结构拼装从 PyTorch 中拆出来
- 不提前承担 vision tower 迁移成本

当前状态：

- 已完成 `MLX prefix assembly` 原型
- 结果见：
  - `openpi/scripts/benchmark_mlx_embed_prefix_assembly.py`
  - `openpi/artifacts/quality/mlx_embed_prefix_assembly.json`
  - `openpi/artifacts/quality/mlx_embed_prefix_assembly.md`
- 当前对 `PyTorch embed_prefix()` 的对齐结果：
  - embeddings `max_abs_diff = 3.052e-05`
  - `prefix_pad_masks` 完全一致
  - `prefix_att_masks` 完全一致

这说明：

- `embed_prefix()` 的 assembly 部分已经不是剩余问题
- 现在真正剩下的是 active image stream 的 vision path

### Phase B: Single-Stream MLX Vision Path

目标：

- 只迁当前真正 active 的主视角图像流
  - `base_0_rgb`

原因：

- 当前真实 observation 下，主要成本集中在这一路
- 另外两路当前是 inactive
- 没必要一开始就把 3 路 vision path 一起搬过去

当前状态：

- 已完成 active image stream 的 full-vision-tower `MLX` 原型
- 结果见：
  - `openpi/scripts/benchmark_mlx_embed_image_active_stream.py`
  - `openpi/artifacts/quality/mlx_embed_image_active_stream.json`
  - `openpi/artifacts/quality/mlx_embed_image_active_stream.md`
- 当前对 `PyTorch embed_image(base_0_rgb)` 的对齐结果：
  - vision hidden `max_abs_diff = 3.4142e-04`
  - image features `max_abs_diff = 1.2589e-04`
- 当前结构规格也已钉死：
  - hidden size `1152`
  - layers `27`
  - heads `16`
  - patch size `14`
  - output `image_features [1, 256, 2048]`

这说明：

- active image stream 的整塔语义正确性已经不是剩余问题
- 当前剩余问题更像是：
  - 是否要继续追 `mlx.compile` 路径
  - 是否值得为这一路做性能优化
  - inactive 图像流应如何表示

关于 `mlx.compile` 的当前状态：

- 已尝试对 active vision path 做 full-function compile 和分段 compile probe
- 当前都没有形成稳定可复用的 compiled 路径
- 相关 blocker 记录见：
  - `openpi/artifacts/quality/mlx_embed_image_compile_blocker.md`

这说明：

- 当前 `MLX` 的 active vision path 已经是 `eager-correct`
- 但 `compiled-fast` 仍是单独 blocker

### Phase C: Multi-Stream Vision Policy

目标：

- 决定 inactive 图像流在 `MLX` 里如何表示

候选：

1. 继续完整生成 `[1, 256, 2048]`，但走 cheap zeroed / masked path
2. host-side 直接给固定占位 embedding
3. 仅在 active 时才跑真实 vision tower

这里真正要保持的是 contract 稳定：

- 输出结构仍然必须保持 `[1, 816, 2048]`

当前状态：

- 已完成 inactive image stream cheap-path 消融
- 结果见：
  - `openpi/scripts/benchmark_mlx_inactive_image_cheap_path.py`
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path.json`
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path.md`
- 已完成 batch4 复核
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.json`
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.md`
- 当前 observation 下：
  - `base_0_rgb` active
  - `left_wrist_0_rgb` inactive
  - `right_wrist_0_rgb` inactive
- 当两路 inactive stream 直接用 `zero [1, 256, 2048]` 占位时：
  - active prefix cache slice 完全不变
  - `rollout8` 输出完全不变
- batch4 聚合结果仍然保持：
  - `avg_key_cache_active_max_abs_diff = 0.0`
  - `avg_value_cache_active_max_abs_diff = 0.0`
  - `avg_rollout_max_abs_diff = 0.0`
  - `all_zero_rollout_diff = true`

这说明：

- 当前口径下，inactive image streams 可以安全走 cheap zero path
- 当前 batch4 口径下，inactive image streams 也仍然可以安全走 cheap zero path
- `MLX embed_prefix` 不需要默认迁移 inactive 两路 vision tower
- 当前剩余问题已经进一步收缩成：
  - active stream 是否继续追 `mlx.compile` / 性能优化
  - 是否需要在更大 observation 集上继续复核 inactive cheap path

## 5. 与当前主线的关系

当前主线已经是：

- `PyTorch embed_prefix -> MLX full prefix cache emitter -> Bridge V1 -> ANE rollout8`

对应结果：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_cpu_and_ne.json`

所以 `MLX embed_prefix` 现在不是独立探索。
它的意义是：

- 继续向前收缩 PyTorch 责任边界
- 让 `MLX` 从“只负责 prefix cache emitter”变成“负责更完整的 prefix path”

## 6. 当前建议

当前不建议直接做 full `MLX prepare_prefix()`。
更合理的顺序是：

1. 先做 `MLX prefix assembly`
2. 再做单路 active vision stream
3. 最后再决定 inactive 图像流策略和是否迁其余两路图像塔

原因很简单：

- 当前 host-bridge 已经跑通
- 剩余成本最大的不确定项集中在 vision tower
- 应先把结构拼装和 vision tower 迁移分开

## 7. 下一步最小交付物

下一步最小交付应是：

1. 一个关于 active image stream 是否继续追 `mlx.compile` / 性能优化的决策记录
2. 一个关于 inactive cheap path 是否需要在更多 observation 上复核的决策记录

## 8. 一句话

`MLX embed_prefix()` 的正确推进方式，不是立刻重写整个 vision tower，而是：

> 先把 prefix assembly 从 PyTorch 中拆出来，再把真正 active 的图像流逐步迁到 MLX；inactive 图像流当前可以先走 cheap zero path，剩余问题主要是 active stream 的性能优化。

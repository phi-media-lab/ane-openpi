# openpi 计划进度汇总

日期：2026-03-08

## 1. 当前总状态

当前项目已经从“验证这条路是否可能”推进到“决定还要不要继续做 active vision 的性能优化”。

更具体地说：

- `ANE/Core ML rollout8` 已经是当前本机可用基线
- `MLX prefix` 的语义正确性问题已经基本关闭
- 当前剩下的主问题，不再是功能可不可行
- 而是 active image stream 的 `MLX` 性能优化是否值得继续投入

## 2. 已完成

### 2.1 `ANE/Core ML` 基线已收敛

当前本机已验证可用上限：

- `rollout8 + aloha_obs + CPU_AND_NE warm compiled path`

对应文档：

- `CURRENT_ANE_LIMIT_SUMMARY.md`
- `STAGE_REPORT_REAL_CHECKPOINT.md`

### 2.2 Bridge V1 已定义并跑通

当前正式 bridge 接口：

- 动态输入：
  - `x_init`
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- 静态辅助量：
  - `prefix_pad_masks`
  - `prefix_offsets`

对应文档：

- `HYBRID_BRIDGE_INTERFACE_V1.md`
- `HYBRID_ARCHITECTURE_MLX_ANE.md`

### 2.3 `MLX prefix cache emitter` 已完成

已完成：

- full 18-layer prefix cache generation
- packed KV 发射
- `MLX -> Bridge V1 -> ANE rollout8` host-bridge 集成

对应文档：

- `MLX_PREFIX_CACHE_GENERATION_DESIGN.md`
- `MLX_PREFIX_EMITTER_V1.md`

### 2.4 `MLX embed_prefix` 语义问题已基本关闭

已完成：

- prefix assembly
- active image stream full vision path
- inactive image stream cheap path
- batch4 cheap-path 复核

对应文档：

- `MLX_EMBED_PREFIX_DESIGN.md`
- `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.md`

### 2.5 新阶段报告已落盘

- `STAGE_REPORT_HYBRID_PREFIX.md`

## 3. 已关闭的问题

### 3.1 `ANE` 是否只适合固定 rollout 内核

结论：

- 是

说明：

- 当前 `ANE` 的工程价值已经明确落在 `prepare_prefix()` 之后的固定 rollout 内核

### 3.2 `MLX` 是否能承接 prefix cache generation

结论：

- 能

说明：

- full 18-layer prefix cache generation 已完成并与参考实现对齐

### 3.3 active image stream 的 `MLX` vision path 是否语义可行

结论：

- 能

说明：

- `base_0_rgb` 的 full vision tower + projector 已在 `MLX` 中对齐 `PyTorch embed_image()`

### 3.4 inactive image streams 是否必须迁移完整 vision tower

结论：

- 当前不需要

说明：

- 当前 sample 与 batch4 真实 observation 上，inactive 两路用 cheap zero path 不改变 active prefix cache，也不改变 `rollout8` 输出

## 4. 未关闭的问题

### 4.1 active image stream 的 `MLX compile` / 性能优化

当前状态：

- 未关闭

说明：

- 当前 blocker 已经明确落在 `mlx.compile` runtime
- 这不是语义问题，而是性能优化/运行时稳定性问题

对应文档：

- `openpi/artifacts/quality/mlx_embed_image_compile_blocker.md`

### 4.2 是否值得继续为 active stream 追加性能优化投入

当前状态：

- 未关闭

说明：

- 当前需要做的是路线选择，而不是再继续扩大 correctness 验证面

## 5. 当前默认架构判断

当前最稳的工程判断是：

> `MLX eager prefix + inactive cheap path + ANE rollout8` 已经构成一条语义完整、职责边界清晰的混合架构。 

这条判断当前已经有：

- bridge 接口
- feed/build 产物
- runtime driver
- prefix 侧 correctness 支撑
- inactive cheap path 的 batch4 支撑

## 6. 下一步

### 6.1 保守路线

把当前混合架构视为阶段性可交付基线：

- `MLX eager prefix`
- inactive image streams 走 cheap zero path
- `ANE/Core ML rollout8` 负责固定 rollout 内核

### 6.2 继续深挖路线

如果继续投入，下一步只做一件事：

- 单独处理 active image stream 的 `MLX compile` runtime blocker

不建议继续做的事：

- 不继续默认扩 correctness 原型
- 不继续默认迁 inactive 两路 vision tower
- 不把当前问题重新拉回“这条架构能不能成立”

## 7. 一句话

当前计划进度已经进入收尾阶段：

- 架构本身已经成立
- 语义问题基本关闭
- 剩下的主要是 active image stream 的 `MLX` 性能优化是否值得继续投入

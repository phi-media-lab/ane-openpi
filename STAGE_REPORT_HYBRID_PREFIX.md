# openpi 混合前缀阶段性报告

日期：2026-03-08

## 1. 本阶段目标

本阶段不再讨论 `suffix_step` 是否可剥离，也不再讨论 `rollout8` 是否是当前本机可用 ANE 基线。
这些问题在前一阶段已经收敛。

本阶段只回答一个更具体的问题：

> 在当前应用里，`MLX/CPU prefix + ANE rollout8` 这条混合架构，是否已经从“可想象”推进到“有明确接口、有实际产物、且前缀侧语义问题基本关闭”。

对应要回答的子问题有四个：

1. `ANE rollout8` 能否承接动态前缀，而不是只承接 frozen prefix
2. prefix 到 rollout 的 bridge 接口应如何定义
3. `MLX` 是否能逐步接住 prefix 侧职责
4. `MLX` 当前剩下的是语义问题还是性能问题

## 2. 本阶段主结论

本阶段可以把结论收紧成一句话：

> `MLX/CPU prefix + ANE rollout8` 已经从概念验证推进到可执行的混合架构；当前剩余主问题已经不是语义正确性，而是 active image stream 的 `MLX` 性能优化，尤其是 `mlx.compile` 运行时 blocker。

更细一点说：

- `ANE/Core ML` 侧已经给出可运行的 `Bridge V1`
- `MLX` 侧已经先后关闭了：
  - prefix assembly
  - full 18-layer prefix cache emission
  - active image stream full vision path correctness
  - inactive image stream cheap path correctness
- 因此，prefix 侧的剩余问题已经从“能不能做”收缩成“要不要继续做性能优化”

## 3. ANE 侧推进

### 3.1 Dynamic bridge 已从想法变成产物

已导出的 dynamic `rollout8` 包：

- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.json`

最初的 flat dynamic 路径存在明显 backend 问题：

- `CPU_ONLY` 可跑
- `CPU_AND_NE` 会在 compiled load 阶段落到 `main/multiprocedure/...`
- 这条路径在 runtime 上不稳定，不能作为混合架构主线

### 3.2 Bridge V1 已固定

本阶段最终收敛出的正式 bridge 是：

- 动态输入：
  - `x_init`
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- 静态辅助量：
  - `prefix_pad_masks`
  - `prefix_offsets`

正式文档：

- `HYBRID_BRIDGE_INTERFACE_V1.md`

关键工程判断：

- 真正应该动态传递的是 `state + packed KV`
- `mask / position auxiliaries` 必须静态化或缓存化
- 只要把这两类 auxiliary 从 dynamic 输入里拿掉，路径就能从 `multiprocedure` 回到 `main_ane`

### 3.3 Bridge V1 runtime 已跑通

已跑通的 driver：

- `openpi/scripts/run_hybrid_bridge_v1.py`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_driver_runtime_cpu_and_ne.json`

关键结果：

- `load_sec = 179.003036`
- `prefix_sec = 52.871945`
- `runtime_load_sec = 80.497612`
- `first_predict_sec = 0.221671`
- `benchmark_ms_per_iter = 180.889139`

如果只看 packed const-aux actual-feed runtime：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_runtime_cpu_and_ne.json`
- `load_sec = 78.851434`
- `first_predict_sec = 0.201833`
- `benchmark_ms_per_iter = 169.200056`

这说明：

- `Bridge V1` 不只是“可导出”
- 它已经能在真实 feed 下稳定进入 `CPU_AND_NE` predict
- 其 steady-state 已经接近 frozen `rollout8` 基线

## 4. MLX Prefix 侧推进

### 4.1 Prefix assembly 已关闭

产物：

- `openpi/scripts/benchmark_mlx_embed_prefix_assembly.py`
- `openpi/artifacts/quality/mlx_embed_prefix_assembly.json`
- `openpi/artifacts/quality/mlx_embed_prefix_assembly.md`

结论：

- language token embedding
- image/lang concat
- `prefix_embs`
- `prefix_pad_masks`
- `prefix_att_masks`

都已经能在 `MLX` 中对齐 `PyTorch embed_prefix()`。

关键对齐结果：

- embeddings `max_abs_diff = 3.052e-05`
- `prefix_pad_masks` 完全一致
- `prefix_att_masks` 完全一致

### 4.2 Full 18-layer prefix cache emission 已关闭

产物：

- `openpi/scripts/benchmark_mlx_prefix_full_cache.py`
- `openpi/artifacts/quality/mlx_prefix_full_cache.json`
- `openpi/artifacts/quality/mlx_prefix_full_cache.md`

结论：

- `MLX` 已能在真实 prefix hidden-state 上完成完整 18 层 propagation
- 并直接输出 Bridge V1 所需的 packed KV cache

关键输出：

- `packed_key_shape = [18, 1, 1, 816, 256]`
- `packed_value_shape = [18, 1, 1, 816, 256]`

关键误差：

- key `worst_max_abs_diff = 9.155e-05`
- value `worst_max_abs_diff = 0.00023627`

这意味着 prefix cache generation 的语义正确性已经基本关闭。

### 4.3 Host-bridge 已闭环

产物：

- `openpi/scripts/run_hybrid_bridge_v1_mlx_prefix.py`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_cpu_and_ne.json`

这条路径已经跑通：

- `PyTorch embed_prefix`
- `MLX full 18-layer prefix cache emitter`
- `Bridge V1`
- `CompiledMLModel(..., CPU_AND_NE)` rollout8 predict

关键结果：

- `load_sec = 174.642685`
- `prefix_sec = 13.179002`
- `mlx_build_sec = 54.023071`
- `mlx_emitter_sec = 45.428379`
- `runtime_load_sec = 86.107140`
- `first_predict_sec = 0.268193`
- `benchmark_ms_per_iter = 201.051486`

这说明 `MLX -> Bridge V1 -> ANE` 这条 host-side 混合路径已经不是概念图，而是实际可执行路径。

## 5. MLX embed_prefix 的最新收敛

### 5.1 Active image stream full vision path 已关闭

产物：

- `openpi/scripts/benchmark_mlx_embed_image_active_stream.py`
- `openpi/artifacts/quality/mlx_embed_image_active_stream.json`
- `openpi/artifacts/quality/mlx_embed_image_active_stream.md`

当前只对真正 active 的 `base_0_rgb` 做完整 vision 路径迁移：

- patch embedding
- 27-layer SigLIP vision encoder
- post-layernorm
- multimodal projector

关键规格：

- `hidden_size = 1152`
- `num_hidden_layers = 27`
- `num_attention_heads = 16`
- `patch_size = 14`
- `image_features_shape = [1, 256, 2048]`

关键结果：

- `compile_mode = eager`
- `first_sec = 0.955769`
- `benchmark_ms_per_iter = 231.413667`

关键对齐：

- vision hidden `max_abs_diff = 3.4142e-04`
- image features `max_abs_diff = 1.2589e-04`

因此，active image stream 的完整 vision path 语义正确性已经关闭。

### 5.2 Inactive image streams cheap path 已关闭

单 sample 消融：

- `openpi/scripts/benchmark_mlx_inactive_image_cheap_path.py`
- `openpi/artifacts/quality/mlx_inactive_image_cheap_path.json`
- `openpi/artifacts/quality/mlx_inactive_image_cheap_path.md`

batch4 复核：

- `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.json`
- `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.md`

cheap path 口径：

- `base_0_rgb` 继续走真实 `embed_image()`
- `left_wrist_0_rgb` / `right_wrist_0_rgb` 用 `zero [1, 256, 2048]`
- `prefix_pad_masks` 保持不变

batch4 聚合结果：

- `avg_key_cache_active_max_abs_diff = 0.0`
- `avg_value_cache_active_max_abs_diff = 0.0`
- `avg_rollout_max_abs_diff = 0.0`
- `avg_rollout_mean_abs_diff = 0.0`
- `avg_rollout_rms_diff = 0.0`
- `all_zero_rollout_diff = true`

这说明：

- inactive image streams 现在可以默认走 cheap zero path
- `MLX embed_prefix` 当前不需要默认迁移 inactive 两路图像塔

## 6. 剩余 blocker

### 6.1 当前 blocker 不是语义，而是 `mlx.compile`

blocker 文档：

- `openpi/artifacts/quality/mlx_embed_image_compile_blocker.md`

已经确认：

- full-function `mx.compile(...)` 当前不稳定
- 进一步拆 probe 后，也出现了 runtime 级 `opcode` 异常

这说明当前问题不是：

- active image stream 的数学结构是否正确
- prefix assembly 是否正确
- inactive stream cheap path 是否正确

而是：

- `MLX` 在 active vision path 上的 compiled runtime 稳定性

因此，当前不应继续把时间主要投在“继续硬撞 full-tower compile”上。

## 7. 解释

这批结果的真正含义，不是“MLX 已经赢了 ANE”，也不是“现在可以把 openpi 全链路都搬到 MLX”。

更准确的解释是：

### 7.1 ANE 的角色已经稳定

`ANE` 现在扮演的是：

- `rollout8` 固定内核执行器

这一点已经被 `Bridge V1` 和实际 runtime driver 坐实。

### 7.2 MLX 的角色也开始稳定

`MLX` 当前最适合扮演的是：

- prefix-side 结构与缓存生成器
- 至少在语义层面，已经可以覆盖：
  - prefix assembly
  - full prefix cache emission
  - active image stream vision path
  - inactive image stream cheap path

因此，`MLX` 在当前架构里的问题，已经从“功能可不可行”变成“值不值得继续优化性能”。

### 7.3 当前最合理的系统判断

所以现在最稳妥的说法是：

> 当前应用里，`MLX eager prefix + inactive cheap path + ANE rollout8` 已经构成一条语义上完整、职责边界清晰的混合架构；剩余不确定性主要落在 active image stream 的 `MLX compile` 优化，而不再落在模型语义本身。

## 8. 下一步建议

当前不建议默认继续做三件事：

- 不继续默认深挖 `mlx.compile` full-tower compile
- 不继续默认迁 inactive 两路 vision tower
- 不继续把 `MLX` 和 `ANE` 当作“谁全局更快”的泛泛比较

当前更值钱的下一步只有两个：

1. 把当前 `MLX eager + inactive cheap path + ANE rollout8` 路线视为阶段性可交付架构，作为后续系统设计基线
2. 如果一定要继续做性能线，只把 active image stream 的 `MLX compile` runtime blocker 当成单独问题处理

## 9. 一句话

本阶段结束后，`MLX/CPU prefix + ANE rollout8` 已经不再只是工程设想；前缀侧的语义问题基本全部关闭，剩余问题主要是 `MLX` 对 active vision path 的性能优化，而不是架构是否成立。

# openpi 下一阶段计划：ANE 基线固化与 MLX/ANE 混合架构

日期：2026-03-07

## 1. 当前起点

当前阶段已经得到三个足够稳定的判断：

1. `ANE/Core ML` 路线已经给出本机可用基线
   - 当前机器上，已验证可用的上限是：
   - `rollout8 + aloha_obs + CPU_AND_NE warm compiled path`

2. `MLX` 路线已经证明技术上可做
   - 目前已经推进到 `prefixkvlite`
   - 已包含：
   - 真实 suffix embedding path
   - 一层真实 `Gemma` block
   - 真实第一层 prefix KV interaction

3. 当前最重要的问题已经不是“能不能做”
   - 而是：
   - 哪条路线更值得继续投工程时间
   - `MLX` 和 `ANE` 在当前应用里应如何分工

因此，下一阶段不再默认继续扩 `rollout10`、也不再默认继续把 `MLX` 堆到更多层。

## 2. 下一阶段主目标

主目标：

- 把当前结论从“局部技术可行”推进到“系统架构上如何落地”

对应要回答的核心问题：

1. `rollout8` 是否已经足够作为当前 production-like ANE 基线
2. `MLX/CPU prefix + ANE rollout8` 是否是当前最合理的混合架构
3. 是否还有必要继续为 `MLX` 追加第二层以上真实 block/cache
4. 是否还有必要继续为 `rollout10` 付出诊断成本

## 3. 下一阶段工作流

### Workstream A: 固化 `ANE rollout8` 基线

目标：

- 把 `rollout8 warm path` 从实验结论固化成统一基线口径

要做的事：

1. 统一 `rollout8` benchmark 口径
   - 明确区分：
   - cold load
   - first compiled load
   - warm reuse
   - steady-state `ms/iter`
2. 把当前关键数字集中到一页基线文档
3. 明确当前边界：
   - 只适用于当前机器
   - 只适用于 `rollout8 + aloha_obs`
   - 不外推到全链路 openpi

最小交付物：

- 一个 `ANE rollout8 baseline` 摘要文档

通过标准：

- 后续所有设计讨论都默认引用同一套 `rollout8` 基线数字

停止条件：

- 如果当前已有文档已足够清晰，则只做轻量整理，不再新开 benchmark

### Workstream B: 设计 `MLX/CPU prefix + ANE rollout8` 混合架构

目标：

- 把当前最合理的组合方式从“想法”变成明确架构

当前状态：

- 混合架构设计文档已落盘
- 正式 bridge 接口文档已落盘：
  - `HYBRID_BRIDGE_INTERFACE_V1.md`
- dynamic `rollout8` bridge 已成功导出
- dynamic bridge 已拿到第一组结果：
  - `cpu_only` 数值校验已完成
  - dynamic-vs-frozen 的零输入 warm runtime 对照已完成
- 真实 `FlatPrefixContext + x_init` feed artifact 已成功落盘
- 真实 feed 口径下的 dynamic `cpu_only` runtime 已完成
- 真实 feed 口径下的 dynamic `cpu_and_ne` 已做单独隔离重试，但仍停在 backend load
- `CompiledMLModel + precomputed feed + cpu_and_ne` 已继续验证，但结果没有改善：
  - `compile_sec = 1.098005`
  - 仍停在 `CompiledMLModel(..., CPU_AND_NE)` load
- `CompiledMLModel(..., CPU_AND_NE)` 的独立 trace 已完成：
  - dynamic `rollout8` 不走 frozen 的 `main_ane` 子树
  - 而是 `main/multiprocedure/ane_mil_model`
  - 尾段还会出现 `main_bnns`
  - `95s` 内仍停在 `stage = before_load`
- 对照 trace 也已补齐：
  - frozen `rollout8` 走 `main_ane`
  - 并在约 `69.09s` 后完成 load
- 结构层面的触发候选也已整理：
  - `1 -> 40` 的输入面膨胀
  - runtime mask / position-id 构造
  - live KV/state 的 runtime cast 壳层
- `fp16` 消融已完成并更新了判断：
  - dynamic `fp16` 仍走 `multiprocedure`
  - 但 `CPU_AND_NE` compiled load 可以完成，约 `92.74s`
- packed KV 消融已完成并更新了判断：
  - packed dynamic `fp16` 仍走 `multiprocedure`
  - 但 `CPU_AND_NE` compiled load 可以完成，约 `93.37s`
- packed + const auxiliaries 消融已完成并进一步收紧了判断：
  - 当 `prefix_pad_masks` / `prefix_offsets` 冻结到图内时
  - dynamic bridge 主路径回到 `main/main_ane/...`
  - `CPU_AND_NE` compiled load 约 `82.78s`
- packed const-aux actual-feed benchmark 已完成：
  - `first_predict_sec = 0.201833`
  - `benchmark_ms_per_iter = 169.200056`
- 当前缺的已经不是 bridge 可行性，而是：
  - 如何把 `packed_const_aux` 收敛成正式系统接口
  - 哪些 prefix auxiliaries 应缓存/静态化
  - 这条接口如何接入 sidecar / warm runtime 部署

要做的事：

1. 固化 Bridge Interface V1
   - prefix 侧由谁做：`CPU` 还是未来 `MLX`
   - rollout 侧由谁做：`ANE/Core ML`
2. 定义 handoff 张量
   - 动态：
   - `state`
   - `key_cache_packed`
   - `value_cache_packed`
   - `x_init`
   - 静态：
   - `prefix_pad_masks`
   - `prefix_offsets`
3. 明确 runtime handoff 的一次性成本和潜在风险
4. 给出两种部署形态：
   - sidecar / long-lived service
   - in-process warm runtime
5. 把 feed artifact / cache artifact 正式化成 Bridge V1 配套产物
6. 只在需要继续深挖 runtime 时，再追 `main_ane` 旁路里的 `main_bnns` 子树，而不是回到旧的 `multiprocedure` 主线

最小交付物：

- 一个混合架构设计文档
- 一个 bridge 接口文档

已产出：

- `HYBRID_ARCHITECTURE_MLX_ANE.md`
- `HYBRID_BRIDGE_INTERFACE_V1.md`
- `openpi/scripts/build_rollout_feed_artifact.py` 已支持 `--feed-binding packed_const_aux`
- `openpi/scripts/run_hybrid_bridge_v1.py`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_driver_runtime_cpu_and_ne.json`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.json`

通过标准：

- 能明确回答“当前应用里，`MLX` 和 `ANE` 应怎样粗粒度分工”
- 能明确回答 Bridge V1 是否已足够作为下一阶段默认 bridge 口径
- 能明确回答 dynamic bridge 的额外代价是否仍允许混合架构成立
- 能明确回答当前剩余 runtime 问题是否已经从 `multiprocedure` 主路径，收缩成 `main_ane` 旁路和部署成本问题

停止条件：

- 如果 handoff 代价理论上就明显过高，要明确写出，不进入实现阶段

### Workstream C: 决定 `MLX` 是否继续往第二层以上推进

目标：

- 判断 `prefixkvlite` 之后，继续堆第二层以上 block/cache 是否仍有新增决策价值

当前已知：

- `MLX` 已经跨过：
  - 真实 suffix 计算
  - 一层真实 block
  - 第一层真实 prefix KV interaction
- 新的 Bridge V1 探针也已完成：
  - `openpi/scripts/probe_mlx_bridge_v1.py`
  - `openpi/artifacts/quality/mlx_bridge_v1_probe.json`
  - 当前 Bridge V1 动态边界约 `15.04MB`
  - `MLX` 可稳定 materialize 并通过 compiled kernel 接住这组张量
- emitter skeleton 也已完成：
  - `MLX_PREFIX_EMITTER_V1.md`
  - `openpi/scripts/probe_mlx_prefix_emitter_v1.py`
  - `openpi/artifacts/quality/mlx_prefix_emitter_v1_probe.json`
  - 已确认 MLX 侧可稳定发出：
    - `state_workaround`
    - `key_cache_packed`
    - `value_cache_packed`
- emitter host-bridge 也已完成：
  - `openpi/scripts/benchmark_mlx_prefix_emitter_v1_hostbridge.py`
  - `openpi/artifacts/quality/mlx_prefix_emitter_v1_hostbridge.json`
  - 已在真实 observation + 完整 18 层 prefix cache 上验证 Bridge V1 emitter contract
- prefix cache generation 设计已落盘：
  - `MLX_PREFIX_CACHE_GENERATION_DESIGN.md`
- layer-wise contract inspection 脚本已落盘：
  - `openpi/scripts/inspect_prefix_cache_contract.py`
- single-layer prefix KV generation 已完成：
  - `openpi/scripts/benchmark_mlx_prefix_layer0_kv.py`
  - `openpi/artifacts/quality/mlx_prefix_layer0_kv.json`
  - `openpi/artifacts/quality/mlx_prefix_layer0_kv.md`
  - 当前 layer0 K/V 与 PyTorch 参考值已对齐到数值噪声级别
- two-layer prefix propagation 已完成：
  - `openpi/scripts/benchmark_mlx_prefix_two_layer_cache.py`
  - `openpi/artifacts/quality/mlx_prefix_two_layer_cache.json`
  - `openpi/artifacts/quality/mlx_prefix_two_layer_cache.md`
  - 当前 layer1 cache 也已对齐到数值噪声级别
- full 18-layer prefix cache propagation 已完成：
  - `openpi/scripts/benchmark_mlx_prefix_full_cache.py`
  - `openpi/artifacts/quality/mlx_prefix_full_cache.json`
  - `openpi/artifacts/quality/mlx_prefix_full_cache.md`
  - 当前完整 packed KV 已与 PyTorch 参考输出对齐，且最深层未出现失控误差放大
- `MLX prefix emitter -> Bridge V1 runtime driver` host-bridge 已完成：
  - `openpi/scripts/run_hybrid_bridge_v1_mlx_prefix.py`
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_cpu_and_ne.json`
  - 当前 `CPU_AND_NE` rollout8 predict 已跑通
- `embed_prefix()` contract 已单独落盘：
  - `openpi/scripts/inspect_embed_prefix_contract.py`
  - `openpi/artifacts/quality/embed_prefix_contract_pi0_base_aloha_obs.json`
  - `MLX_EMBED_PREFIX_DESIGN.md`
- `MLX prefix assembly` 已完成：
  - `openpi/scripts/benchmark_mlx_embed_prefix_assembly.py`
  - `openpi/artifacts/quality/mlx_embed_prefix_assembly.json`
  - `openpi/artifacts/quality/mlx_embed_prefix_assembly.md`
  - 当前 assembly 输出已与 PyTorch `embed_prefix()` 对齐
- active image stream 的 `MLX` vision path 原型已完成：
  - `openpi/scripts/benchmark_mlx_embed_image_active_stream.py`
  - `openpi/artifacts/quality/mlx_embed_image_active_stream.json`
  - `openpi/artifacts/quality/mlx_embed_image_active_stream.md`
  - 当前 `base_0_rgb` 的 full vision tower + projector 已与 PyTorch `embed_image()` 对齐
  - 当前对齐结果：
    - vision hidden `max_abs_diff = 3.4142e-04`
    - image features `max_abs_diff = 1.2589e-04`
  - 当前 active stream 语义正确性已经基本关闭
  - `mlx.compile` 优化尝试当前未形成稳定路径
  - blocker 已单独落盘：
    - `openpi/artifacts/quality/mlx_embed_image_compile_blocker.md`
- inactive image streams 的 cheap-path 消融已完成：
  - `openpi/scripts/benchmark_mlx_inactive_image_cheap_path.py`
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path.json`
  - `openpi/artifacts/quality/mlx_inactive_image_cheap_path.md`
  - 当前 sample 上：
    - active prefix cache slice 完全不变
    - `rollout8` 输出完全不变
  - batch4 复核也已完成：
    - `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.json`
    - `openpi/artifacts/quality/mlx_inactive_image_cheap_path_batch4.md`
    - `all_zero_rollout_diff = true`
  - 当前 inactive 两路已可默认走 cheap zero path

要做的事：

1. 明确继续推进的收益是什么
   - 现在更具体地说：
   - 是否要把 `MLX` 从 `prefixkvlite` / emitter host-bridge 推进成 “multi-layer prefix cache emitter”
2. 明确继续推进的成本是什么
   - 图像/语言 prefix embedding 到 prefix hidden-state 的职责边界确认
   - 是否值得继续做 active image stream 的 MLX compiled/full-kernel 性能优化
   - 如果继续，需先把当前 `mlx.compile` runtime blocker 当成单独问题处理
   - inactive cheap path 是否需要在更大 observation 集上复核
   - 不再优先继续扩 suffix-side surrogate
3. 做 go / no-go 判断

最小交付物：

- 一页决策记录：继续 or 停止

通过标准：

- 结束“默认继续堆层数”的不确定状态
- 如果继续，默认按 `MLX_PREFIX_CACHE_GENERATION_DESIGN.md` 的 Phase 0 -> Phase 4 顺序推进，而不是回到 suffix-side prototype
- 当前 host-bridge 集成已通过，active image stream 的 `MLX` vision path 也已通过，默认下一步转到：
  - active image stream 是否真的需要继续做 `MLX` 侧性能优化
  - inactive cheap path 是否需要跨更大 observation 集再确认

停止条件：

- 如果第二层以上不会显著改变当前架构判断，则停止扩展

### Workstream D: `rollout10` 是否还值得继续

目标：

- 把 `rollout10` 从“技术好奇”重新压回“是否值得投入”的问题

当前已知：

- `rollout10` 更像 `CPU_AND_NE` load/compile latency cliff
- 不是已证实 hard OOM
- 但也没有形成当前机器上的可用基线

要做的事：

1. 只在两种情况下才继续：
   - `rollout10` 在任务质量上被证明明显优于 `rollout8`
   - 或者混合架构设计明确需要更深 rollout
2. 否则暂停这条线

最小交付物：

- 一个明确的 go / no-go 结论

通过标准：

- `rollout10` 不再消耗默认优先级

停止条件：

- 如果没有新增收益信号，停止继续深挖

## 4. 优先级

按下面顺序执行：

1. `Workstream B`
2. `Workstream A`
3. `Workstream C`
4. `Workstream D`

理由：

- 当前最大的新信息缺口不是 benchmark，而是架构分工
- `ANE rollout8` 已经足够稳定，可以先作为默认基线引用
- `MLX` 是否继续深挖，要建立在混合架构是否真的需要它更完整之上
- `rollout10` 目前不应再占默认优先级

## 5. 当前明确不做的事

- 不默认继续扩 `rollout9/10+`
- 不继续把私有 ANE API 作为主线
- 不把当前 `MLX` 原型数字直接写成与 ANE 的同形态性能对比
- 不做单步内的 `MLX + ANE` 细粒度混跑
- 不做 openpi 全链路迁移到单一 ANE backend

## 6. 成功标准

如果下一阶段结束时能同时回答下面三件事，这条路线就算进入“可做系统级决策”的状态：

1. `rollout8` 是否已经足够作为当前默认 ANE 基线
2. `MLX/CPU prefix + ANE rollout8` 是否是当前最合理的混合架构
3. `MLX` 是否还需要继续补第二层以上真实 block/cache

## 7. 一句话版本

下一阶段不再继续默认证明“还能不能更深”或“还能不能更快”，而是先回答：

> 在当前机器和当前应用情境下，`ANE rollout8` 这个已验证基线，与 `MLX` 这条已证明可做的 GPU 路线，应该如何分工才最划算。

# openpi 混合架构设计：`MLX/CPU prefix + ANE rollout8`

日期：2026-03-07

## 1. 目标

定义当前应用情境下，`MLX` 与 `ANE/Core ML` 的最合理分工方式。

目标不是做细粒度混跑，而是回答：

- prefix 由谁做
- rollout 由谁做
- 两边在什么边界交接
- 当前哪种混合方式在工程上最现实

## 2. 先说结论

当前最合理的方向是：

- `CPU` 或未来的 `MLX` 负责 `prepare_prefix`
- `ANE/Core ML` 负责固定步数的 rollout 内核
- 两边只在 prefix/rollout 边界交接一次

但要明确：

**当前已经验证性能最强的 ANE 路径，是 `frozen_prefix + rollout8`。**
这意味着它把 prefix 信息直接 baked 进了 `.mlpackage`。

因此，混合架构现在已经不只是“纸面想法”。
但它也还不是“直接拿现有最强 ANE 包，加一个 MLX prefix 就结束”。
它仍然需要一个动态桥接层被验证。

## 3. 当前已知边界

### 3.1 当前最强 ANE 路径

当前已验证上限：

- `rollout8 + aloha_obs + CPU_AND_NE warm compiled path`

对应产物：

- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_frozen.json`

这个路径的特点是：

- 输入只有 `x_init`
- prefix 状态已经被冻结到模型内部
- warm 路径收益明确

这就是它快的原因，也是它当前不适合直接承接“动态 prefix handoff”的原因。

### 3.2 当前 `prepare_prefix()` 的真实输出边界

现有 PyTorch 代码里，prefix 边界已经被显式抽出来：

- `PrefixContext`
- `FlatPrefixContext`

当前可见字段：

- `state`
- `prefix_pad_masks`
- `prefix_offsets`
- `key_cache_*`
- `value_cache_*`

对应代码：

- [suffix_step_export.py](/Users/fbsh/ane-openpi/openpi/src/openpi/models_pytorch/suffix_step_export.py)

这意味着如果要做动态混合，理论上的 handoff 边界已经存在。

### 3.3 当前 `MLX` 已经做到什么程度

`MLX` 路线当前已经走到：

- `prefixkvlite`

它已经包含：

- 真实 suffix embedding
- 一层真实 `Gemma` block
- 真实第一层 prefix KV interaction

这说明：

- `MLX` 已经可以站在 prefix/rollout 边界附近工作
- 它不再只是一个与当前系统完全脱节的 GPU 原型

## 4. 为什么不做细粒度混跑

不建议把单个 `suffix_step` 内部拆成：

- 一部分在 `MLX`
- 一部分在 `ANE`

原因：

1. 每一步都要跨 runtime
2. 每一步都要重新做张量边界转换
3. rollout 有 8 步，这个成本会被重复 8 次
4. 当前 ANE 收益本来就建立在“固定深图 + warm reuse”上

因此，细粒度混跑大概率会直接吃掉收益。

## 5. 三种可能的混合方式

### 方案 A：`CPU prefix + frozen ANE rollout8`

流程：

1. `CPU` 生成 prefix
2. prefix 被离线固化进 ANE rollout 包
3. runtime 只给 `x_init`

优点：

- 这是当前性能上最强、实验上最稳的 ANE 路径

缺点：

- 只能处理“prefix 已冻结”的场景
- 不适合每次 observation 都动态变化的实时 prefix

结论：

- 适合静态或低频变化 prefix
- 不足以单独覆盖我们要的动态混合架构

### 方案 B：`CPU/MLX prefix + dynamic ANE rollout`

流程：

1. `CPU` 或未来 `MLX` 生成 `FlatPrefixContext`
2. runtime 把：
   - `state`
   - `prefix_pad_masks`
   - `prefix_offsets`
   - `key_cache_*`
   - `value_cache_*`
   - `x_init`
   交给 ANE rollout 内核
3. ANE 执行固定步数 rollout

优点：

- 这是当前真正符合“动态 prefix + ANE rollout”需求的结构
- 与现有 `FlatPrefixContext` 边界一致

缺点：

- 当前最强的 `rollout8` ANE 包不是这个接口
- dynamic bridge 虽然已经导出成功，但还没有完成数值校验和 handoff benchmark
- 因此这条线还不是“今天直接可用”的现成路径

结论：

- 这是当前最值得做的混合架构方向
- 但还不是“今天直接可用”的现成产物

### 方案 C：`MLX prefix + MLX rollout`

流程：

- 全部放在 `MLX`

优点：

- 单 runtime
- 理论上边界最干净

缺点：

- 当前只推进到 `prefixkvlite`
- 还没有完整多层 rollout8 同形态实现

结论：

- 是长期候选路线
- 不是当前阶段最现实的系统落地路径

## 6. 当前推荐架构

当前推荐采用两层判断：

### 6.1 近端基线

继续把下面这个当作默认性能基线：

- `ANE/Core ML frozen rollout8 warm path`

原因：

- 这是当前唯一被完整 benchmark 并证明有收益的 production-like 内核

### 6.2 下一步混合目标

把下面这个作为下一步真正要验证的架构：

- `CPU/MLX prepare_prefix -> dynamic FlatPrefixContext handoff -> ANE rollout8`

原因：

- 它保留了当前 ANE 路线的核心价值单位：固定 rollout 内核
- 它也允许 prefix 保持动态
- 它与现有 `PrefixContext/FlatPrefixContext` 代码边界一致

## 7. 当前缺的桥接层

这件事原本是当前最大的实现缺口。现在状态已经推进了一步：

- 已经成功导出一版 dynamic `rollout8` Core ML 包
- 它不再是 `frozen_prefix`
- 它已经能接收 `FlatPrefixContext` 风格的动态 prefix 输入

当前产物：

- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.json`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_validation_cpu_only.json`
- `openpi/artifacts/runtime_compiled/rollout8_dynamic_vs_frozen_zero_feed_runtime.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed.npz`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed_runtime.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16_compiled_cpu_and_ne_trace.json`

静态接口确认：

- `x_init`
- `prefix_pad_masks`
- `prefix_offsets`
- `state_workaround`
- `key_cache_0..17`
- `value_cache_0..17`

输出：

- `v_t [1, 50, 32]`

最新消融进一步说明：

- 仅仅把动态 KV 从 `40` 个输入打包到 `6` 个输入，并不能把动态图拉回 frozen 的 `main/main_ane/...` 路径
- packed `fp16` dynamic 图仍然走 `main/multiprocedure/...`
- 但它的 `CPU_AND_NE` compiled load 已能稳定完成：
  - `load_sec = 93.369508`

这意味着：

- `FlatPrefixContext -> ANE rollout8` 这条桥接路线没有被否掉
- 但其当前 runtime blocker 已进一步收缩成：
  - dynamic prefix-preparation shell 本身
  - 尤其是 runtime mask / position-id 构造

进一步的 `packed_inputs_const_aux` 消融已经把这个判断收紧了：

- 当 `prefix_pad_masks` 和 `prefix_offsets` 被冻结到图里，同时保留动态：
  - `state`
  - `key_cache_packed`
  - `value_cache_packed`
- `CPU_AND_NE` compiled load 仍能完成：
  - `load_sec = 82.776251`
- 而且主路径已经回到：
  - `main/main_ane/...`

这说明当前主线的结构结论已经很明确：

- 真正把 dynamic bridge 推向 `multiprocedure` 的主因，不是“有动态 KV”本身
- 而是 dynamic prefix-preparation auxiliaries，尤其是 runtime mask / position-id 构造

工程含义：

- `MLX/CPU prefix + ANE rollout8` 仍然是值得继续的混合方向
- 但桥接层应该优先追求：
  - 动态状态/KV 输入
  - 尽量静态化的 mask / position auxiliaries

这一点现在已经有实际 feed 结果支撑：

- 预计算 packed const-aux feed：
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed.npz`
- compiled actual-feed `CPU_AND_NE` runtime：
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_runtime_cpu_and_ne.json`
- 关键数字：
  - `load_sec = 78.851434`
  - `first_predict_sec = 0.201833`
  - `benchmark_ms_per_iter = 169.200056`

这组数字和当前 frozen `rollout8 + CPU_AND_NE` 的 warm steady-state 已经非常接近。

因此当前主线结论可以进一步收束成：

- 动态桥接并不是必须接受 `multiprocedure`
- 只要把 prefix-preparation auxiliaries 静态化，动态 `state + KV` handoff 仍可落在 `main_ane`
- 这已经足够支持下一阶段把混合架构从“概念验证”推进到“正式 bridge 设计”

因此，当前不再缺“能不能导出 dynamic rollout8 bridge”这件事。
而且已经拿到了 bridge 的第一组结果：

- `cpu_only` 数值校验：
  - `max_abs_diff = 1.5151`
  - `mean_abs_diff = 0.0823`
  - `rms_diff = 0.2353`
- 纯 Core ML warm runtime，零输入口径：
  - frozen `cpu_only = 367.17 ms/iter`
  - dynamic `cpu_only = 381.30 ms/iter`
  - frozen `cpu_and_ne = 193.84 ms/iter`
  - dynamic `cpu_and_ne = 172.30 ms/iter`

这组结果至少说明两件事：

1. dynamic bridge 不是一导出就完全不可用
2. 在当前口径下，dynamic 输入边界没有把 warm path 直接打垮

如果要真正把混合架构做成可运行系统，当前还缺的已经变成：

- `dynamic + actual feed + CPU_AND_NE` 是否能稳定通过 backend load
- 这一步如果不行，问题是在普通 `MLModel(...)` load，还是连 `CompiledMLModel(...)` 复用都无效

这件事现在也已经拿到最新结果：

- 已新增 `CompiledMLModel + precomputed feed` 诊断脚本支持：
  - [profile_compiled_coreml_runtime.py](/Users/fbsh/ane-openpi/openpi/scripts/profile_compiled_coreml_runtime.py)
- 已实际运行：
  - [rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_feed_cpu_and_ne.json](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_feed_cpu_and_ne.json)
- 已补独立 load trace：
  - [trace_compiled_coreml_load.py](/Users/fbsh/ane-openpi/openpi/scripts/trace_compiled_coreml_load.py)
  - [rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_cpu_and_ne_trace.json](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_cpu_and_ne_trace.json)
  - [rollout8_pi0_base_bf16_aloha_obs_frozen_compiled_cpu_and_ne_trace.json](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_frozen_compiled_cpu_and_ne_trace.json)
  - [rollout8_dynamic_vs_frozen_compiled_trace.md](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_dynamic_vs_frozen_compiled_trace.md)
  - [dynamic_multiprocedure_trigger_hypothesis.md](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/dynamic_multiprocedure_trigger_hypothesis.md)
  - [rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_compiled_cpu_and_ne_trace.json](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_compiled_cpu_and_ne_trace.json)
  - [rollout8_dynamic_fp16_compiled_trace.md](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout8_dynamic_fp16_compiled_trace.md)

当前结果：

- `compile_needed = true`
- `compile_sec = 1.098005`
- 之后仍停在 `CompiledMLModel(..., CPU_AND_NE)` load
- 没有进入 `first_predict`
- 独立 trace 下，`95s` 内仍停在 `stage = before_load`
- 但 dynamic 路径物化的不是旧的 `main_ane/...` 子树，而是：
  - `.../main/multiprocedure/ane_mil_model/model.mil`
  - `.../main/multiprocedure/ane_mil_model/weights1.bin`
  - 后段还出现：
  - `.../main/multiprocedure/model.anehash`
  - `.../main/main_bnns/bnns_program.bnnsir`

因此，当前主线已经可以进一步收缩成一句话：

- dynamic bridge 的 remaining blocker，不在 feed 构造，也不在 `.mlmodelc` 预编译，而是在 `CPU_AND_NE` 对动态实际 feed 的 backend load。

并且，这个 blocker 现在已经不是“泛泛的 ANE load 很慢”，而更像是：

- frozen `rollout8` 仍走 `main_ane` 并在约 `69.09s` 后完成 load
- dynamic `rollout8` 则走 `multiprocedure`，并在 trace 窗口内停滞
- 因此，当前最强的工作假设是：dynamic flat-input bridge 触发了不同的 compiled backend path，而这个 path 是当前 runtime blocker

当前最强的结构性触发因素也已经被收敛到三个候选：

1. `1 -> 40` 的输入面膨胀
2. runtime mask / position-id 构造
3. live KV/state 输入带来的 runtime `cast` 壳层

并且，`fp16` 消融已经补了一层因果信息：

- dynamic `fp16` 包仍然走 `multiprocedure`
- 但 `CompiledMLModel(..., CPU_AND_NE)` load 已能在约 `92.74s` 后完成

这意味着：

- runtime cast 壳层不是 `multiprocedure` 的唯一触发器
- 但它很可能是 dynamic `CPU_AND_NE` load 不稳定/过慢的重要放大项

- dynamic bridge 的数值校验
- dynamic bridge 的 runtime handoff 成本测量
- dynamic bridge 相对 frozen warm path 的性能损失评估

上面三项里，第一项已经拿到 `cpu_only` 的初步结果，后两项已经有第一版零输入 runtime 对照。
真正还没完成的是：

- dynamic bridge 在真实 prefix feed 下的 `cpu_and_ne` runtime 评测
- dynamic bridge 在 `cpu_and_ne` 下的真实数值校验
- dynamic handoff 本身的端到端成本拆解

目前已经进一步推进了一步：

- 真实 `FlatPrefixContext + x_init` 已被落成单独 feed artifact
- feed 产物大小约 `30.1MB`
- 一次性构造成本已被量化：
  - `load_sec = 167.15`
  - `prefix_sec = 65.55`

对应产物：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed.npz`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed.json`

这使得后续 dynamic benchmark 可以完全绕开 PyTorch 前半段，只测 Core ML runtime。

在这个 feed artifact 口径下，已经测出的 `cpu_only` 结果是：

- `runtime_load_sec = 36.91`
- `first_predict_sec = 0.732`
- `ms_per_iter = 346.45`

对应结果：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed_runtime.json`

而 `cpu_and_ne` 在同一口径下，即使单独隔离执行，仍停在长 backend load，未进入 `first_predict`。

对应状态文件：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed_runtime_cpu_and_ne.json`

这版 bridge 的静态接口已经满足：

- `x_init`
- `state`
- `prefix_pad_masks`
- `prefix_offsets`
- `key_cache_*`
- `value_cache_*`

历史代码现状：

- `suffix_step` 支持 `flat_inputs`
- `rollout` 目前只支持 `frozen_prefix`

新增代码后：

- `rollout` 已经支持 `flat_inputs` 导出

因此，当前混合架构真正的实现缺口已经更新为：

- dynamic rollout8 bridge 的验证与 benchmark

## 8. 运行形态建议

### 形态 1：sidecar / long-lived service

建议程度：高

流程：

1. 启动时预编译并 warm `ANE rollout8`
2. 服务常驻
3. prefix 由 `CPU` 或未来 `MLX` 生成
4. 通过一次 handoff 把 prefix context 和 `x_init` 发给常驻 rollout 内核

优点：

- 最符合当前 ANE warm-path 的收益模式
- 最容易摊平首轮 compiled load 成本

### 形态 2：in-process warm runtime

建议程度：中

流程：

- 所有组件放在一个进程内，但仍然保持 prefix/rollout 粗粒度边界

优点：

- 实现简单

缺点：

- runtime 生命周期和缓存控制能力较弱

## 9. 当前不建议的实现

- 不建议单步内 `MLX + ANE` 细粒度混跑
- 不建议继续把 `frozen_prefix rollout8` 误当成动态 prefix 方案
- 不建议在没有 dynamic bridge 数值/性能验证前，直接宣称混合架构已经 ready

## 10. 下一步最小执行项

为了把这份架构从设计推进到实现，下一步最小动作应该是：

1. 验证这版 `dynamic rollout8` Core ML 包的数值与接口
2. 测一次 dynamic handoff 的额外成本
3. 对比：
   - `frozen rollout8 warm path`
   - `dynamic rollout8 handoff path`

## 11. 一句话版本

当前应用里，`MLX` 和 `ANE` 最合理的结合方式不是细粒度混跑，而是：

> 用 `CPU/MLX` 负责动态 prefix，用 `ANE/Core ML` 负责固定 rollout8 内核；当前真正缺的已经不是 bridge 导出本身，而是这版 dynamic bridge 的数值和性能验证。

## 12. 最新主线状态

截至 2026-03-07，host-bridge 版本已经进一步推进到：

- `PyTorch embed_prefix -> MLX full 18-layer prefix cache emitter -> Bridge V1 CPU_AND_NE rollout8`

对应脚本：

- `openpi/scripts/run_hybrid_bridge_v1_mlx_prefix.py`

对应结果：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_cpu_and_ne.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_mlx_prefix_feed.npz`

关键数字：

- `load_sec = 174.642685`
- `prefix_sec = 13.179002`
- `mlx_build_sec = 54.023071`
- `mlx_emitter_sec = 45.428379`
- `runtime_load_sec = 86.107140`
- `first_predict_sec = 0.268193`
- `benchmark_ms_per_iter = 201.051486`

这说明：

- `MLX` 已经不只是“能生成完整 packed KV”
- 它已经能在 host-bridge 形态下直接驱动 Bridge V1 的 `CPU_AND_NE` rollout8 推理

当前剩余边界：

- 这条路径仍使用 `PyTorch embed_prefix()` 生成 prefix hidden-state
- 还没有把 image/language embedding generation 本身迁到 `MLX`
- 因此它是 `MLX prefix emitter` 成立的强证明，但还不是 full `MLX prepare_prefix()` 替代

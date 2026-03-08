# openpi ANE 私有 API Spike 计划

日期：2026-03-06

更新：2026-03-07

当前状态：

- `Phase 0` 已完成，已成功从 `rollout5` Core ML 包提取 `model.mil` 和 `weight.bin`
- `Phase 1` 已执行，但在当前 `M1 / macOS 26.3` 机器上应判定为停止
- 停止原因不是 `openpi` 接入逻辑，而是私有 ANE 编译路径本身在本机不可用

已落盘结果：

- `/Users/fbsh/ane-openpi/openpi/artifacts/private_api_spike/PRIVATE_ANE_SPIKE_FINDINGS.md`

关键发现：

- `openpi` 的 `rollout5` 提取图在 `_ANEInMemoryModelDescriptor` 路径下全部卡在 `compileWithQoS`
- `/Users/fbsh/ane-fm/ANE/training/test_qos_sweep.m` 作为控制实验，在本机上也全部 `COMPILE_FAIL`

这意味着：

- 当前不能把失败归因于 `openpi` 的 MIL 导出形态
- 更合理的归因是：这台 `M1` 机器上的私有 ANE 路径本身不具备继续 spike 的条件

## 1. 背景

当前 `openpi` 的真实 `rollout10` Core ML 路径已经定位出新的主要阻塞点：

- `cpu_only` 可以完成首次 `MLModel(...)` load，但成本很高
- `cpu_and_ne` 在真实 `rollout10` 上的首次 `MLModel(...)` load 仍无法在合理时间内完成
- 系统路径追踪已经确认：
  - `cpu_only` 命中 `main_bnns/bnns_program.bnnsir`
  - `cpu_and_ne` 命中 `main_ane/ane_mil_model/model.mil` 和 `weights1.bin`

相关结果：

- `openpi/artifacts/runtime_trace/rollout10_trace_findings.md`
- `openpi/artifacts/runtime_isolation/rollout10_load_isolation_summary.json`
- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_runtime_cpu_only.json`

这说明问题已经收缩到：

> 真实 `rollout10` 的 `cpu_and_ne` 首次成本，是否主要卡在 Core ML 高层 `MLModel(...)` 路径，以及是否能被更底层的 ANE 私有接口拆解。

## 2. 为什么看 `/Users/fbsh/ane-fm/ANE`

`/Users/fbsh/ane-fm/ANE` 是一套直接调用 Apple 私有 ANE API 的研究代码：

- `_ANEInMemoryModelDescriptor`
- `_ANEInMemoryModel`
- `_ANERequest`
- `_ANEIOSurfaceObject`

它能把一次 ANE 执行拆成三个独立阶段：

1. `compileWithQoS`
2. `loadWithQoS`
3. `evaluateWithQoS`

代表性入口：

- `/Users/fbsh/ane-fm/ANE/training/ane_runtime.h`
- `/Users/fbsh/ane-fm/ANE/inmem_basic.m`

这对我们当前问题的价值不是“直接替代 Core ML 主线”，而是：

- 让 `cpu_and_ne` 的首次成本从黑盒变成可分段测量的对象
- 验证高层 `MLModel(...)` 是否额外引入了不可忽略的负担
- 验证真实 `rollout` 包在更底层路径下是否仍然同样卡死

## 3. 目标

本 spike 只回答一个问题：

> 对我们当前的真实 `rollout5/10` 包，改走 `_ANEInMemoryModelDescriptor` 是否能把 ANE 的首次成本拆解清楚，或者显著改善首轮 load 行为。

不回答：

- 不把它当生产方案
- 不尝试把整套 `openpi` 迁移到私有 ANE API
- 不在没有对照的情况下宣称 ANE 私有 API 优于 Core ML

## 4. 假设

### H1

当前 `cpu_and_ne` 的主要问题位于 Core ML 高层 `MLModel(...)` 到 ANE runtime 的装载/编译链路。

### H2

如果直接走 `_ANEInMemoryModelDescriptor -> compile/load/evaluate`，我们至少能明确知道时间主要花在：

- compile
- load
- evaluate

### H3

即使这条私有路径不能加速，它仍可能提供足够的诊断价值，帮助决定是否继续押注 ANE。

## 5. 成功标准

该 spike 只有以下任一结果，才算“有价值”：

1. 能对同一个 `rollout` 包跑通私有 ANE 路径，并分别测出：
   - `compile_sec`
   - `load_sec`
   - `evaluate_sec`
2. 能确认私有路径明显优于 `MLModel(...)` 首次 load
3. 能确认私有路径同样卡在 ANE compile/load，从而把“高层 Core ML 是不是问题”排除掉

如果连这些都做不到，这条 spike 就没有继续价值。

## 6. 退出条件

满足任一条件就停止：

1. 需要重写过多 MIL 图生成逻辑，已经超出“诊断性 spike”
2. 私有路径只适用于仓库作者手写的小图，无法稳定承接我们的 `rollout` 包
3. 私有路径在真实 `rollout5` 上就已经不稳定或无可重复结果
4. 需要依赖大量不可控的系统行为，导致无法形成可靠实验结论

## 7. 最小执行方案

### Phase 0: 只读提取

目标：

- 从我们现有的真实 Core ML 产物里提取：
  - `model.mil`
  - `weight.bin`
  - 输入输出信息

对象优先级：

1. `openpi/artifacts/rollout5_pi0_base_bf16_frozen.mlpackage`
2. `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage`

交付物：

- 一个只读提取脚本
- 一份结构摘要 JSON

通过标准：

- 证明我们能稳定拿到可被私有 API 消费的 `MIL + weights`

### Phase 1: 最小 load/eval 验证

目标：

- 不碰 `openpi` 主线
- 单独写一个 Objective-C 小程序
- 用 `_ANEInMemoryModelDescriptor` 加载提取出的 `MIL + weights`
- 先不追求正确输入输出，只验证：
  - compile 是否成功
  - load 是否成功
  - evaluate 是否可进入

交付物：

- 一个最小 driver
- 首轮 `compile/load/eval` timing

通过标准：

- 在 `rollout5` 上拿到首组可重复 timing

### Phase 2: 与 `MLModel(...)` 对照

目标：

- 对同一份 `rollout5` 包，对比：
  - `MLModel(...)` 首次 load
  - 私有 API `compile + load`

交付物：

- 一份对照表

核心判断：

- 私有 API 是否只是重放相同成本
- 是否比 `MLModel(...)` 更可控

### Phase 3: 决策

如果 Phase 2 的结论是以下任一项，则继续：

1. 私有 API 更快
2. 私有 API 虽不更快，但能明确拆清 compile/load/eval
3. 私有 API 能稳定跑 `rollout5`，足够支持后续更细 profiling

否则停止，并把结论写回总报告。

## 8. 执行顺序

1. 先做 `rollout5`
2. 只有 `rollout5` 跑通后才碰 `rollout10`
3. 不在第一次 spike 里处理真实视觉 prefix 的动态输入
4. 不在第一次 spike 里追求数值对齐，只先追启动成本

原因：

- `rollout10` 已经证明会把首次成本推到很重
- 先用 `rollout5` 验证接口路径，能更快判断是否值得继续

## 9. 风险

### 私有 API 风险

- API 不稳定
- 不同 macOS 版本行为可能变化
- 可能触发与 Core ML 不同的隐藏限制

### 图兼容性风险

- 我们导出的 Core ML 图不一定能被原样转成私有 ANE in-memory 路径可接受的形式
- 即使存在 `model.mil` 和 `weight.bin`，也不保证 `_ANEInMemoryModelDescriptor` 能直接接受

### 工程风险

- 如果需要写大量桥接代码，这条线就会从“诊断性 spike”变成“新 runtime 项目”
- 这不是当前阶段允许的投入规模

## 10. 预期输出

本 spike 最终只需要三类产物：

1. 提取脚本
2. 最小私有 ANE driver
3. 一份结论文档

结论文档必须明确回答：

- 私有 API 是否能承接我们的 `rollout5`
- 首次成本究竟落在 compile、load、还是 evaluate
- 这条线是值得继续，还是应当终止

## 11. 当前建议

推荐执行：

1. 先从 `rollout5_pi0_base_bf16_frozen.mlpackage` 开始
2. 先做只读提取和最小 load/eval
3. 只有拿到可重复 timing 之后，再决定是否继续碰 `rollout10`

不推荐直接做：

- 直接把 `rollout10` 接上私有 API
- 直接把 `openpi` 主推理链迁到私有 ANE API
- 在没有对照数据时，把这条路线升级成主线方案

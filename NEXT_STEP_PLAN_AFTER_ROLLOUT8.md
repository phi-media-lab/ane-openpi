# openpi 下一步计划：`rollout8 warm path` 之后

日期：2026-03-07

## 1. 当前起点

当前机器上，已验证可用的 ANE 子图上限暂定为：

> `rollout8 + aloha_obs` 的 `CPU_AND_NE` warm compiled path

这意味着下一步不再默认继续把 rollout 往更深处推，而是先围绕这个已验证基线回答三个更值钱的问题：

1. `rollout8` 的任务质量是否已经足够
2. `CPU_AND_NE > CPU_ONLY` 是否只是 CPU 基线效应，还是对 Apple 侧同形态后端也有价值
3. `rollout10` 的失败到底更像内存压力、图规模极限，还是编译器/runtime 问题

## 2. 下一步主目标

主目标：

- 把 `rollout8 warm path` 从“性能上可用”推进到“工程上值得继续投”的状态

对应要回答的不是“还能不能更深”，而是：

- `rollout8` 是否已经够用
- 如果不够，`rollout10` 为什么失败
- 如果要继续投，ANE 相对 `MLX / Metal` 是否仍有意义

## 3. 三条工作流

### Workstream A: `rollout8` vs `rollout10` 任务质量

问题：

- `rollout8` 的任务表现是否已经接近 `rollout10`

当前状态：

- 最小闭环已完成
- 单 observation 和 batch4 真实 `aloha_obs` 离线对比都已跑通
- 当前结果支持把 `rollout8` 继续保留为默认 ANE 基线

已完成的事：

1. 固定同一批真实 observation / episode 样本
2. 分别跑 PyTorch 参考下的 `rollout8` 和 `rollout10`
3. 比较：
   - action 序列差异
   - rollout 误差随 step 的累积
   - 如果能接任务环境，再比较成功率或 reward

当前交付物：

- 一个 `rollout8_vs_rollout10_quality.md`
- 一个 `json/csv` 汇总，至少包含：
  - `mean_abs_diff`
  - `rms_diff`
  - 按 step 的误差曲线

已产出：

- `openpi/artifacts/quality/rollout8_vs_rollout10_quality.md`
- `openpi/artifacts/quality/rollout_depth_compare_pi0_base_aloha_obs.json`
- `openpi/artifacts/quality/rollout8_vs_rollout10_quality_batch4.md`
- `openpi/artifacts/quality/rollout_depth_compare_pi0_base_aloha_obs_batch4.json`

关键结果：

- batch4 相对 `rollout10`
  - `rollout5 avg_mean_abs_diff = 0.013056`
  - `rollout6 avg_mean_abs_diff = 0.008810`
  - `rollout8 avg_mean_abs_diff = 0.003241`

当前判断：

- `rollout8` 已明显比 `rollout5/6` 更接近 `rollout10`
- 在没有任务环境 reward/success rate 的前提下，当前离线证据已经足够支撑：
  - 继续把 `rollout8` 作为默认 ANE 基线

剩余工作：

- 只有在后续需要更强证据时，再扩到更多 observation 或多 seed
- 除非能接任务环境，否则不继续优先扩大离线质量对比规模

通过标准：

- 如果 `rollout8` 与 `rollout10` 的任务质量差距很小，`rollout8` 可直接升格为当前默认 ANE 子图基线

停止条件：

- 如果没有可用任务环境，就先退化为离线 action/rollout 误差比较，不阻塞其它工作流

### Workstream B: `MLX / Metal` 同形态基线

问题：

- 当前看到的收益，是 `ANE` 真有价值，还是只是优于 `CPU_ONLY`

当前状态：

- 最小 Apple GPU 基线已补齐
- `MLX` 运行时已接通，但仍没有原生 `openpi -> MLX` 实现
- 当前真正可运行的对照主要还是 `PyTorch/MPS`

已完成的事：

1. 定义与当前 `rollout8 + frozen_prefix + aloha_obs` 对齐的同形态基线
2. 优先比较：
   - warm load
   - first predict
   - steady-state `ms/iter`
3. 明确写出不能直接对齐的部分，避免伪对照

当前交付物：

- 一个 `mlx_metal_baseline.md`
- 一份对齐表，至少包含：
  - `CPU_ONLY`
  - `CPU_AND_NE`
  - `MLX/Metal` 或最接近的 Apple GPU baseline

已产出：

- `openpi/artifacts/quality/mlx_metal_baseline.md`
- `openpi/artifacts/quality/rollout8_kernel_cpu_to_mps.json`
- `openpi/artifacts/quality/rollout8_kernel_cpu_to_cpu.json`
- `openpi/artifacts/quality/mlx_env_probe.json`

关键结果：

- `PyTorch/MPS` 真实 `aloha_obs` prefix 直接路径会在 `prepare_prefix()` 阶段 OOM
- 退化成 split-device frozen rollout kernel 后：
  - `cpu -> mps benchmark_ms_per_iter = 1407.851`
  - `cpu -> cpu benchmark_ms_per_iter = 1902.282`
- 当前 Core ML warm path：
  - `CPU_ONLY = 457.132 ms/iter`
  - `CPU_AND_NE = 166.175 ms/iter`
- `MLX` 环境已可用，但当前还没有可直接与这些数字对齐的原生 rollout 实现

当前判断：

- 当前已接通的 Apple GPU 路径还没有给出能逼近 ANE warm path 的同形态结果
- 但这仍不能被写成“ANE 优于 MLX”，因为原生 `openpi -> MLX` 路线还没实现

剩余工作：

- 如果后续需要更强 Apple 侧对照，下一步应是最小原生 `MLX rollout8` 内核原型
- 在那之前，`PyTorch/MPS` 只适合作为“当前最弱可运行 GPU 基线”

通过标准：

- 能回答“ANE 是当前最优 Apple 侧已验证方案，还是只是优于 CPU”

停止条件：

- 如果短期内做不出同形态 `MLX / Metal`，要明确记录原因，不把缺失基线伪装成 ANE 优势

### Workstream C: `rollout10` compile/load cliff 诊断

问题：

- `rollout10 + aloha_obs` 的 `CPU_AND_NE` 首轮 compiled load 为什么过不去

当前状态：

- 第一轮 cliff 诊断已完成
- 当前问题已从“可能是 OOM”收敛到“更像 ANE-specific compiled load latency cliff”

已完成的事：

1. 在 `rollout10` compiled load 期间记录：
   - memory pressure
   - swap
   - 进程 RSS
   - cache / temp 目录增长
2. 保留更细的 compile/load 时间线
3. 明确区分三类可能性：
   - 统一内存不足
   - 图规模/权重规模触发 runtime cliff
   - Core ML compiler / runtime path 本身问题

当前交付物：

- 一个 `rollout10_cliff_diagnosis.md`
- 一份结构化日志目录

已产出：

- `openpi/artifacts/runtime_compiled/rollout10_cpu_only_pressure.json`
- `openpi/artifacts/runtime_compiled/rollout10_cpu_and_ne_pressure.json`
- `openpi/artifacts/runtime_compiled/rollout10_cliff_diagnosis.md`

关键结果：

- `cpu_only`
  - `load_sec = 48.456`
  - `peak_rss_kb = 5742480`
- `cpu_and_ne`
  - `load_sec = 96.383`
  - `peak_rss_kb = 1125712`
- 两边都把系统空闲页压到大约 `58MB`

当前判断：

- `rollout10 + CPU_AND_NE` 不是“已经证明会 hard OOM”
- 当前更像是：
  - `CompiledMLModel(..., CPU_AND_NE)` 的 backend-specific load latency cliff
- 这意味着：
  - `rollout10` 不是完全不可跑
  - 但继续为它付出首轮 load 成本，当前还缺足够理由

剩余工作：

- 除非后续证明 `rollout10` 在质量上明显优于 `rollout8`
- 否则不再优先继续深挖 `rollout10` load path

通过标准：

- 能把 `rollout10` 的失败归因收缩到 1 到 2 个高概率原因

停止条件：

- 如果证据已经足够表明当前机器物理上不适合 `rollout10 + CPU_AND_NE`，就停止继续盲跑

## 4. 优先级

现阶段三条工作流的状态是：

1. `Workstream A`
   - 最小目标已完成
2. `Workstream B`
   - 最小对照已完成，且已进入 `MLX rollout8 prefixkvlite` prototype 阶段
3. `Workstream C`
   - 第一轮归因已完成

因此，更新后的优先级按下面顺序执行：

1. 决定 `MLX rollout8 prefixkvlite` 之后的下一步是“多加一层真实 block + cache”还是“到此为止，认为可行性问题已基本回答”
2. 只在需要时扩 `Workstream A` 到更多 observation / seed / 任务环境
3. 只在 `rollout10` 被重新证明值得时再回到 `Workstream C`

理由：

- `rollout8` 的离线质量证据已经足够支撑当前基线结论
- 当前最大的知识缺口已经不是 `rollout8` 本身，而是 `MLX` 是否还需要继续补第二层以上的真实 block/cache，才能提供额外决策价值
- `rollout10` 的归因已经够用，不值得在没有新收益信号前继续盲挖

## 5. 当前不做的事

- 不继续默认扩到 `rollout9/10+`
- 不做 openpi 全链路迁移到 ANE
- 不把 `CPU_AND_NE > CPU_ONLY` 直接写成“ANE 全局最优”
- 不再做私有 ANE API 深挖
- 不再优先追加 `rollout10` 首轮 load 调试

## 6. 成功标准

如果下一阶段结束时能同时回答下面三件事，这条路线就算进入“值得继续投工程时间”的状态：

1. `rollout8` 是否已经足够接近 `rollout10`
2. `ANE` 相对 `MLX / Metal` 是否仍有独立价值
3. `rollout10` 的失败究竟是机器上限还是实现问题

当前完成度：

- 第 1 点：已有初步肯定答案
- 第 3 点：已有初步归因答案
- 当前真正缺的是第 2 点

## 7. 一句话版本

下一步不是再去抬高天花板，而是补上当前最缺的对照：

> `rollout8 warm path` 这个已经验证的 ANE 基线，在当前机器上已经足够成立；下一步最该补的是原生 `MLX / Metal` 同形态对照，而不是继续默认追更深 rollout。

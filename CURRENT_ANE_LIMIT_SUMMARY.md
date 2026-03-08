# openpi Core ML / ANE 当前上限摘要

日期：2026-03-07

## 结论

当前这台机器上，已验证可用的 ANE 子图上限，暂定为：

> `rollout8 + aloha_obs` 的 `CPU_AND_NE` warm compiled path

这里的“已验证可用”指：

- 首轮 `CompiledMLModel(..., CPU_AND_NE)` load 能完成
- warm reuse 后，`CPU_AND_NE` 能稳定加载
- warm reuse 后，`CPU_AND_NE` 推理稳定快于 `CPU_ONLY`

## 已验证范围

- `rollout5 + aloha_obs`
- `rollout6 + aloha_obs`
- `rollout8 + aloha_obs`

三者都满足：

- 首轮 compiled load 可完成
- warm compiled path 可用
- warm 推理下 `CPU_AND_NE > CPU_ONLY`

## 当前边界

- `rollout10 + aloha_obs`
  - `CPU_ONLY` 路径已评估
  - `CPU_AND_NE` 首轮 compiled load 之前未在合理时间内完成

因此，当前不能把 `rollout10` 计入“本机已验证可用上限”。

## 关键数据

### rollout5 + aloha_obs

- 首轮 compiled load
  - `cpu_only = 21.946s`
  - `cpu_and_ne = 63.566s`
- warm reuse
  - `cpu_only benchmark_ms_per_iter = 263.537`
  - `cpu_and_ne benchmark_ms_per_iter = 119.959`

### rollout6 + aloha_obs

- 首轮 compiled load
  - `cpu_only = 30.386s`
  - `cpu_and_ne = 79.526s`
- warm reuse
  - `cpu_only benchmark_ms_per_iter = 281.742`
  - `cpu_and_ne benchmark_ms_per_iter = 126.615`

### rollout8 + aloha_obs

- 首轮 compiled load
  - `cpu_only = 35.304s`
  - `cpu_and_ne = 101.889s`
- warm reuse
  - `cpu_only benchmark_ms_per_iter = 457.132`
  - `cpu_and_ne benchmark_ms_per_iter = 166.175`

## 当前判断

- `CPU_AND_NE` 的问题不是“完全不可用”
- 当前问题更准确地说是：
  - 首轮 compiled load 成本会随 rollout 深度上升
  - 但在 `rollout8` 以内，warm path 仍然成立且有明确收益
  - `rollout10` 的 `CPU_AND_NE` compiled load 明显更重，当前更像 load latency cliff，而不是已证实的 hard OOM cliff

## 新增支撑结果

### A. `rollout8` 与 `rollout10` 的离线质量差异已补充

单 observation 与 batch4 结果都表明：

- `rollout8` 明显比 `rollout5/6` 更接近 `rollout10`
- 在 batch4 聚合下，相对 `rollout10`：
  - `rollout5 avg_mean_abs_diff = 0.013056`
  - `rollout6 avg_mean_abs_diff = 0.008810`
  - `rollout8 avg_mean_abs_diff = 0.003241`

这说明当前把 `rollout8` 作为默认 ANE 基线，不只是性能折中，也是当前离线质量上更合理的折中。

### B. Apple GPU / `MLX` 补充结论已更新

- `MLX` 运行时已接通
- `MLX` 路线已经不再停留在“空运行时”阶段
- 当前已经推进到 `prefixkvlite` 原型：
  - 真实 suffix embedding path
  - 一层真实 `Gemma` block
  - 真实第一层 prefix KV interaction
- `PyTorch/MPS` 真实 prefix 直接路径会在 `prepare_prefix()` 阶段 OOM
- 即使退化成“CPU 准备 prefix，只比较 frozen rollout kernel”：
  - `PyTorch/MPS` warm kernel：`1407.851 ms/iter`
  - `CPU_ONLY` Core ML warm path：`457.132 ms/iter`
  - `CPU_AND_NE` Core ML warm path：`166.175 ms/iter`

最新 `MLX prefixkvlite` 结果：

- `load_sec = 292.709`
- `prefix_sec = 66.852`
- `first_sec = 0.589`
- `benchmark_ms_per_iter = 2.957`
- `prefix_len = 816`
- `total_kv_len = 867`

这意味着：

- 当前已接通、可直接对齐的 Apple GPU 路线仍没有给出比 ANE warm path 更强的同形态对照
- 但 `MLX` 这条线已经证明“技术上可做”，不能再被简单归类为未验证方向

### C. `rollout10` cliff 诊断已补充

`rollout10 + aloha_obs` compiled load 压力采样结果：

- `cpu_only load_sec = 48.456`
- `cpu_and_ne load_sec = 96.383`

同时：

- `cpu_only peak_rss_kb = 5742480`
- `cpu_and_ne peak_rss_kb = 1125712`

这说明 `cpu_and_ne` 的问题更像 backend-specific load latency，而不是简单的“比 cpu_only 吃了更多 RSS 所以失败”。

因此，现阶段最稳妥的工程表述是：

- 本机可用基线：`rollout8 warm path`
- 更深 rollout：暂不作为已验证能力写入结论

## 补充工程含义

这些新增结果把当前工程判断进一步收紧成：

- `ANE/Core ML`
  - 已经给出一个本机可用、可复用、性能有收益的基线
- `MLX`
  - 已经证明不是死路
  - 但还没形成可直接对标当前 ANE 的完整实现

因此，当前真正的问题已经不是“能不能做”，而是：

- 哪条路线更值得继续投工程时间
- 是否值得设计 `MLX/CPU prefix + ANE rollout8` 的粗粒度混合架构

## 不应过度解读的点

- 这不是“ANE 已经解决 openpi 全链路”
- 这不是“ANE 已经优于所有 Apple GPU / MLX 路径”
- 这不是“rollout 越深越好”
- 这也不是“MLX 已经形成完整替代路线”

它只说明：

> 在当前机器、当前真实 observation prefix、当前公开 Core ML 路径下，`rollout8` 已经是一个可运行、可复用、且相对 `CPU_ONLY` 有明确推理收益的 ANE 子图基线。

## 对应详细文档

- [STAGE_REPORT_REAL_CHECKPOINT.md](/Users/fbsh/ane-openpi/STAGE_REPORT_REAL_CHECKPOINT.md)
- [NEXT_STAGE_PLAN_REAL_CHECKPOINT.md](/Users/fbsh/ane-openpi/NEXT_STAGE_PLAN_REAL_CHECKPOINT.md)
- [COMPILED_MODEL_FINDINGS.md](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/COMPILED_MODEL_FINDINGS.md)
- [rollout8_vs_rollout10_quality_batch4.md](/Users/fbsh/ane-openpi/openpi/artifacts/quality/rollout8_vs_rollout10_quality_batch4.md)
- [mlx_metal_baseline.md](/Users/fbsh/ane-openpi/openpi/artifacts/quality/mlx_metal_baseline.md)
- [mlx_rollout8_prefixkvlite.md](/Users/fbsh/ane-openpi/openpi/artifacts/quality/mlx_rollout8_prefixkvlite.md)
- [rollout10_cliff_diagnosis.md](/Users/fbsh/ane-openpi/openpi/artifacts/runtime_compiled/rollout10_cliff_diagnosis.md)

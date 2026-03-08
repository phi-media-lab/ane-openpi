# rollout10 compile/load cliff 诊断

日期：2026-03-07

输入：

- model:
  - `rollout10_pi0_base_bf16_aloha_obs_frozen_cpu_only.mlmodelc`
  - `rollout10_pi0_base_bf16_aloha_obs_frozen_cpu_and_ne.mlmodelc`
- 脚本：
  - `diagnose_compiled_load_pressure.py`

产物：

- `rollout10_cpu_only_pressure.json`
- `rollout10_cpu_and_ne_pressure.json`

## 结论

当前 `rollout10` 的问题，更像：

> `CPU_AND_NE` 的 backend-specific compiled load 延迟明显更重

而不是：

> 一个简单的“统一内存不够，所以 ANE 根本跑不起来”的问题

## 关键结果

### cpu_only

- `load_sec = 48.456`
- `elapsed_sec = 55.346`
- `peak_rss_kb = 5742480`
- `min_free_pages = 3697`
  - 约 `57.77 MB`
- `min_system_free_pct = 60`

### cpu_and_ne

- `load_sec = 96.383`
- `elapsed_sec = 100.438`
- `peak_rss_kb = 1125712`
- `min_free_pages = 3686`
  - 约 `57.59 MB`
- `min_system_free_pct = 71`

## 解读

1. `cpu_and_ne` 现在不是“完全跑不通”。
   - 这次在 `~96.4s` 内完成了 compiled load。

2. `cpu_and_ne` 的 compiled load 明显慢于 `cpu_only`。
   - `96.4s` vs `48.5s`

3. 但从本次采样看，它不像是更激进的内存占用导致的失败。
   - `cpu_only` 的峰值 RSS 反而更高
   - 两边都把系统空闲页压到大约 `58MB`
   - `cpu_and_ne` 的系统 free percentage 也没有比 `cpu_only` 更差

4. 这更像：
   - `cpu_and_ne` 在 compiled load 阶段有更重的 backend-specific materialization / initialization
   - 而不是简单的“内存越过阈值就直接失败”

## 当前最稳的判断

对这台机器上的 `rollout10 + aloha_obs` 来说：

- `CPU_AND_NE` 的问题主要是 load latency cliff
- 不是一个已经被证明的 hard OOM cliff

这会直接影响下一步策略：

- 没必要再把问题只描述成“内存不够”
- 更应该继续围绕 `CPU_AND_NE` 的 compiled load 路径本身做诊断

## 仍然未知的点

- 为什么同样是 compiled load，`CPU_AND_NE` 会比 `CPU_ONLY` 慢接近 2 倍
- 这种差距是否主要来自：
  - ANE materialization
  - e5rt backend 初始化
  - 某些 rollout10 图规模触发的特定编译/反序列化路径

## 当前结论一句话

`rollout10` 在这台机器上的 cliff，目前更像 ANE-specific load latency cliff，而不是已经被证明的统一内存 hard limit。

# rollout8 vs rollout10 质量对比（4 observations）

日期：2026-03-07

输入条件：

- checkpoint: `pi0_base_pytorch_bf16`
- config: `pi0_aloha_sim`
- observation paths:
  - `aloha_sim_row000000.npz`
  - `aloha_sim_row001024.npz`
  - `aloha_sim_row002048.npz`
  - `aloha_sim_row004096.npz`
- prefix: `observation`
- reference: `rollout10`
- noise seed: `0`

原始结果：

- `rollout_depth_compare_pi0_base_aloha_obs_batch4.json`

## 结论

在这组 4 条真实 `aloha_obs` 离线对比里，`rollout8` 依然明显接近 `rollout10`，并且稳定优于 `rollout5/6`。

这说明上一轮单 observation 结果不是偶然样本。

如果只看当前离线 action / rollout 输出差异，`rollout8` 继续成立为当前默认 ANE 基线是合理的。

## 聚合结果

相对 `rollout10`：

- `rollout5`
  - `avg_max_abs_diff = 0.210243`
  - `avg_mean_abs_diff = 0.013056`
  - `avg_rms_diff = 0.033279`
- `rollout6`
  - `avg_max_abs_diff = 0.147721`
  - `avg_mean_abs_diff = 0.008810`
  - `avg_rms_diff = 0.022503`
- `rollout8`
  - `avg_max_abs_diff = 0.050219`
  - `avg_mean_abs_diff = 0.003241`
  - `avg_rms_diff = 0.008206`

## 解释

1. `rollout8` 相对 `rollout10` 的平均误差，大约只有 `rollout6` 的三分之一量级。
2. `rollout6` 相对 `rollout10` 的平均误差，又明显小于 `rollout5`。
3. 这说明 rollout 深度在 `5 -> 6 -> 8 -> 10` 的方向上，离线输出确实在持续收敛，而 `8 -> 10` 的剩余差距已经比较小。

## 当前工程判断

基于现有证据：

- `rollout8` 已经足够接近 `rollout10`
- 当前不需要优先为了 `rollout10` 的 compile/load cliff 继续付出额外成本
- 更合理的默认选择是：
  - 先把 `rollout8 warm path` 当作当前机器上的 ANE 基线
  - 后续只在任务质量或系统需求明确要求时，再考虑是否值得追 `rollout10`

## 边界

这份结果仍然只是：

- 4 条 observation
- 固定噪声
- 离线 PyTorch rollout 输出差异

它还不是：

- 任务成功率比较
- reward / return 比较
- 更大规模样本统计

## 下一步

如果继续深化 `Workstream A`，最自然的是：

1. 扩到更多 observation
2. 加入多 seed 统计
3. 如果条件允许，再接任务环境做成功率或 reward 对比

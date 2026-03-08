# rollout8 vs rollout10 质量对比

日期：2026-03-07

输入条件：

- checkpoint: `pi0_base_pytorch_bf16`
- config: `pi0_aloha_sim`
- observation: `aloha_sim_row000000.npz`
- prefix: `observation`
- reference: `rollout10`
- noise seed: `0`

原始结果：

- `rollout_depth_compare_pi0_base_aloha_obs.json`

## 结论

在这次真实 `aloha_obs` 离线对比里，`rollout8` 已经明显接近 `rollout10`，而 `rollout5/6` 与 `rollout10` 的差距更大。

如果只看当前这份离线 action / rollout 输出差异，`rollout8` 已经具备升格为默认 ANE 基线的理由。

## 关键数据

相对 `rollout10`：

- `rollout5`
  - `max_abs_diff = 0.131566`
  - `mean_abs_diff = 0.010989`
  - `rms_diff = 0.027365`
- `rollout6`
  - `max_abs_diff = 0.087170`
  - `mean_abs_diff = 0.007315`
  - `rms_diff = 0.018081`
- `rollout8`
  - `max_abs_diff = 0.032311`
  - `mean_abs_diff = 0.002678`
  - `rms_diff = 0.006621`

## 解读

1. `rollout8 -> rollout10` 的误差已经比 `rollout6 -> rollout10` 明显小一截。
2. `per_horizon_mean_abs_diff` 在 50 个 action horizon 位置上基本平坦，没有看到后段快速发散。
3. 这说明当前 `rollout8` 不是“前面像、后面坏掉”的情形，而是整体上都在接近 `rollout10`。

## 当前边界

这份结果仍然只是：

- 同一份 observation
- 同一份固定噪声
- 离线 PyTorch rollout 输出差异

它还不能替代：

- 真实任务成功率
- reward / return
- 多样本 episode 统计

## 当前判断

基于现有证据，下一步不需要优先继续追更深 rollout。

更值得做的是：

1. 把 `rollout8` 当作当前默认 ANE 基线
2. 补多样本版本的离线质量统计
3. 再决定是否还值得为 `rollout10` 的 compile/load cliff 继续投入

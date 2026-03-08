# openpi suffix_step / Core ML / ANE 下一阶段计划

日期：2026-03-06

## 1. 背景

当前阶段已经完成三件关键事情：

- 将 `openpi` 推理链拆成 `prepare_prefix()` 和 `suffix_step()`
- 将 `frozen_prefix + suffix_step` 与 `frozen_prefix + rollout5/10` 导出到 Core ML
- 在本机 `M1 / 16GB / macOS 26.3` 上观察到：
  - 单步 `suffix_step` 下，`CPU_AND_NE` 相比 `CPU_ONLY` 没有明显收益
  - `rollout5/10` 下，`CPU_AND_NE` 相比 `CPU_ONLY` 开始出现稳定优势

因此，下一阶段不再把“单步 suffix_step 是否够快”作为主目标，而是把“真实模型下，`frozen_prefix + rollout5/10` 是否仍然成立”作为主目标。

## 2. 下一阶段目标

主目标：

- 在真实 checkpoint 和真实 observation prefix 下，验证 `frozen_prefix + rollout5/10` 是否仍然是最值得推进的 Core ML / ANE 子图形态。

次目标：

- 验证 rollout 导出的数值保真是否可接受
- 建立 `Core ML` 对 `PyTorch` 的同形态基线比较
- 补一条 `MLX / Metal` 对照路径，避免把 `PyTorch MPS` 误当成 Apple GPU 上限

非目标：

- 不做端到端 `openpi -> ANE` 全栈迁移
- 不在本阶段追求生产级导出稳定性
- 不从当前机器的 debug 结果直接推广到所有 Apple Silicon 设备

## 3. 阶段门

### Gate 1: 真实模型接入

必须完成：

- 能加载真实 PyTorch checkpoint
- 能构造真实 observation prefix
- 能跑通 PyTorch 版 `prepare_prefix + rollout`

通过标准：

- 真实模型可在本机完成一次 prefix 预处理和一次 rollout 推理
- 不依赖 `debug` 配置
- 不依赖 `random-init`

失败即停止：

- 如果真实 checkpoint 无法在本机稳定加载，先降级到更小模型或先转离线权重切片，不继续导出优化

### Gate 2: 数值保真

必须完成：

- 对 `rollout5`
- 对 `rollout10`
- 分别做 `PyTorch vs Core ML` 的最终 `x_out` 对比

核心指标：

- `max_abs_diff`
- `mean_abs_diff`
- `rms_diff`
- rollout 末端 action 或 `x_out` 的相对误差

通过标准：

- rollout 误差不出现明显爆炸
- `rollout10` 误差量级不能相对单步校验失控

失败即停止：

- 如果 `rollout10` 数值明显发散，本阶段先回到导出路径排查，不进入性能深化

### Gate 3: 性能有效性

必须完成：

- 用真实模型对 `CPU_ONLY`
- `CPU_AND_NE`
- `ALL`
- `MLX / Metal` 基线
- 进行同形态 benchmark

通过标准：

- `frozen_prefix + rollout5/10` 在真实模型上仍保持对 `CPU_ONLY` 的明显优势
- 该优势不是一次性噪声，而是多次运行可复现

失败即停止：

- 如果真实模型上 `CPU_AND_NE` 不再优于 `CPU_ONLY`，则暂停 ANE 深化
- 如果 `MLX / Metal` 同形态结果明显更优，则将方向切回 Apple GPU 路线

## 4. 工作流拆分

### Workstream A: 真实 checkpoint 接入

任务：

1. 确认可用的 PyTorch checkpoint 来源和格式
2. 接通真实 `policy_config`
3. 构造真实 observation 样本
4. 在 PyTorch 下跑通 `prepare_prefix()` 和 `rollout5/10`

交付物：

- 可复现的 checkpoint 加载命令
- 一个固定 observation 样本
- 一个真实模型下的 rollout smoke test 脚本

退出条件：

- 能稳定得到真实模型的 `x_out` 或 action 输出

### Workstream B: rollout 数值校验

任务：

1. 扩展现有校验脚本，支持 `rollout5/10`
2. 固定同一组：
   - checkpoint
   - observation
   - `x_init`
   - schedule
3. 输出 `PyTorch vs Core ML` 差异报告

交付物：

- `validate_rollout_coreml.py`
- 每个 rollout 长度一份结果 JSON
- 一份误差汇总表

退出条件：

- 能回答“误差是否随步数失控”这个问题

### Workstream C: MLX / Metal 对照

任务：

1. 明确最小可比子图形态
2. 建立与 `frozen_prefix + rollout5/10` 对齐的 MLX 或 Metal baseline
3. 避免使用不对齐的 PyTorch MPS 结果替代 Apple GPU 上限

交付物：

- 一份同形态 benchmark 结果
- 明确说明该基线与 Core ML rollout 包的输入输出是否完全一致

退出条件：

- 能回答“ANE 路线相比 Apple GPU 路线是否仍值得继续”

### Workstream D: 输入面收缩

任务：

1. 继续冻结与 episode 固定相关的 prefix 信息
2. 把 rollout 包尽可能收敛到：

```text
x_init -> x_out
```

3. 记录哪些输入仍无法冻结，以及原因

交付物：

- 更小的 rollout 导出包
- 一份输入面说明表

退出条件：

- 明确知道当前 ANE 子图还剩哪些外部依赖

## 5. 实验矩阵

优先级 P0：

- 真实 checkpoint + 真实 observation + `rollout5`
- 真实 checkpoint + 真实 observation + `rollout10`
- `PyTorch / Core ML` 数值对比
- `CPU_ONLY / CPU_AND_NE / ALL` benchmark

优先级 P1：

- `MLX / Metal` 同形态 baseline
- 多个 observation 样本复测
- 不同 prefix 长度下的敏感性分析

优先级 P2：

- 多相机 prefix
- 多候选并发
- 更大 batch 或更长 cache

明确不做：

- 单独继续优化 `suffix_step` 单步延迟
- 把 `PyTorch MPS` 结果当作最终 GPU 结论
- 在没有真实 checkpoint 的前提下继续放大 ANE 结论

## 6. 建议执行顺序

1. 接入真实 checkpoint 和真实 observation
2. 跑 PyTorch rollout5/10 基线
3. 导出真实 `frozen_prefix + rollout5/10` Core ML 包
4. 做 rollout 数值校验
5. 做 `CPU_ONLY / CPU_AND_NE / ALL` benchmark
6. 补 `MLX / Metal` 同形态 baseline
7. 基于数值和性能结果决定是否继续 ANE 深化

## 7. 成功标准

下一阶段可以判定为“成功推进”，至少需要同时满足：

- 真实 checkpoint 下 `rollout5/10` 可稳定导出
- `PyTorch vs Core ML` 的 rollout 末端误差可解释且不失控
- `CPU_AND_NE` 或 `ALL` 相对 `CPU_ONLY` 仍有稳定收益
- 与 `MLX / Metal` 基线比较后，ANE 路线仍有继续投入的理由

## 8. 停机条件

出现以下任一情况，应停止继续投入 ANE 专项工程：

- 真实模型下 rollout 数值误差显著累积
- 真实模型下 `CPU_AND_NE` 不再优于 `CPU_ONLY`
- `MLX / Metal` 同形态 baseline 明显更优
- 为维持 Core ML 可导出性而引入过多特化逻辑，导致方案工程上不可维护

## 9. 下一阶段建议产物

代码：

- `openpi/scripts/validate_rollout_coreml.py`
- 真实 checkpoint 加载与 smoke test 脚本
- `MLX / Metal` benchmark 脚本

文档：

- `ROLL_OUT_NUMERICS.md`
- `APPLE_BACKEND_BASELINE.md`
- 下一阶段阶段性报告

数据：

- rollout 数值校验 JSON
- rollout benchmark CSV 或 JSON
- 不同 compute unit 的对照表

## 10. 当前结论的工作化表达

下一阶段不是去证明“ANE 会赢”，而是去验证下面这个更窄、更工程化的命题：

> 在真实 `openpi` 权重与真实 prefix 条件下，`frozen_prefix + rollout5/10` 是否仍然能在 Apple 后端上形成一个数值可接受、性能上值得继续推进的固定子图。

如果这个命题成立，ANE 才从“局部潜力”进入“明确可投”。

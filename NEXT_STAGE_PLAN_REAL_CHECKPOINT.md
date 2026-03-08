# openpi Core ML / ANE 下一阶段计划（真实权重之后）

日期：2026-03-07

## 0. 当前进展更新

截至 2026-03-07 最新收敛结论：

- `rollout5 + aloha_obs`、`rollout6 + aloha_obs`、`rollout8 + aloha_obs` 都已完成导出与 compiled runtime 评估
- 三者的 `CPU_AND_NE` 首轮 compiled load 都能完成
- 三者的 warm compiled path 都成立，且 `CPU_AND_NE` 推理都快于 `CPU_ONLY`
- `rollout10 + aloha_obs` 的 `CPU_AND_NE` 首轮 compiled load 仍未在合理时间内完成

因此，当前机器上的阶段性基线应调整为：

> 本机已验证可用的 ANE 子图上限，暂定为 `rollout8 warm path`。

这会直接改变后续计划的优先级：

- 不再把“继续盲测更深 rollout”当成默认主线
- 先把 `rollout8 warm path` 视为当前可交付基线
- 只有在需要进一步压缩阈值区间时，才继续碰 `rollout9`

截至 2026-03-06 晚些时候，`Gate 1` 已取得第一轮实测结果：

- 已新增公开样本生成脚本：
  - `openpi/scripts/build_public_aloha_sim_observation.py`
- 已新增真实 prefix profile 脚本：
  - `openpi/scripts/profile_prefix.py`
- 已从 `lerobot/aloha_sim_transfer_cube_human` 生成一份可直接加载的 batched observation：
  - `openpi/artifacts/observations/aloha_sim_row000000.npz`
- 已完成真实 `pi0_base_pytorch_bf16 + observation prefix` profile：
  - `openpi/artifacts/prefix_profiles/aloha_sim_row000000_prefix_profile.json`

第一轮实测结果：

- `load_sec = 174.260`
- `prefix_sec = 114.150`
- `prefix_len = 816`
- `prefix_active_tokens = 260`
- `num_layers = 18`
- `key/value cache shape = [1, 1, 816, 256]`

这意味着：

- 真实视觉 prefix 已经接通
- prefix token / KV cache 规模明显大于此前 `text_only` 原型
- 已可进入“基于真实 frozen prefix 导出并评估 rollout10”

截至 2026-03-06 更晚些时候，`Gate 2` 已取得部分结果：

- 已导出：
  - `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage`
  - `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.json`
- 已完成 `cpu_only` 评估：
  - `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_eval.json`

其中：

- `load_sec = 178.091`
- `prefix_sec = 69.537`
- `torch_rollout_sec = 9.586`
- `cpu_only ms_per_iter = 42794.226`

当前新的阻塞点：

- 真实 `rollout10 + cpu_and_ne` 的首次 runtime 成本过高
- 在本机上，两次尝试都未在合理时间内完成
- 首次运行时生成了约 `5.9GB` 的 Core ML / e5rt 编译缓存
- 纯 Core ML runtime profiling 进一步表明，问题已经收缩到 `MLModel(...)` load/compile 阶段

这意味着 `Gate 2` 还不能判定通过或失败，只能判定为：

- 导出已完成
- `cpu_only` 已完成
- `cpu_and_ne` 仍待解决

纯 runtime profiling 额外结果：

- 新增脚本：
  - `openpi/scripts/profile_coreml_runtime.py`
- `cpu_only` 纯 runtime 首次成本：
  - `load_sec = 51.055`
  - `first_predict_sec = 1.013`
  - `benchmark_ms_per_iter = 523.395`
  - `MLModel(...)` load 期间新增约 `6.31GB` cache/runtime 成本
- `cpu_and_ne` 纯 runtime：
  - 仍停在 `MLModel(...)` load 阶段，未写出 `load_sec`

这意味着下一步的技术问题已经不是“PyTorch 链路是否太慢”，而是：

- `cpu_and_ne` 的纯 Core ML runtime 首次 load/compile 为什么明显更难完成

缓存隔离实验进一步确认了这一点：

- 新增脚本：
  - `openpi/scripts/isolate_coreml_load.py`
- 汇总结果：
  - `openpi/artifacts/runtime_isolation/rollout10_load_isolation_summary.json`

在空缓存环境下：

- `cpu_only`
  - `status=completed`
  - `load_sec=54.929`
  - `cache_bytes_before=0`
  - `cache_bytes_after_load=0`
- `cpu_and_ne`
  - `status=timeout`
  - `elapsed_sec=90.032`
  - 仍停在 `stage=before_load`

这意味着：

- 问题不是“已有缓存让结果变乱了”
- 而是 `cpu_and_ne` 在空缓存环境下也难以完成首次 load

系统实际路径追踪进一步给出了更具体的定位：

- 新增脚本：
  - `openpi/scripts/trace_coreml_runtime_paths.py`
- 结果文档：
  - `openpi/artifacts/runtime_trace/rollout10_trace_findings.md`

当前已确认：

- 两条路径都会先在 `$TMPDIR` 下生成与模型 basename 对应的 `.mlmodelc`
- `cpu_only` 会进一步命中 `main_bnns/bnns_program.bnnsir`
- `cpu_and_ne` 会进一步命中 `main_ane/ane_mil_model/model.mil` 和 `weights1.bin`

这意味着下一步问题已经能被更精确地表述为：

- `cpu_and_ne` 的 ANE 相关 compile/load 路径为什么在真实 `rollout10` 上显著更难完成

## 1. 当前起点

我们已经完成了下面这些关键节点：

- 真实 `pi0_base` JAX checkpoint 已转换成 PyTorch `bfloat16`
- 真实权重 smoke test 已通过
- 第一份非 `debug` 的真实 `frozen_prefix + rollout5` Core ML 包已导出
- 在 `M1 Air / 16GB` 上，真实 `rollout5` 的 `cpu_and_ne` 相对 `cpu_only` 约快 `2.88x`
- 真实 `rollout5` 的数值偏差已降到可继续推进的范围

这意味着下一阶段不再需要回答“这条路线是否完全不可行”，而是要回答更具体的问题：

> 在真实视觉 prefix 和更深 rollout 下，这个优势还能剩下多少？

## 2. 下一阶段主目标

主目标：

- 验证真实 observation prefix 接入后，`frozen_prefix + rolloutN` 是否仍保持明显价值。

次目标：

- 验证 `rollout10` 是否继续放大 `CPU_AND_NE` 优势
- 验证真实 observation prefix 下的数值保真
- 建立 `MLX / Metal` 同形态 baseline
- 将真实评估流程改造成“单次加载、多次评估”的默认路径

非目标：

- 不做 openpi 全栈迁移到 ANE
- 不在没有真实视觉 prefix 的情况下宣布端到端成立
- 不把 `cpu_and_ne > cpu_only` 误读成 `ANE > MLX/Metal`

## 3. 关键判断门

### Gate 1: 真实 observation prefix

必须完成：

- 接入至少一份真实 observation `.npz`
- 跑通真实多模态 `prepare_prefix()`
- 不再依赖 `text_only`

通过标准：

- 能稳定得到真实 prefix context
- prefix token 数和 KV cache 形状明显大于当前 `48-token` 原型

失败即停止：

- 如果真实 observation prefix 在本机根本无法稳定跑通，暂停 ANE 深化，先处理 prefix 路径

### Gate 2: 上限确认

当前状态：

- `rollout8 + aloha_obs` 已通过“首轮 compiled load 可完成 + warm path 可用”两项要求
- `rollout10 + aloha_obs` 仍未通过 `cpu_and_ne` 首轮 compiled load

必须完成：

- 把 `rollout8 warm path` 固化为当前机器的可用基线
- 只有在需要进一步缩小边界时，才增量评估 `rollout9`

通过标准：

- `rollout8` 的 warm `cpu_and_ne` 继续稳定快于 `cpu_only`
- 文档和计划明确把 `rollout8` 作为当前上限，而不是继续假设 `rollout10` 可用

失败即停止：

- 如果 `rollout8` 结果本身被推翻，退回到 `rollout6`
- 如果 `rollout9` 或更深 rollout 的首轮 `cpu_and_ne` compiled load 继续不可控，不再把更深 rollout 视为短期目标

### Gate 3: 同形态 Apple GPU baseline

必须完成：

- 补 `MLX / Metal` 同形态 baseline
- 至少对齐 `rollout5`

通过标准：

- 能回答“ANE 是有条件最优，还是只是优于 CPU”

失败即停止：

- 如果 `MLX / Metal` 明显更优，ANE 路线降级为次优备选

## 4. 工作流拆分

### Workstream A: 真实 prefix 接入

任务：

1. 定义真实 observation `.npz` 最小 schema
2. 接一份真实 episode dump
3. 跑通 `prepare_prefix()` 的真实多模态路径
4. 记录真实 prefix token 数、KV cache 形状和 `prefix_sec`

交付物：

- 一份真实 observation 样本
- 一份 prefix profile 结果

### Workstream B: 上限压缩

任务：

1. 固化 `rollout8 + aloha_obs` 为当前基线
2. 如有必要，只增量测试 `rollout9`
3. 不默认继续扩展到更深 rollout，除非 `rollout9` 明确仍可用

交付物：

- `rollout10` `.mlpackage`
- `rollout10` metadata
- `rollout10` eval JSON

当前状态：

- `rollout8`：已完成导出、首轮 load、warm reuse
- `rollout10`：`cpu_only` 已完成，`cpu_and_ne` 首轮 compiled load 未完成
- 下一步不是继续盲跑 `rollout10`，而是以 `rollout8` 为基线评估是否值得做 `rollout9`

### Workstream C: 数值校验

任务：

1. 对真实 `rollout5`
2. 对真实 `rollout10`
3. 分别比较：
   - `cpu_only`
   - `cpu_and_ne`
   相对 PyTorch rollout 的偏差

交付物：

- 一份数值汇总表
- 一份误差随 rollout 深度变化的报告

### Workstream D: MLX / Metal baseline

任务：

1. 明确最小同形态输入输出
2. 建立 `rollout5` baseline
3. 如果可行，再补 `rollout10`

交付物：

- 一份 Apple GPU 对照表

### Workstream E: 评估基础设施

任务：

1. 把“单次加载、多次评估”定为默认模式
2. 避免每次脚本都重复 `160s` 的 checkpoint 加载
3. 增加阶段性输出和中间 JSON 落盘

交付物：

- 稳定的评估脚本
- 可重复运行的结果目录结构

## 5. 下一阶段优先级

P0：

- 真实 `rollout10 cpu_and_ne` runtime 成本处理
- 单次加载评估脚本稳定化
- `MLX / Metal` baseline

P1：

- `MLX / Metal` baseline
- 多个 observation 样本复测

P2：

- 多相机 / 更长 prefix
- 并发候选 sidecar

## 6. 成功标准

下一阶段可以判定为有效推进，至少要同时满足：

- 真实 observation prefix 已接通
- 真实 `rollout10` 已导出并评估
- `cpu_and_ne` 相对 `cpu_only` 在真实 observation 下仍有稳定收益
- 数值偏差在 `rollout10` 下仍可解释
- 已有同形态 `MLX / Metal` baseline

## 7. 停机条件

出现以下任一情况，应暂停继续深化 ANE 路线：

- 真实 observation prefix 下，优势基本消失
- `rollout10` 偏差明显失控
- `cpu_and_ne` 首次 runtime 成本高到无法形成稳定可复测基线
- `MLX / Metal` 同形态结果明显更优
- 继续推进需要过多特殊分支，导致工程上不可维护

## 8. 下一阶段的一句话目标

下一阶段不是去证明“ANE 已经解决 openpi”，而是去验证：

> 在真实视觉 prefix 下，以 `rollout8 warm path` 为当前可用上限时，ANE 作为固定 rollout 内核加速器，是否已经具备足够明确的阶段性价值；如果还要继续扩展，上限能否进一步推进到 `rollout9`。

在当前状态下，这句话还需要加一个更具体的前置条件：

> 首先要把 `cpu_and_ne` 的纯 Core ML runtime 首次 load/compile 成本压到可复测的范围内。

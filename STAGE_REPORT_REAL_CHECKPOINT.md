# openpi Core ML / ANE 真实权重阶段性报告

日期：2026-03-07

## 1. 本次阶段的目标

上一阶段已经证明：

- `suffix_step` 可以从 `sample_actions()` 中剥离
- `frozen_prefix + rollout5/10` 在 `debug` 配置下比单步更接近 ANE 友好形态
- 在 `debug` 原型上，`CPU_AND_NE` 对 `rollout5/10` 已经开始优于 `CPU_ONLY`

这一阶段的目标不是继续扩大 `debug` 结论，而是推进到更接近真实模型的形态：

- 接入真实 PyTorch checkpoint
- 验证真实权重下的 `prepare_prefix()` / `suffix_step()` 可运行
- 导出第一份非 `debug` 的 `frozen_prefix + rollout5` Core ML 包
- 测一次真实权重下的 `cpu_only` / `cpu_and_ne` 表现

## 1.1 当前收敛结论

截至 2026-03-07，本机公开 Core ML 路线已经可以先收敛成一个明确判断：

> 当前机器上，已验证可用的 ANE 子图上限，暂定为 `rollout8 + aloha_obs` 的 `CPU_AND_NE` warm compiled path。

这里的“已验证可用”包含两层含义：

- 首轮 compiled load 能完成
- warm reuse 后，`CPU_AND_NE` 既可稳定加载，也可稳定快于 `CPU_ONLY`

对应结果：

- `rollout5 + aloha_obs`
  - `cpu_and_ne` 首轮 compiled load：`63.566s`
  - warm `benchmark_ms_per_iter = 119.959`
- `rollout6 + aloha_obs`
  - `cpu_and_ne` 首轮 compiled load：`79.526s`
  - warm `benchmark_ms_per_iter = 126.615`
- `rollout8 + aloha_obs`
  - `cpu_and_ne` 首轮 compiled load：`101.889s`
  - warm `benchmark_ms_per_iter = 166.175`
- `rollout10 + aloha_obs`
  - 之前的 `cpu_and_ne` 首轮 compiled load 未在合理时间内完成

因此，这一阶段不再把“可用上限”写成模糊的“5 到 10 之间”，而是先明确写成：

- 已验证上限：`rollout8 warm path`
- 未验证通过：`rollout10 cpu_and_ne` 首轮 compiled load

补充说明：

- `rollout8` 升格为当前上限，不只是因为它跑得通
- 也因为离线质量对比里，它已经明显比 `rollout5/6` 更接近 `rollout10`
- 同时，当前已接通的 Apple GPU 最小基线也没有逼近它
- 而且 `MLX` 路线虽然已经被推进到真实 prefix KV interaction 级别，但还没有形成可直接与当前 ANE 结果等价对标的完整实现

## 2. 新增代码与脚本

本阶段新增或补强的入口：

- `openpi/src/openpi/shared/observation_io.py`
- `openpi/scripts/smoke_test_rollout.py`
- `openpi/scripts/validate_rollout_coreml.py`
- `openpi/scripts/evaluate_rollout_coreml.py`

其中本阶段最关键的是：

- `evaluate_rollout_coreml.py`

它会：

1. 只加载一次真实 PyTorch checkpoint
2. 只准备一次 prefix
3. 运行一次 PyTorch rollout
4. 依次运行多个 Core ML compute unit
5. 把结果写入一个 JSON

这样避免了重复付出 `load_pytorch()` 的巨大成本。

## 3. 真实 checkpoint 接入

### 3.1 权重来源

本机已有 `pi0_base` 的 JAX checkpoint 缓存。

本阶段将它转换成 PyTorch `bfloat16`：

- `~/.cache/openpi/openpi-assets/checkpoints/pi0_base_pytorch_bf16/model.safetensors`
- `~/.cache/openpi/openpi-assets/checkpoints/pi0_base_pytorch_bf16/config.json`

### 3.2 权重体积

- 原本地 PyTorch `float32` 权重：约 `13.0GB`
- 新转换的 `bfloat16` 权重：约 `6.5GB`

这一步的意义很直接：

- 让真实权重在 `M1 Air / 16GB` 上至少进入“可加载、可实验”的范围

### 3.3 checkpoint 元信息

`config.json` 内容：

```json
{
  "action_dim": 32,
  "action_horizon": 50,
  "paligemma_variant": "gemma_2b",
  "action_expert_variant": "gemma_300m",
  "precision": "bfloat16"
}
```

## 4. 真实权重 smoke test

为了先确认接入链路，我们没有一上来跑完整 rollout benchmark，而是先验证：

- `load_pytorch()`
- `prepare_prefix()`
- 单步 `suffix_step()`

配置：

- `config=pi0_aloha_sim`
- `checkpoint=pi0_base_pytorch_bf16`
- `observation=artifacts/observation_template_debug.npz`
- `prefix_mode=text_only`

结果：

- `load_sec=136.045`
- `prefix_sec=4.173`
- `suffix_sec=0.779`
- `out_shape=[1, 50, 32]`

结论：

- 真实权重已可在本机完成最小推理闭环
- 当前最大成本是 checkpoint 加载，不是单步 suffix 推理

## 5. 真实 rollout5 Core ML 导出

### 5.1 导出目标

本阶段成功导出了第一份非 `debug` 的真实 rollout 包：

- `openpi/artifacts/rollout5_pi0_base_bf16_frozen.mlpackage`
- `openpi/artifacts/rollout5_pi0_base_bf16_frozen.json`

导出配置：

- `config=pi0_aloha_sim`
- `checkpoint=pi0_base_pytorch_bf16`
- `prefix_mode=text_only`
- `prefix_binding=frozen_prefix`
- `export_target=rollout`
- `rollout_steps=5`
- `export_precision=float32`

### 5.2 包体积

- `.mlpackage` 大小：约 `603MB`

相对于 `debug` 原型，这已经不是玩具图了。

### 5.3 metadata

导出 metadata 显示：

- `num_layers=18`
- `prefix_pad_masks_shape=[1, 48]`
- `prefix_offsets_shape=[1, 1]`
- `state_shape=[1, 32]`
- 每层 KV cache shape：
  - `[1, 1, 48, 256]`

这说明真实 base 权重下的 rollout 图规模，已经明显高于前一阶段的 `debug` 子图。

## 6. 单次加载评估

为了避免重复加载真实 checkpoint，本阶段新增单次加载评估脚本：

- `openpi/scripts/evaluate_rollout_coreml.py`

该脚本只加载一次模型，然后一次性输出：

- `load_sec`
- `prefix_sec`
- `torch_rollout_sec`
- 每个 Core ML compute unit 的：
  - `ms_per_iter`
  - `max_abs_diff`
  - `mean_abs_diff`
  - `rms_diff`

本次评估配置：

- `config=pi0_aloha_sim`
- `checkpoint=pi0_base_pytorch_bf16`
- `model=rollout5_pi0_base_bf16_frozen.mlpackage`
- `prefix_mode=text_only`
- `rollout_steps=5`
- `benchmark_iters=2`
- `compute_units=[cpu_only, cpu_and_ne]`

结果见：

- `openpi/artifacts/rollout5_pi0_base_bf16_eval.json`

## 7. 真实 rollout5 结果

### 7.1 前置成本

- `load_sec=160.031`
- `prefix_sec=22.509`
- `torch_rollout_sec=1.076`

这里有两个非常重要的现象：

1. 真实权重下，模型加载已经进入分钟级
2. 一旦模型已经加载并完成 prefix，单次 PyTorch rollout 反而只剩秒内级别

这意味着：

- 当前最主要的工程瓶颈是“反复重新加载模型”
- 不是 rollout 本身不可跑

### 7.2 `cpu_only`

- `ms_per_iter=177.479`
- `max_abs_diff=0.2094`
- `mean_abs_diff=0.03706`
- `rms_diff=0.05614`

### 7.3 `cpu_and_ne`

- `ms_per_iter=61.699`
- `max_abs_diff=0.02854`
- `mean_abs_diff=0.00412`
- `rms_diff=0.00615`

### 7.4 对比结论

在这个真实 base 权重 + frozen_prefix + rollout5 原型上：

- `CPU_AND_NE` 相对 `CPU_ONLY` 约快 `2.88x`
- `CPU_AND_NE` 的数值偏差也明显更小

这比 `debug` 阶段更有价值，因为它不再只是随机初始化的小图原型。

## 8. 当前阶段的核心结论

这一阶段把结论进一步推进了：

1. 我们已经不再停留在 `debug` 原型

- 已经拿到真实 base 权重
- 已经跑通真实权重 smoke test
- 已经导出真实 `rollout5` Core ML 包

2. `frozen_prefix + rollout5` 在真实 base 权重下依然值得继续

3. 当前 `ANE/Core ML` 路线已经给出本机可用基线

- 当前机器上，公开 Core ML 路线最稳的结论仍然是：
  - `rollout8 + aloha_obs + CPU_AND_NE warm compiled path`
- 这条线已经不只是原型能跑通
- 它已经具备：
  - 已验证可用上限
  - 明确 warm-path 收益
  - 可重复 benchmark 口径

4. 当前 `MLX` 路线已经证明“技术上可做”，但还没有形成完整对标实现

在本阶段后半段，`MLX` 路线被推进了四级原型：

- `surrogate`
- `suffixlite`
- `blocklite`
- `prefixkvlite`

其中最新的 `prefixkvlite` 已经包含：

- 真实 checkpoint
- 真实 `prepare_prefix()`
- 真实 non-`pi05` suffix embedding path
- 一层真实 `Gemma` expert block
- 真实第一层 prefix KV interaction

对应结果：

- `load_sec = 292.709`
- `prefix_sec = 66.852`
- `first_sec = 0.589`
- `benchmark_ms_per_iter = 2.957`
- `prefix_len = 816`
- `total_kv_len = 867`

这意味着：

- `MLX` 不再只是“环境已装好”
- 也不再只是“generic surrogate loop”
- 当前真正没有接上的，已经缩小到：
  - multi-layer expert stack
  - multi-layer cache propagation

但同样需要明确：

- 这还不是完整 `openpi -> MLX` 实现
- 也不能直接把这些数字写成“MLX 已优于 ANE”

5. 当前真正的决策重点已经改变

现在最重要的问题已经不是“这两条路线能不能走”。

这个问题基本已经回答：

- `ANE/Core ML`：能走，而且已有本机可用基线
- `MLX`：也能走，而且已经跨过了真实 suffix 和真实第一层 prefix KV 这两个关键结构门槛

因此，下一阶段更像是在回答：

- 哪条路线更值得继续投工程时间
- 是否要设计 `MLX/CPU prefix + ANE rollout8` 的粗粒度混合架构

## 9. `MLX` 路线补充结论

为了避免总报告只保留 ANE 线、而把 `MLX` 进展散落在子文档里，这里单独收敛当前 `MLX` 结论。

### 9.1 当前进展层级

`MLX` 路线当前已经完成：

1. 运行时接通
2. `rollout8 surrogate` 原型
3. `suffixlite`
   - 真实 suffix-side 投影与时间嵌入
4. `blocklite`
   - 一层真实 `Gemma` block
5. `prefixkvlite`
   - 真实第一层 prefix KV interaction

### 9.2 当前最稳的判断

- `MLX` 已经不再是“理论备选”
- 它已经进入“技术上可持续推进”的状态
- 但当前仍不能写成：
  - `MLX > ANE`
  - 或者 `MLX` 已经形成完整 Apple GPU 替代路线

### 9.3 当前工程含义

这条线现在最有价值的意义不是给出最终性能结论，而是去掉了一个长期不确定性：

- Apple GPU 侧并非只能停留在 `PyTorch/MPS`
- 在这台机器上，原生 `MLX` 已经可以承接：
  - 真实 suffix-side 计算
  - 一层真实 block
  - 真实第一层 prefix cache handoff

这使得后续关于 `MLX/ANE` 分工的设计讨论，不再建立在纯假设上。

- 不只是概念可行
- 已经有真实 `.mlpackage`
- 已经有第一组 `cpu_only` / `cpu_and_ne` 结果

3. 真实权重下，`CPU_AND_NE` 仍明显优于 `CPU_ONLY`

- 速度更快
- 数值偏差更小

4. 当前首要优化方向不是单步 suffix，而是减少重复加载模型

- `load_sec` 已经远大于 `prefix_sec`
- `prefix_sec` 又远大于单次 rollout 本体

## 8.1 `rollout8` 质量与 Apple GPU 对照的新增结论

在本阶段后续补充的 `Workstream A/B/C` 里，又得到三条对当前判断很关键的新结果。

### A. `rollout8` 的离线质量已做 batch4 验证

新增产物：

- `openpi/artifacts/quality/rollout_depth_compare_pi0_base_aloha_obs_batch4.json`
- `openpi/artifacts/quality/rollout8_vs_rollout10_quality_batch4.md`

对 4 条真实 `aloha_obs` 样本，相对 `rollout10` 的聚合结果：

- `rollout5 avg_mean_abs_diff = 0.013056`
- `rollout6 avg_mean_abs_diff = 0.008810`
- `rollout8 avg_mean_abs_diff = 0.003241`

这说明：

- `rollout8` 不只是“比 5/6 更快”
- 它也明显比 `rollout5/6` 更接近 `rollout10`
- 因此，把 `rollout8` 作为当前默认 ANE 基线，已经同时得到性能和离线质量两方面支撑

### B. Apple GPU 最小基线已补充

新增产物：

- `openpi/artifacts/quality/mlx_env_probe.json`
- `openpi/artifacts/quality/mlx_metal_baseline.md`
- `openpi/artifacts/quality/rollout8_kernel_cpu_to_mps.json`
- `openpi/artifacts/quality/rollout8_kernel_cpu_to_cpu.json`

当前结果：

- `MLX` 运行时已接通
- 但仍没有原生 `openpi -> MLX` 实现
- `PyTorch/MPS` 在真实 prefix 直接路径上会 OOM
- 即使退化成“CPU 准备 prefix，只比较 frozen rollout kernel”：
  - `PyTorch/MPS = 1407.851 ms/iter`
  - `Core ML CPU_ONLY = 457.132 ms/iter`
  - `Core ML CPU_AND_NE = 166.175 ms/iter`

这说明：

- 当前已接通的 Apple GPU 最小路径还没有逼近 ANE warm path
- 但这还不能被扩大成“ANE 一定优于所有 MLX / Metal 路径”

### C. `rollout10` cliff 已从“猜测 OOM”收缩到“load latency 更重”

新增产物：

- `openpi/artifacts/runtime_compiled/rollout10_cpu_only_pressure.json`
- `openpi/artifacts/runtime_compiled/rollout10_cpu_and_ne_pressure.json`
- `openpi/artifacts/runtime_compiled/rollout10_cliff_diagnosis.md`

结果：

- `cpu_only load_sec = 48.456`
- `cpu_and_ne load_sec = 96.383`
- `cpu_only peak_rss_kb = 5742480`
- `cpu_and_ne peak_rss_kb = 1125712`

这意味着：

- `rollout10 + cpu_and_ne` 不是已经被证明“必然 OOM”
- 当前更像是 backend-specific load latency cliff
- 问题不应再被简单描述成“统一内存不够”

## 9. 真实 observation + rollout10 更新

在真实 observation 路径接通后，本阶段继续推进到了：

- `openpi/artifacts/observations/aloha_sim_row000000.npz`
- `openpi/artifacts/prefix_profiles/aloha_sim_row000000_prefix_profile.json`
- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.json`

### 9.1 真实 observation prefix 规模

对公开 `aloha_sim` 单帧 observation 的 prefix profile 结果：

- `load_sec=174.260`
- `prefix_sec=114.150`
- `prefix_len=816`
- `prefix_active_tokens=[260]`
- `num_layers=18`
- `key/value cache shape=[1, 1, 816, 256]`

这和此前 `text_only` 原型相比，有两个重要变化：

1. 真实视觉 prefix 已经接通
2. prefix token / KV cache 规模已经显著放大，不再是 `48-token` 小原型

### 9.2 真实 observation 下的 rollout10 导出

已成功导出：

- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.json`

导出 metadata：

- `rollout_steps=10`
- `prefix_pad_masks_shape=[1, 816]`
- `state_shape=[1, 32]`
- `key/value cache shape=[1, 1, 816, 256]`

包体积：

- `.mlpackage` 约 `619MB`

### 9.3 真实 observation 下的 rollout10 评估

已完成 `cpu_only` 部分评估，结果见：

- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_eval.json`

结果：

- `load_sec=178.091`
- `prefix_sec=69.537`
- `torch_rollout_sec=9.586`

`cpu_only`：

- `ms_per_iter=42794.226`
- `max_abs_diff=1.3832`
- `mean_abs_diff=0.08162`
- `rms_diff=0.22928`

### 9.4 新阻塞点

对真实 observation 下的 `cpu_and_ne`，本阶段进行了两次单独尝试：

- 一次和 `cpu_only` 一起跑
- 一次只跑 `cpu_and_ne`，并把 `benchmark_iters` 降到 `1`

两次都没有在本轮内产出最终结果，因此被主动停止。

这意味着新的阻塞点已经很明确：

- 真实 `rollout10 + cpu_and_ne` 的首次 runtime 成本本身已经变成工程问题
- 当前还不能据此证明真实 observation 下 `cpu_and_ne` 继续优于 `cpu_only`

额外现象：

- 首次运行时，本机生成了约 `5.9GB` 的 Core ML / e5rt 编译缓存

这说明当前不再只是“脚本慢”，而是系统级 runtime 初始化成本已经显著抬高。

### 9.5 纯 Core ML runtime 拆解

为避免把 PyTorch 加载、prefix 计算和 rollout 参考计算混进来，本阶段新增了最小 profiling 脚本：

- `openpi/scripts/profile_coreml_runtime.py`

该脚本只做四件事：

1. 记录 `MLModel(...)` load 前缓存体积
2. 计时 `MLModel(...)` load
3. 计时首次 `predict`
4. 计时一次后续 `predict`

#### `cpu_only`

结果文件：

- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_runtime_cpu_only.json`

结果：

- `load_sec=51.055`
- `first_predict_sec=1.013`
- `benchmark_ms_per_iter=523.395`
- `cache_bytes_before=13297399034`
- `cache_bytes_after_load=19612423972`

也就是说，仅 `MLModel(...)` load 这一步，就新增了约 `6.31GB` 的 runtime/cache 成本。

#### `cpu_and_ne`

结果文件：

- `openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_runtime_cpu_and_ne.json`

当前只写出了最初始阶段：

- `cache_bytes_before=19612423972`

随后进程停留在 `MLModel(...)` load 阶段，没有完成到能写出 `load_sec` 的程度，因此被主动停止。

这进一步缩小了问题范围：

- 当前最重的首次成本，已经可以定位到纯 Core ML runtime 的 load/compile 路径
- 而不是 PyTorch 参考链路
- 且 `cpu_and_ne` 的 load 路径明显比 `cpu_only` 更难完成

### 9.6 缓存隔离实验

为了确认问题是否来自“已有缓存污染”，本阶段又补了缓存隔离实验脚本：

- `openpi/scripts/isolate_coreml_load.py`

它的做法是：

1. 为每个 compute unit 创建独立 `HOME`
2. 让子进程在空缓存环境下只执行 `MLModel(...)` load
3. 单独记录该隔离 `HOME` 下的 `e5rt` 目录增量和 load 时间

汇总结果：

- `openpi/artifacts/runtime_isolation/rollout10_load_isolation_summary.json`

#### `cpu_only`

隔离结果：

- `status=completed`
- `elapsed_sec=58.224`
- `load_sec=54.929`
- `cache_bytes_before=0`
- `cache_bytes_after_load=0`

这说明：

- 在空缓存环境下，`cpu_only` 的纯 Core ML `MLModel(...)` load 仍然是 `~55s`
- 但它并没有把增量写进该隔离 `HOME` 下的 `e5rt` 目录

#### `cpu_and_ne`

隔离结果：

- `status=timeout`
- `elapsed_sec=90.032`
- `cache_bytes_before=0`
- `stage=before_load`

这说明：

- 在空缓存环境下，`cpu_and_ne` 连 `MLModel(...)` load 都没有在 `90s` 内完成
- 也就是说问题确实集中在 `cpu_and_ne` 的 load/compile 路径
- 不再能用“PyTorch 参考链路太慢”来解释

### 9.7 系统实际路径追踪

为确认 runtime 到底把东西写到哪里，本阶段继续补了：

- `openpi/scripts/trace_coreml_runtime_paths.py`
- `openpi/artifacts/runtime_trace/rollout10_trace_findings.md`

该实验使用唯一模型别名，在 `MLModel(...)` load 期间追踪：

- `$TMPDIR`
- `~/Library/Caches`

结果显示两条 compute unit 都会先在 `$TMPDIR` 下生成与输入模型 basename 对应的 `.mlmodelc`：

- `.../rollout10_pi0_base_bf16_aloha_obs_frozen_<token>.mlmodelc`

其中：

- `cpu_only` 进一步命中了：
  - `~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/.../main/main_bnns/bnns_program.bnnsir`
- `cpu_and_ne` 进一步命中了：
  - `~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/.../main/main_ane/ane_mil_model/model.mil`
  - `~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/.../main/main_ane/ane_mil_model/weights1.bin`

这意味着：

- 问题不只是“临时 `.mlmodelc` 打包”
- `cpu_and_ne` 的系统实际路径已经进入了 `main_ane/ane_mil_model` 分支
- 当前 bottleneck 更像是 ANE 相关 compile/load 路径，而不是 generic Core ML 路径

## 10. 仍然存在的限制

本阶段还不能被解释为“ANE 路线已经完全证实”。

主要限制：

- 使用的是 `pi0_base`，不是最终任务专用 checkpoint
- 仍使用 `text_only` prefix，不是真实多相机 observation prefix
- 虽然已经接入真实 observation，但当前只是一份公开 `aloha_sim` 单帧样本
- `rollout10` 只完成了导出和 `cpu_only` 评估，`cpu_and_ne` 仍未跑完
- 还没有 `MLX / Metal` 同形态 baseline
- 当前结果来自单机：
  - `MacBook Air M1`
  - `16GB`

## 11. 下一步建议

优先级建议：

1. 先把真实 `rollout10 cpu_and_ne` 的 runtime 成本问题单独工程化处理
2. 并行推进 `MLX / Metal` 同形态 baseline
3. 之后再决定是否继续扩大 observation 样本规模

- 导出真实 `rollout10` Core ML 包
- 用 `evaluate_rollout_coreml.py` 跑同样的单次加载评估

2. 把真实 observation prefix 接进来

- 不再停留在 `text_only`
- 至少接入一份真实 `.npz` observation

3. 评估 `MLX / Metal` 同形态 baseline

- 避免把 `CPU_AND_NE` 的相对优势误读为绝对最优

4. 将“单次加载、多次评估”作为后续默认实验范式

- 避免真实权重实验被反复 `load_pytorch()` 拖垮

## 11. 本阶段新增产物

文档与结果：

- `STAGE_REPORT_REAL_CHECKPOINT.md`
- `openpi/artifacts/real_checkpoint_results/pi0_base_bf16_smoke.txt`
- `openpi/artifacts/real_checkpoint_results/rollout5_pi0_base_bf16_export.txt`
- `openpi/artifacts/rollout5_pi0_base_bf16_eval.json`

模型产物：

- `~/.cache/openpi/openpi-assets/checkpoints/pi0_base_pytorch_bf16/model.safetensors`
- `openpi/artifacts/rollout5_pi0_base_bf16_frozen.mlpackage`
- `openpi/artifacts/rollout5_pi0_base_bf16_frozen.json`

脚本：

- `openpi/scripts/evaluate_rollout_coreml.py`

## 12. 本阶段的一句话结论

我们已经从“debug 原型验证”推进到了“真实 base 权重下的 rollout5 Core ML 子图验证”，而且在这台机器上，`CPU_AND_NE` 相对 `CPU_ONLY` 仍保持了大约 `2.9x` 的优势。

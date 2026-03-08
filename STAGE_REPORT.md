# openpi suffix_step / Core ML / ANE 阶段性报告

## 1. 目标

本阶段实验围绕 `DRAFT.md` 的核心判断展开：

- 不改算法，不丢 prefix。
- 将 `openpi` 推理路径中的重复热点从整条 `sample_actions()` 中剥离。
- 先验证单步 `suffix_step` 是否值得迁移。
- 再验证 `5-step / 10-step` unroll 后，Core ML / ANE 路径是否开始体现价值。

目标不是完成最终 ANE 部署，而是建立一条可重复的工程路径：

```python
prefix_ctx = prepare_prefix(observation)
x = noise
for t in schedule:
    x = suffix_step(prefix_ctx, x, t)
```

并进一步把它收敛成：

- `suffix_step`
- `frozen_prefix + suffix_step`
- `frozen_prefix + rollout5`
- `frozen_prefix + rollout10`

这些都应能被独立 benchmark 和独立导出。

## 2. 本机环境

机器环境：

- 机器：MacBook Air M1
- 内存：16 GB
- 系统：macOS 26.3
- Python 虚拟环境：`/Users/fbsh/ane-openpi/openpi/.venv`

补齐的本地依赖：

- `python3.11`
- `torch==2.7.1`
- `jax==0.5.3`
- `jaxlib==0.5.3`
- `coremltools==9.0`
- `transformers==4.53.2`
- `openpi-client`
- `pytest`
- `augmax`
- 其余 openpi 最小运行依赖

额外完成：

- 初始化了 `openpi/third_party/aloha`
- 初始化了 `openpi/third_party/libero`
- 将 `src/openpi/models_pytorch/transformers_replace/*` 覆盖到 `.venv` 内的 `transformers`

说明：

- 这台机器不是 `openpi` 官方支持的 Ubuntu + NVIDIA 环境。
- JAX/CUDA 路径不能作为本机主实验路径。
- 本机更适合做 PyTorch / Core ML / MPS / ANE 原型验证。

## 3. 代码改造

### 3.1 JAX 路径

在 JAX `pi0` 中补出了显式两段接口：

- `prepare_prefix()`
- `suffix_step()`

文件：

- `openpi/src/openpi/models/pi0.py`

结果：

- `sample_actions()` 不再内联 prefix KV cache 和 suffix step 逻辑。
- JAX 语义与 `DRAFT.md` 对齐。

### 3.2 PyTorch 路径

在 PyTorch `pi0_pytorch` 中显式化了：

- `PrefixContext`
- `prepare_prefix()`
- `suffix_step()`
- 保留 `denoise_step()` 作为兼容入口

文件：

- `openpi/src/openpi/models_pytorch/pi0_pytorch.py`

这是后续所有本机实验的主路径。

### 3.3 Benchmark 脚本

新增：

- `openpi/scripts/benchmark_suffix_step.py`

功能：

- 单独计时 `prepare_prefix`
- 单独计时重复 `suffix_step`
- 单独计时固定步数 unroll

为解决 `debug` 配置在本机 dummy 模型上的视觉/语言拼接问题，脚本支持：

- `prefix_mode=observation`
- `prefix_mode=text_only`

本阶段主要使用 `text_only` 作为结构验证模式。

## 4. Core ML 导出路径

### 4.1 扁平化 prefix context

新增：

- `openpi/src/openpi/models_pytorch/suffix_step_export.py`

实现：

- `FlatPrefixContext`
- `flatten_prefix_context()`
- `inflate_prefix_context()`
- `flatten_dynamic_cache()`
- `inflate_dynamic_cache()`

已确认当前 `debug` 配置下 prefix cache 为：

- 类型：`transformers.cache_utils.DynamicCache`
- 层数：4
- 每层 KV tensor shape：`[1, 1, 48, 16]`

### 4.2 导出 wrapper

新增三类 wrapper：

1. `SuffixStepCoreMLWrapper`

- prefix ctx 全部作为输入
- 用于结构验证

2. `FrozenPrefixSuffixStepCoreMLWrapper`

- prefix ctx 冻成 buffer
- 输入只剩：
  - `x_t`
  - `timestep`

3. `FrozenPrefixSuffixRolloutCoreMLWrapper`

- prefix ctx 冻成 buffer
- 固定 Euler schedule
- 输入只剩：
  - `x_init`

这三层逐步逼近真正的 ANE 子图。

### 4.3 导出脚本

新增：

- `openpi/scripts/export_suffix_step_coreml.py`

支持参数：

- `--prefix-binding flat_inputs`
- `--prefix-binding frozen_prefix`
- `--export-target suffix_step`
- `--export-target rollout`
- `--rollout-steps N`
- `--export-format torchscript|coreml`
- `--export-precision float32|bfloat16`

## 5. 导出产物

### 5.1 TorchScript

- `openpi/artifacts/suffix_step_debug.ts`

说明：

- 可导出，但体积非常大，约 `865M`
- 主要用于开发验证，不适合后续部署形态

### 5.2 Core ML：flat_inputs 单步

- `openpi/artifacts/suffix_step_debug.mlpackage`
- `openpi/artifacts/suffix_step_debug.json`

输入：

- `x_t`
- `timestep`
- `prefix_pad_masks`
- `prefix_offsets`
- `state_workaround`
- `key_cache_0..3`
- `value_cache_0..3`

输出：

- `v_t`

说明：

- 这是“把 prefix 变成显式张量输入”的版本。

### 5.3 Core ML：frozen_prefix 单步

- `openpi/artifacts/suffix_step_debug_frozen.mlpackage`
- `openpi/artifacts/suffix_step_debug_frozen.json`

输入：

- `x_t`
- `timestep`

输出：

- `v_t`

说明：

- 这是更 ANE-friendly 的最小单步子图。

### 5.4 Core ML：frozen_prefix rollout5

- `openpi/artifacts/rollout5_debug_frozen.mlpackage`
- `openpi/artifacts/rollout5_debug_frozen.json`

输入：

- `x_init`

输出：

- `x_out`

metadata 中记录：

- `export_target=rollout`
- `rollout_steps=5`

### 5.5 Core ML：frozen_prefix rollout10

- `openpi/artifacts/rollout10_debug_frozen.mlpackage`
- `openpi/artifacts/rollout10_debug_frozen.json`

输入：

- `x_init`

输出：

- `x_out`

metadata 中记录：

- `export_target=rollout`
- `rollout_steps=10`

## 6. 运行时修复

为了在本机把实验链路打通，顺手修复了两个问题：

### 6.1 MPS 不支持 float64

修复文件：

- `openpi/src/openpi/models_pytorch/pi0_pytorch.py`

问题：

- `create_sinusoidal_pos_embedding()` 在 MPS 上仍尝试使用 `float64`

结果：

- MPS benchmark 可以正常进入 `suffix_step`

### 6.2 Core ML 不接受 traced 图中的 bfloat16 常量

修复位置：

- `openpi/scripts/export_suffix_step_coreml.py`

策略：

- 导出前显式把模型和 example inputs 切到 `float32`

结果：

- Core ML `.mlpackage` 成功导出

## 7. 数值验证

### 7.1 flat_inputs 单步 Core ML 校验

验证脚本：

- `openpi/scripts/validate_suffix_step_coreml.py`

结果：

```text
torch_shape=[1, 50, 32]
coreml_shape=[1, 50, 32]
max_abs_diff=4.20227528
mean_abs_diff=1.17664230
rms_diff=1.45320117
```

结论：

- 输出 shape 对齐
- 数值不精确一致
- 当前可以视为“部署链路打通”，不是最终高保真版本

### 7.2 frozen_prefix 单步 Core ML 校验

结果：

```text
torch_shape=[1, 50, 32]
coreml_shape=[1, 50, 32]
max_abs_diff=5.84904766
mean_abs_diff=1.19872069
rms_diff=1.51697934
```

结论：

- 冻结 prefix 没有额外引入数量级更差的偏差
- 偏差量级与 flat_inputs 版接近

## 8. 单步 benchmark 结果

实验配置：

- `config=debug`
- `prefix_mode=text_only`
- `random-init`

### 8.1 PyTorch CPU

```text
prefix_ms=8.331
suffix_ms_per_iter=9.726
unroll_ms_per_run=37.535
num_flow_steps=3
```

### 8.2 PyTorch MPS

```text
prefix_ms=540.210
suffix_ms_per_iter=26.707
unroll_ms_per_run=510.735
num_flow_steps=3
```

结论：

- 在这个最小 synthetic case 上，MPS 明显慢于 CPU
- 说明单步 suffix_step 并不能自动从 Apple GPU 获益

### 8.3 Core ML frozen_prefix 单步

对 `suffix_step_debug_frozen.mlpackage`：

```text
cpu_only     0.480 ms/iter
cpu_and_gpu  3.141 ms/iter
cpu_and_ne   0.495 ms/iter
all          0.470 ms/iter
```

结论：

- 单步图太小
- `CPU_AND_NE` 与 `CPU_ONLY` 基本无差别
- `CPU_AND_GPU` 最慢

## 9. rollout benchmark 结果

### 9.1 rollout5

模型：

- `rollout5_debug_frozen.mlpackage`

结果：

```text
cpu_only     1.969 ms/iter
cpu_and_gpu  7.886 ms/iter
cpu_and_ne   1.111 ms/iter
all          1.168 ms/iter
```

### 9.2 rollout10

模型：

- `rollout10_debug_frozen.mlpackage`

结果：

```text
cpu_only     4.844 ms/iter
cpu_and_gpu 13.152 ms/iter
cpu_and_ne   1.936 ms/iter
all          1.975 ms/iter
```

## 10. 阶段性结论

### 10.1 与 `DRAFT.md` 的一致性

本阶段实验支持了 `DRAFT.md` 的核心工程判断：

- 单步热点值得先被 isolate。
- 单步是否有价值，不足以直接决定最终部署路径。
- 需要继续看 `5-step / 10-step` unroll 后的图。

### 10.2 本机观测到的关键现象

1. 单步 `suffix_step`

- `PyTorch MPS` 不占优
- `Core ML CPU_AND_NE` 也没有明显拉开 `CPU_ONLY`

2. `5-step / 10-step` rollout

- `CPU_AND_NE` 开始明显优于 `CPU_ONLY`
- `rollout10` 时约快 `2.5x`

3. `CPU_AND_GPU`

- 几乎始终最慢

### 10.3 当前最值得继续的方向

不是：

- 继续优化单步 MPS
- 继续盯着 `suffix_step` 单步的 Apple GPU 表现

而是：

- `frozen_prefix + rollout5`
- `frozen_prefix + rollout10`

这才是目前最接近“ANE 真正可能介入的位置”的形态。

## 11. 局限性

本阶段结果仍是原型级，不应被过度解读。

主要局限：

- 使用的是 `debug` 配置
- 使用的是 `random-init`
- 多数 benchmark 使用 `prefix_mode=text_only`
- 不是实际 `pi05_droid` 或真实 checkpoint
- Core ML 与 PyTorch 仍存在可见数值偏差
- 没有直接证明某个算子一定落到 ANE，只能从 `CPU_AND_NE / ALL` 的 runtime 行为推断

## 12. 建议的下一阶段

建议优先级如下：

1. 接真实 PyTorch checkpoint

- 导出真实 `frozen_prefix + rollout5/10` 包

2. 做 rollout 数值校验

- 不只校验单步
- 直接比较 `rollout5/10` 的最终 `x_out`

3. 缩小输入面与常量面

- 尽可能把与具体 episode 固定的 prefix 信息全部冻结
- 继续逼近纯 `x_init -> x_out` 图

4. 判断是否值得继续 ANE 深化

- 如果真实 checkpoint 下 `CPU_AND_NE / ALL` 仍优于 `CPU_ONLY`
- 再继续做更接近生产的图和真实任务验证

## 13. 产物清单

核心代码：

- `openpi/src/openpi/models/pi0.py`
- `openpi/src/openpi/models_pytorch/pi0_pytorch.py`
- `openpi/src/openpi/models_pytorch/suffix_step_export.py`
- `openpi/scripts/benchmark_suffix_step.py`
- `openpi/scripts/export_suffix_step_coreml.py`
- `openpi/scripts/validate_suffix_step_coreml.py`
- `openpi/scripts/benchmark_suffix_step_coreml.py`

核心产物：

- `openpi/artifacts/suffix_step_debug.ts`
- `openpi/artifacts/suffix_step_debug.mlpackage`
- `openpi/artifacts/suffix_step_debug_frozen.mlpackage`
- `openpi/artifacts/rollout5_debug_frozen.mlpackage`
- `openpi/artifacts/rollout10_debug_frozen.mlpackage`


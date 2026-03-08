# Apple GPU 基线现状

日期：2026-03-07

## 目标

给当前 `rollout8 + aloha_obs + frozen prefix` 的 ANE 结论补一个最小 Apple GPU 对照。

## 当前能确认的事

### 1. `MLX` 运行时已接通，并且已有最小原生 `rollout8` surrogate prototype

当前环境里已经安装并验证了：

- `mlx`
- `mlx-metal`
- `mlx-lm`

最小探针结果：

- `default_device = Device(gpu, 0)`
- `shape = [1, 50, 32]`
- `steps = 8`
- `benchmark_ms_per_iter = 0.034663`

对应产物：

- `mlx_env_probe.json`

这说明：

- 这台机器上的原生 `MLX` 运行时已经可用
- 仓库里仍然没有现成的“完整 `openpi -> MLX` 原生 rollout 实现”

新增第一版原型：

- `benchmark_mlx_rollout8_surrogate.py`

原型配置：

- real `pi0_base_pytorch_bf16`
- real `aloha_obs`
- `rollout_steps = 8`
- 原生 `MLX` compiled kernel 只负责固定 rollout 内核

结果：

- `load_sec = 192.266`
- `prefix_sec = 74.010`
- `first_sec = 0.092`
- `benchmark_ms_per_iter = 0.358`

对应产物：

- `mlx_rollout8_surrogate.json`
- `mlx_rollout8_surrogate.md`

这一步说明：

- `MLX` 不再只是“环境已装好”
- 仓库里已经有一个最小原生 `MLX rollout8` 内核原型

但需要明确：

- 这个原型是 surrogate，不是完整 `openpi` suffix/transformer 实现
- 因此它只能证明 `MLX` 侧的内核表达与执行路径可行
- 不能直接拿它和当前 Core ML/ANE 数字做等价性能结论

### 1.1 `MLX` 原型已经推进到更接近真实 suffix 的 `suffixlite` 版本

新增原型：

- `benchmark_mlx_rollout8_suffixlite.py`

这版相比第一版 surrogate，保留了更多真实 `openpi` suffix 路径：

- real `state_proj`
- real `action_in_proj`
- real timestep sinusoidal embedding
- real `action_time_mlp_in`
- real `action_time_mlp_out`
- real `action_out_proj`

当前仍然被 surrogate 替换的部分：

- transformer attention/core
- real prefix KV attention interaction

结果：

- `load_sec = 189.293`
- `prefix_sec = 70.601`
- `first_sec = 1.720`
- `benchmark_ms_per_iter = 0.609`
- `output_shape = [1, 50, 32]`

对应产物：

- `mlx_rollout8_suffixlite.json`
- `mlx_rollout8_suffixlite.md`

这一步的意义比第一版更强：

- `MLX` 不仅能跑一个 generic rollout loop
- 现在已经能承接真实 suffix 侧的大部分投影与时间嵌入计算
- 当前最缺的已经更明确地缩小到 transformer attention/core 本身

### 1.2 `MLX` 原型已进一步推进到 `blocklite`

新增原型：

- `benchmark_mlx_rollout8_blocklite.py`

这版相比 `suffixlite`，进一步加入：

- one real `Gemma` expert block with actual weights
  - input RMSNorm
  - self-attention projections
  - RoPE
  - causal suffix-side attention
  - output projection
  - post-attention RMSNorm
  - MLP

当前仍然缺失：

- real prefix KV cache interaction
- multi-layer expert stack

结果：

- `load_sec = 184.694`
- `prefix_sec = 68.501`
- `first_sec = 1.735`
- `benchmark_ms_per_iter = 2.315`
- `output_shape = [1, 50, 32]`

对应产物：

- `mlx_rollout8_blocklite.json`
- `mlx_rollout8_blocklite.md`

这一步把当前 `MLX` 路线的状态进一步收紧成：

- 已经不是 generic loop
- 也不只是 suffix-side projections
- 现在已经包含了一层真实 transformer block

因此，`MLX` 这条线当前真正未解决的核心，已经更明确缩小到：

- real prefix KV interaction
- whether to stack more real blocks or solve prefix interaction first

### 1.3 `MLX` 原型已进一步推进到 `prefixkvlite`

新增原型：

- `benchmark_mlx_rollout8_prefixkvlite.py`

这版相比 `blocklite`，进一步加入：

- real first-layer prefix key cache
- real first-layer prefix value cache
- suffix queries attending over `prefix KV + causal suffix KV`

结果：

- `load_sec = 292.709`
- `prefix_sec = 66.852`
- `first_sec = 0.589`
- `benchmark_ms_per_iter = 2.957`
- `prefix_len = 816`
- `total_kv_len = 867`

对应产物：

- `mlx_rollout8_prefixkvlite.json`
- `mlx_rollout8_prefixkvlite.md`

这一步的重要性在于：

- `MLX` 这条线已经不再只是 suffix-only prototype
- 它现在已经包含了真实第一层 prefix KV interaction
- 因此当前未解决的问题，已经收缩到：
  - multi-layer block stacking
  - multi-layer cache propagation

因此，这一轮真正可直接对齐到当前 Core ML 结果的 Apple GPU 对照，仍然主要是：

- `PyTorch + MPS`

### 2. 同形态直接 `PyTorch/MPS` 路径在真实 prefix 上会 OOM

尝试：

- `compare_rollout_depths.py`
- `device = mps`
- `observation = aloha_sim_row000000.npz`
- `prefix_mode = observation`
- `rollout_steps = 8`

结果：

- 模型加载可完成
- 但在 `prepare_prefix()` 阶段 OOM
- 报错点在 Gemma attention / rotary embedding

这说明：

- 在这台机器上，真实多模态 prefix 的同形态 `PyTorch/MPS` 路径并不稳妥
- 至少当前不能把它当成一个可直接复用的完整 Apple GPU baseline

### 3. 如果把 prefix 固定在 CPU，只比较 warm rollout kernel，`MPS` 仍然明显慢于当前 ANE warm path

新增脚本：

- `benchmark_rollout_kernel_split_device.py`

#### `cpu -> mps`

结果：

- `load_sec = 361.054`
- `prefix_sec = 119.402`
- `move_sec = 132.164`
- `first_sec = 2.360`
- `benchmark_ms_per_iter = 1407.851`

产物：

- `rollout8_kernel_cpu_to_mps.json`

#### `cpu -> cpu`

结果：

- `load_sec = 190.731`
- `prefix_sec = 77.066`
- `move_sec = 0.088`
- `first_sec = 9.795`
- `benchmark_ms_per_iter = 1902.282`

产物：

- `rollout8_kernel_cpu_to_cpu.json`

#### 当前对比

同样是 `rollout8`：

- `CPU_ONLY` Core ML warm path：`457.132 ms/iter`
- `CPU_AND_NE` Core ML warm path：`166.175 ms/iter`
- `PyTorch MPS` split-device warm kernel：`1407.851 ms/iter`
- `PyTorch CPU` split-device warm kernel：`1902.282 ms/iter`

## 当前判断

1. 这台机器上，当前已验证的 Apple GPU 路径并没有逼近 ANE warm path。
2. `PyTorch/MPS` 在真实 prefix 的直接路径上会 OOM。
3. 即使退化成“CPU 准备 prefix，只比较 frozen rollout kernel”，`MPS` 也明显慢于当前 ANE Core ML warm path。

## 边界

这还不是最终的 `MLX / Metal` 结论。

原因现在更准确地说是：

- 虽然 `MLX` 运行时已接通，且已有最小 surrogate prototype
- 但还没有原生 `openpi -> MLX` 的真实 suffix/rollout 实现
- 当前对照是 `PyTorch/MPS`
- 所以它只能说明“当前已接通、可直接对齐的 Apple GPU 路径没有优于 ANE”，不能说明“所有 Metal/MLX 路径都不如 ANE”

## 现阶段最稳的说法

在当前机器、当前真实 observation prefix、当前已接通的公开路径里：

- `ANE Core ML warm path` 仍然是已验证性能最强的固定 rollout 内核方案
- `PyTorch/MPS` 还没有给出足够有竞争力的同形态对照

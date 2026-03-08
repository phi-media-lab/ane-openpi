# MLX Prefix Emitter V1

日期：2026-03-07

## 1. 目标

把下一阶段的 `MLX prefix` 目标从笼统的“继续推进 MLX”收紧成一个明确交付：

> 让 MLX 直接产出 Bridge V1 所需的三项前缀产物。  

这三项是：

1. `state_workaround`
2. `key_cache_packed`
3. `value_cache_packed`

`x_init` 不属于 prefix emitter 的职责。

## 2. 为什么这比继续堆 suffix prototype 更重要

当前 `MLX` 线已经证明：

- 真实 suffix embedding 可做
- 一层真实 block 可做
- 第一层真实 prefix KV interaction 可做

但主线 Bridge V1 现在已经有一个更具体的系统边界：

- `CPU/MLX prefix`
- `ANE rollout8`

在这个边界下，真正缺的不是更多 suffix-side math。
真正缺的是：

- multi-layer prefix cache emitter

## 3. Emitter V1 输出契约

### 输出 1: `state_workaround`

- shape: `[1, 32]`
- dtype: `float16`

### 输出 2: `key_cache_packed`

- shape: `[18, 1, 1, 816, 256]`
- dtype: `float16`

### 输出 3: `value_cache_packed`

- shape: `[18, 1, 1, 816, 256]`
- dtype: `float16`

## 4. 当前与目标之间的差距

当前 `prefixkvlite` 只覆盖：

- 第一层 prefix key cache
- 第一层 prefix value cache

Emitter V1 要求：

- 全 18 层 key cache
- 全 18 层 value cache

因此当前差距不是“会不会接 prefix KV”。
而是：

- 能不能从 one-layer prefix KV prototype，推进到 full 18-layer packed KV output

## 5. 新增骨架探针

脚本：

- `openpi/scripts/probe_mlx_prefix_emitter_v1.py`

它不做真正的 prefix 生成。
它做的是更具体的事情：

- 读取 Bridge V1 feed
- 在 MLX 里 materialize：
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- 通过一个 compiled MLX kernel 直接发出这三个输出

这意味着：

- 我们现在已经有了一个明确的 MLX emitter output contract
- 之后的真实实现只需要把“输出内容的来源”替换成真正的 MLX prefix 计算

## 6. 当前骨架结果

对应产物：

- `openpi/artifacts/quality/mlx_prefix_emitter_v1_probe.json`

当前结果说明：

- MLX 侧可以稳定承接并发出：
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- 所以下一阶段真正的难点不在输出边界
- 而在如何生成这些多层缓存

进一步的 host-bridge 原型已完成：

- 脚本：
  - `openpi/scripts/benchmark_mlx_prefix_emitter_v1_hostbridge.py`
- 结果：
  - `openpi/artifacts/quality/mlx_prefix_emitter_v1_hostbridge.json`

关键数字：

- `load_sec = 181.991309`
- `prefix_sec = 65.204440`
- `materialize_sec = 0.017663`
- `first_sec = 0.044436`
- `benchmark_ms_per_iter = 0.122900`

这说明：

- 在真实 observation + 真实 `prepare_prefix()` 产出的完整 18 层前缀缓存上
- MLX 侧已经可以稳定承接并发出 Bridge V1 的 3 个核心输出
- 当前剩余问题更明确地收缩为：
  - 不是“MLX 会不会发出这些张量”
  - 而是“这些张量能不能由 MLX 自己生成，而不是由 PyTorch `prepare_prefix()` 先生成”

## 7. 下一步如果继续

最短路径应是：

1. 保持 Bridge V1 输出契约不变
2. 从当前 `prefixkvlite` 出发
3. 不再优先扩更多 suffix-side block
4. 改为把 prefix-side 计算扩展到多层
5. 目标是输出：
   - full `key_cache_packed`
   - full `value_cache_packed`

## 8. 一句话

`MLX prefix` 的下一阶段目标已经很明确：

> 不再证明“MLX 能跑多少 suffix”，而是证明“MLX 能不能发出完整 18 层 Bridge V1 prefix cache”。  

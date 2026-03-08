# MLX Prefix to Bridge V1

日期：2026-03-07

## 1. 目标

定义 `MLX prefix` 若要接入当前主线，需要直接产出哪些张量，以及当前离这个目标还差什么。

这里的目标不是“完整 `openpi -> MLX`”。
目标是更具体的一件事：

> `MLX` 是否能接住 Bridge V1 的前缀侧责任，并把结果交给 `ANE rollout8`。

## 2. Bridge V1 需要的动态张量

当前 Bridge V1 的动态输入是：

1. `x_init`
- shape: `[1, 50, 32]`

2. `state_workaround`
- shape: `[1, 32]`

3. `key_cache_packed`
- shape: `[18, 1, 1, 816, 256]`

4. `value_cache_packed`
- shape: `[18, 1, 1, 816, 256]`

静态辅助量不再从 prefix 侧动态传递：

- `prefix_pad_masks`
- `prefix_offsets`

这两个已经被 Bridge V1 固定在模型内部。

## 3. 当前 MLX 路线已经覆盖了什么

### 已覆盖

当前 `prefixkvlite` 已经覆盖：

- 真实 `state` 路径
- 真实第一层 prefix key cache
- 真实第一层 prefix value cache
- suffix query 对 `prefix KV + causal suffix KV` 的交互

对应原型：

- `openpi/scripts/benchmark_mlx_rollout8_prefixkvlite.py`

### 未覆盖

Bridge V1 真正要求的是：

- 全 `18` 层 packed key cache
- 全 `18` 层 packed value cache

而当前 `prefixkvlite` 只接了：

- 第 `0` 层 real prefix KV

所以当前差距很明确：

1. 不是 `state` 张量
2. 不是 suffix embedding
3. 不是第一层 prefix KV
4. 而是：
   - 多层 prefix cache 生成
   - 多层 packed KV 输出

## 4. 这意味着什么

`MLX prefix` 当前已经证明两件事：

1. 它不是概念空壳
2. 它已经跨过了“第一层 prefix KV interaction”这个关键结构门槛

但当前还不能说：

- `MLX prefix` 已经能直接替换 `prepare_prefix()`

因为 Bridge V1 真正需要的是完整 multi-layer prefix cache，而不是第一层示意版。

## 5. 当前最小可执行判断

如果下一阶段要继续推进 `MLX prefix`，最合理的最小目标不是：

- 继续堆更多 suffix-side block

而是：

- 让 MLX 直接产出 Bridge V1 所需的：
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`

`x_init` 不必绑定在 prefix 里。
它可以继续由 runtime 单独生成。

因此，严格说，`MLX prefix` 的核心交付应是：

1. `state_workaround`
2. `key_cache_packed`
3. `value_cache_packed`

## 6. 当前边界探针

新增脚本：

- `openpi/scripts/probe_mlx_bridge_v1.py`

这个脚本做的事很有限，但很具体：

- 读取 Bridge V1 feed NPZ
- 把 Bridge V1 的动态张量 materialize 到 MLX
- 通过一个 compiled MLX kernel 让这四个张量一起过边界

它不证明 MLX 已能生成这些张量。
它证明的是：

- MLX 侧现在可以直接接住这组张量边界
- 我们已经知道下一阶段真正要让 MLX 产出的对象是什么

已验证结果：

- `openpi/artifacts/quality/mlx_bridge_v1_probe.json`
- 关键数字：
  - `materialize_sec = 0.002247`
  - `first_sec = 0.374636`
  - `benchmark_ms_per_iter = 0.051604`
  - `total_feed_bytes = 15043776`

当前这说明：

- Bridge V1 的动态张量边界大约是 `15.04MB`
- 对 MLX 来说，这不是一个明显失控的边界体量
- 因此下一阶段的重点确实应放在“如何生成这些张量”，而不是“这些张量能不能被 MLX 接住”

进一步的 emitter 骨架也已落盘：

- 文档：
  - `MLX_PREFIX_EMITTER_V1.md`
- 脚本：
  - `openpi/scripts/probe_mlx_prefix_emitter_v1.py`
- 结果：
  - `openpi/artifacts/quality/mlx_prefix_emitter_v1_probe.json`

这说明下一阶段的 MLX 目标已经可以从“prefix 相关原型”收紧成：

- 发出 `state_workaround`
- 发出 `key_cache_packed`
- 发出 `value_cache_packed`

## 7. 下一阶段如果继续 MLX prefix

最短路径应是：

1. 不再继续扩 suffix-side surrogate
2. 直接做 “MLX multi-layer prefix cache emitter”
3. 输出对齐 Bridge V1：
   - `state_workaround`
   - `key_cache_packed`
   - `value_cache_packed`

## 8. 一句话

当前 `MLX` 离主线 Bridge V1 的差距，已经不是“会不会做 prefix KV”。

而是：

> 能不能把第一层 prefix KV 的原型，推进成完整 18 层 packed KV emitter。  

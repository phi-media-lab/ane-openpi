# MLX Prefix Cache Generation Design

日期：2026-03-07

## 1. 目标

把 `MLX prefix` 的下一阶段目标收敛成一个明确实现对象：

> 用 MLX 直接替代 `PI0Pytorch.prepare_prefix()` 的缓存生成职责，输出 Bridge V1 所需的完整多层 prefix cache。

当前不做的事：

- 不继续扩 suffix-side surrogate
- 不把 `MLX` 直接扩成完整 `openpi` 端到端推理
- 不在单步 `suffix_step` 内做 `MLX + ANE` 细粒度混跑

## 2. 当前已知

### 2.1 Bridge V1 已经固定

动态输入：

- `x_init`
- `state_workaround`
- `key_cache_packed`
- `value_cache_packed`

静态辅助量：

- `prefix_pad_masks`
- `prefix_offsets`

对应文档：

- `HYBRID_BRIDGE_INTERFACE_V1.md`
- `HYBRID_ARCHITECTURE_MLX_ANE.md`

### 2.2 ANE 侧已可用

当前机器上，`ANE/Core ML` 的可用基线仍是：

- `rollout8 + aloha_obs + CPU_AND_NE warm compiled path`

因此 `MLX` 侧的正确职责不是再证明 rollout，而是前移到 prefix cache generation。

### 2.3 MLX 侧边界已经回答清楚

当前已经完成：

- Bridge V1 dynamic boundary probe
- Bridge V1 emitter skeleton probe
- Bridge V1 emitter host-bridge validation

这意味着：

- `MLX` 能接住 Bridge V1 的动态边界
- `MLX` 能发出 Bridge V1 需要的 3 个 prefix 产物
- 当前未完成的唯一核心问题，是这些产物能否由 `MLX` 自己生成

相关文档：

- `MLX_PREFIX_BRIDGE_V1.md`
- `MLX_PREFIX_EMITTER_V1.md`

## 3. 真正要替代的 PyTorch 逻辑

`MLX prefix cache generation` 的 source-of-truth 是：

- `openpi/src/openpi/models_pytorch/pi0_pytorch.py`
  - `embed_prefix()`
  - `prepare_prefix()`
- `openpi/src/openpi/models_pytorch/gemma_pytorch.py`
  - `PaliGemmaWithExpertModel.forward()` 的 prefix-only 分支

从系统视角，`prepare_prefix()` 做了 4 件事：

1. 生成 prefix token embeddings
   - 图像 token
   - 语言 token
2. 生成 prefix attention mask
3. 生成 prefix position ids
4. 通过 `paligemma.language_model` 跑完整 prefix-only forward，并导出所有层的 KV cache

Bridge V1 最终只需要其中一部分输出：

- `state_workaround`
- `key_cache_packed`
- `value_cache_packed`

而：

- `prefix_pad_masks`
- `prefix_offsets`

当前已经被证明更适合静态化/缓存，不必成为 MLX emitter 的动态输出。

## 4. 目标输出契约

Emitter V2 目标输出：

1. `state_workaround`
   - shape: `[1, 32]`
   - dtype: `float16`

2. `key_cache_packed`
   - shape: `[18, 1, 1, prefix_len, 256]`
   - 当前真实 `aloha_obs` 下 `prefix_len = 816`
   - dtype: `float16`

3. `value_cache_packed`
   - shape: `[18, 1, 1, prefix_len, 256]`
   - 当前真实 `aloha_obs` 下 `prefix_len = 816`
   - dtype: `float16`

说明：

- 第一维 `18` 是 prefix cache layer 维
- 动态 batch 目前仍按 `1` 处理
- `prefix_len` 来自 prefix tokenization 结果，本阶段按固定 `aloha_obs` 场景处理

## 5. 实现分层

### Phase 0: Contract Inspection

目标：

- 把真实 prefix cache contract 从“口头已知”变成可复查 artifact

交付：

- `openpi/scripts/inspect_prefix_cache_contract.py`
- `openpi/artifacts/quality/prefix_cache_contract_pi0_base_aloha_obs.json`

这一步只做检查，不做 MLX 新实现。

### Phase 1: Prefix Embedding Emitter

目标：

- 用 MLX 复现 `embed_prefix()` 的输出结构

范围：

- 语言 token embedding
- 图像 embedding path 的接口占位
- prefix pad masks
- prefix offsets

说明：

- 如果图像塔在 MLX 上短期不可行，可先允许 host-side image embeddings 作为临时输入
- 但这个临时输入不应改变最终 emitter 的目标输出契约

### Phase 2: Single-Layer Prefix KV Generation

目标：

- 在 MLX 上复现一层真实 prefix-only attention block 的 KV 生成

范围：

- input RMSNorm
- q/k/v projections
- RoPE
- prefix self-attention
- post-attention RMSNorm
- MLP
- layer output -> next layer hidden states
- 导出该层的 K/V cache

这一阶段的成功标准不是速度，而是：

- 与 PyTorch 第一层 cache shape/dtype 对齐
- 数值量级合理

当前状态：

- 已完成 layer0 prototype
- 结果见：
  - `openpi/scripts/benchmark_mlx_prefix_layer0_kv.py`
  - `openpi/artifacts/quality/mlx_prefix_layer0_kv.json`
  - `openpi/artifacts/quality/mlx_prefix_layer0_kv.md`
- 当前 layer0 K/V 误差已收敛到数值噪声级别：
  - key `max_abs_diff = 1.097e-05`
  - value `max_abs_diff = 1.001e-05`

这说明：

- 当前基础算子语义问题已经基本解决
- 下一阶段重点应转到多层 hidden-state propagation，而不是继续校正 layer0 算子

### Phase 3: Multi-Layer Cache Propagation

目标：

- 把 single-layer prefix KV generation 扩成完整 18 层 prefix cache emitter

范围：

- 层间 hidden state 传递
- 逐层生成并堆叠 `key_cache_packed` / `value_cache_packed`
- 保持与 Bridge V1 输出契约一致

这一步是 `MLX prefix` 真正的门槛。

当前状态：

- 前两层 correctness prototype 已完成
- 结果见：
  - `openpi/scripts/benchmark_mlx_prefix_two_layer_cache.py`
  - `openpi/artifacts/quality/mlx_prefix_two_layer_cache.json`
  - `openpi/artifacts/quality/mlx_prefix_two_layer_cache.md`
- layer1 cache 误差仍保持在数值噪声级别：
  - key `max_abs_diff = 1.621e-05`
  - value `max_abs_diff = 7.41e-06`

这说明：

- 当前剩余问题已经不再是前两层内的算子语义
- 下一阶段可以直接转向 full 18-layer hidden-state propagation

### Phase 4: Bridge Integration

目标：

- 让 MLX emitter 的真实输出直接喂给 Bridge V1 driver

成功标准：

- 不再依赖 PyTorch `prepare_prefix()` 生成 KV
- 保持 `ANE rollout8` predict 路径不变

当前状态：

- full 18-layer cache propagation prototype 已完成
- 结果见：
  - `openpi/scripts/benchmark_mlx_prefix_full_cache.py`
  - `openpi/artifacts/quality/mlx_prefix_full_cache.json`
  - `openpi/artifacts/quality/mlx_prefix_full_cache.md`
- 当前 packed KV 已与 PyTorch 参考输出对齐：
  - key `avg_max_abs_diff = 2.793e-05`
  - value `avg_max_abs_diff = 4.619e-05`
  - 最深层仍未出现失控误差放大

这说明：

- prefix cache generation 的语义正确性问题已经基本关闭
- 下一阶段应直接转到 `MLX prefix emitter -> Bridge V1 runtime driver` 集成

## 6. 当前推荐实现策略

推荐按下面顺序推进：

1. 先做 contract inspection
2. 再做 single-layer prefix KV generation
3. 再做 multi-layer cache propagation
4. 最后再接 bridge integration

不推荐的顺序：

- 继续堆 suffix-side prototype
- 先做完整 MLX 端到端 openpi
- 先追 batch/generalized dynamic prefix length

原因很简单：

- 当前系统决策已经收敛到 `MLX prefix -> ANE rollout8`
- 所以最值钱的新增证据是“MLX 能不能自己产出完整 18 层 packed KV”

## 7. 最小可接受结果

这一阶段即使没有完成 full MLX prefix，也至少应交付：

1. 一份真实 layer-wise prefix cache contract artifact
2. 一份 single-layer prefix KV generation 的 MLX 原型
3. 一份 go / no-go 判断：
   - 是否值得继续做 full 18-layer cache emitter

## 8. 退出条件

以下任一条件成立，就不继续默认投入：

1. single-layer prefix KV generation 复杂度明显超出当前 MLX 路线价值
2. 图像 embedding path 不能被合理隔离，导致 MLX prefix 无法形成清晰分工
3. full 18-layer cache propagation 的实现成本明显高于当前项目收益

## 9. 一句话

下一阶段 `MLX` 的目标已经不是“再证明它能跑多少片段”，而是：

> 证明它能否替代 PyTorch `prepare_prefix()`，直接产出 Bridge V1 所需的完整 18 层 packed KV cache。

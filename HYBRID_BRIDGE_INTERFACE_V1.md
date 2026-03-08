# Hybrid Bridge Interface V1

日期：2026-03-07

## 1. 目的

把当前已验证的混合桥接路径收敛成一个正式接口：

- prefix 侧：`CPU` 或未来的 `MLX`
- rollout 侧：`ANE/Core ML rollout8`

目标不是描述所有实验变体，而是定义当前最合理、最接近系统落地的 bridge 形态。

## 2. 结论

当前推荐的 bridge 口径是：

- 动态输入：
  - `x_init`
  - `state`
  - `key_cache_packed`
  - `value_cache_packed`
- 静态辅助量：
  - `prefix_pad_masks`
  - `prefix_offsets`

对应实验命名：

- `packed_inputs_const_aux`

## 3. 为什么是这条接口

当前实验已经给出三层结论：

1. 原始 flat dynamic 接口
- 输入约 `40` 个
- `CPU_AND_NE` compiled path 落到 `main/multiprocedure/...`

2. packed dynamic 接口
- 输入收敛到 `6` 个
- `CPU_AND_NE` load 可完成
- 但仍落到 `main/multiprocedure/...`

3. packed + const auxiliaries 接口
- 输入进一步收敛到 `4` 个
- `CPU_AND_NE` compiled path 回到 `main/main_ane/...`
- actual-feed predict 稳定

因此，当前最强结构结论是：

- 动态 `KV/state` 本身不是主问题
- 主问题是 runtime prefix-preparation auxiliaries
- 尤其是：
  - mask 构造
  - position-id / offsets 准备

## 4. Interface V1

### 4.1 动态输入

1. `x_init`
- shape: `[1, 50, 32]`
- 含义：rollout 初始噪声

2. `state_workaround`
- shape: `[1, 32]`
- 含义：当前 suffix embedding 侧需要的状态输入
- 说明：Core ML 当前会把 `state` 重命名为 `state_workaround`

3. `key_cache_packed`
- shape: `[18, 1, 1, 816, 256]`
- 含义：18 层 prefix key cache 打包后的张量

4. `value_cache_packed`
- shape: `[18, 1, 1, 816, 256]`
- 含义：18 层 prefix value cache 打包后的张量

### 4.2 静态辅助量

1. `prefix_pad_masks`
- shape: `[1, 816]`
- 处理方式：冻结到模型内部

2. `prefix_offsets`
- shape: `[1, 1]`
- 处理方式：冻结到模型内部

### 4.3 输出

1. `v_t`
- shape: `[1, 50, 32]`
- 含义：rollout8 输出动作张量

## 5. 缓存策略

### 5.1 必须动态的内容

下列内容属于 observation-specific runtime 数据，必须按请求生成：

- `state`
- `key_cache_packed`
- `value_cache_packed`
- `x_init`

### 5.2 应缓存或静态化的内容

下列内容不应继续作为 runtime handoff 的动态输入：

- `prefix_pad_masks`
- `prefix_offsets`

理由：

- 它们会引入 runtime prefix-preparation shell
- 当前证据表明这层壳会把图推向 `multiprocedure`

### 5.3 推荐缓存单元

推荐把 prefix 侧产物缓存成两层：

1. prefix runtime cache
- `state`
- `key_cache_packed`
- `value_cache_packed`

2. model-side frozen auxiliaries
- `prefix_pad_masks`
- `prefix_offsets`

## 6. 当前已验证结果

对应产物：

- model:
  - `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.mlpackage`
- feed:
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed.npz`
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_v1.npz`
- runtime:
  - `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_runtime_cpu_and_ne.json`

关键数字：

- `CPU_AND_NE compiled load_sec = 82.776251`
- `actual-feed first_predict_sec = 0.201833`
- `actual-feed benchmark_ms_per_iter = 169.200056`

这组结果已经说明：

- Interface V1 不只是 load 可通过
- 它在实际 predict 上也稳定
- steady-state 已接近 frozen `rollout8 + CPU_AND_NE` 基线

配套脚本：

- `openpi/scripts/build_rollout_feed_artifact.py`
  - 已支持 `--feed-binding packed_const_aux`
  - 可直接生成 Bridge V1 feed artifact
- `openpi/scripts/run_hybrid_bridge_v1.py`
  - 已支持：
    - 直接从 observation 构建 Bridge V1 feed
    - 或复用已存在的 Bridge V1 feed NPZ
  - 并直接调用 `CompiledMLModel(..., CPU_AND_NE)` 预测

已验证 driver 结果：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_driver_cpu_and_ne.json`
- 关键数字：
  - `runtime_load_sec = 84.832482`
  - `first_predict_sec = 0.212957`
  - `benchmark_ms_per_iter = 161.814208`

已验证 runtime `prepare_prefix` 结果：

- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_bridge_v1_driver_runtime_cpu_and_ne.json`
- 关键数字：
  - `load_sec = 179.003036`
  - `prefix_sec = 52.871945`
  - `runtime_load_sec = 80.497612`
  - `first_predict_sec = 0.221671`
  - `benchmark_ms_per_iter = 180.889139`

说明：

- Bridge V1 不仅支持“预先生成 feed 再预测”
- 也已经支持单脚本：
  - `prepare_prefix`
  - 构建 Bridge V1 feed
  - `CompiledMLModel(..., CPU_AND_NE)` 预测

## 7. 当前工程建议

下一阶段默认按 Interface V1 推进：

1. prefix side
- 继续由 `CPU` 实现
- 或未来替换成 `MLX`

2. rollout side
- 继续由 `ANE/Core ML rollout8` 承接

3. bridge side
- 使用 `packed_const_aux` 口径
- 不再把 `mask/offsets` 当动态输入传递

## 8. 不建议的接口

### 8.1 flat dynamic

不建议继续使用：

- `x_init`
- `prefix_pad_masks`
- `prefix_offsets`
- `state`
- `key_cache_0..17`
- `value_cache_0..17`

原因：

- 输入面过大
- runtime prefix-preparation shell 过重
- 当前更容易落到 `multiprocedure`

### 8.2 packed dynamic without frozen auxiliaries

也不建议作为默认 bridge：

- `x_init`
- `prefix_pad_masks`
- `prefix_offsets`
- `state`
- `key_cache_packed`
- `value_cache_packed`

原因：

- 虽然比 flat dynamic 好
- 但仍会落到 `multiprocedure`

## 9. 一句话

当前正式 bridge 应定义为：

> 动态传 `state + packed KV + x_init`，静态化 `mask + offsets`，让 rollout8 继续走 `main_ane` 路径。  

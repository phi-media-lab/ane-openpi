# MLX Active Vision Compile Blocker

日期：2026-03-08

## 范围

对象：

- `base_0_rgb` active image stream
- `SigLIP vision tower + projector`
- `MLX` compile 路线

相关脚本：

- `openpi/scripts/benchmark_mlx_embed_image_active_stream.py`
- `openpi/scripts/probe_mlx_embed_image_compile.py`

## 已确认事实

1. eager 路径已经可以正确复现完整 active vision path
   - 结果见：
   - `openpi/artifacts/quality/mlx_embed_image_active_stream.json`

2. full-function `mx.compile(...)` 当前失败
   - 典型错误：
   - `Attempting to eval an array during function transformations like compile or vmap is not allowed.`

3. 进一步拆成 compile probe 后，问题仍然落在 `MLX/Python` 运行时层
   - probe 运行期间出现：
   - `XXX lineno: 182, opcode: 149`
   - `XXX lineno: 186, opcode: 149`
   - 子进程异常退出，未写出稳定 JSON

## 当前判断

这不是 active vision 数学语义问题。

已经被关闭的问题：

- active image stream 的 `MLX` 语义正确性
- final `image_features [1, 256, 2048]` 与 PyTorch 的对齐

当前未关闭的问题是：

- `mlx.compile` 在这条 vision path 上的运行时稳定性

因此，当前阶段不应继续把时间花在：

- 反复重跑 full-tower compile
- 试图用更多 probe 去逼近同一个 opcode/runtime 崩溃

## 工程建议

当前更合理的处理方式是：

1. 把 active vision path 先视为 `MLX eager-correct`
2. 不把 `mlx.compile` 作为当前阶段继续推进的默认主线
3. 若后续要继续做性能优化，应先考虑：
   - 更小的可编译分段
   - `MLX` / Python 版本兼容性问题
   - 或直接比较 eager 路线是否已经足够满足架构目标

## 一句话

active image stream 的 `MLX` 迁移当前卡的不是模型，而是 `mlx.compile` 运行时本身；这应被视为单独的性能优化 blocker，而不是主线语义 blocker。

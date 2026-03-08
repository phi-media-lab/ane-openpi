这份新报告把结论往前推了一步，但它推进的不是“ANE 已经赢了”，而是：对 openpi 的真实 `pi0_base` 权重，`frozen_prefix + rollout5` 这个固定 flow 子图，已经从 `debug` 原型升级成了“真实可运行、可导出、可测到明显加速”的候选路径。上一阶段在 `debug` 原型里，`rollout5/10` 的 `cpu_and_ne` 相对 `cpu_only` 已经有约 `1.8x / 2.5x` 提升；这一次在真实权重下，`rollout5` 变成了 `177.5ms (cpu_only)` 对 `61.7ms (cpu_and_ne)`，约 `2.9x`，而且数值偏差也明显更小。

如果用一句话更新当前判断，那就是：ANE 对 openpi 的价值，已经不再只是“理论上也许适合深图”，而是“对真实 base 权重下、前缀已准备好的固定 rollout 子图，已经出现了实测加速潜力”。这进一步坐实了前面的工程判断：真正值得投的不是单步 `suffix_step`，而是把 prefix 冻结后，把 `5/10` 个 flow Euler steps 合成一个更深、更静态的 rollout 图。

但这份报告同时也把一个更尖锐的问题暴露出来：当前拖垮端到端的，仍然不是 rollout 本体，而是加载和 prefix。真实权重结果是 `load_sec=160.031`、`prefix_sec=22.509`、`torch_rollout_sec=1.076`。也就是说，在“模型已经加载好”的 warm 路径里，prefix 仍然比 rollout 大一个数量级以上；在冷启动路径里，`load_sec` 甚至比 prefix 更大。所以这次实验强烈支持“ANE 适合做 rollout 加速器”，但并没有证明“ANE 已经解决了 openpi 的端到端实时推理”。如果把 rollout 从 `1.076s` 换成 `61.7ms`，在当前单次 warm call、且不复用 prefix context 的前提下，整次 warm 调用只会从大约 `23.59s` 降到 `22.57s`，端到端改进仍然有限。

这也是为什么现在更适合把 ANE 的价值拆成两层看。

第一层，是子图级价值显著增强。现在不仅速度有提升，数值保真也从 `debug` 阶段的“明显不可信”降到了“可以继续推进”的范围。上一阶段单步 Core ML 校验的 `mean_abs_diff` 还在 `~1.18–1.20`；这一次真实 `rollout5` 的最终输出比较里，`cpu_and_ne` 的 `mean_abs_diff` 是 `0.00412`，`rms_diff` 是 `0.00615`。这还不等于任务级行为已经验证，但至少说明：这条 `frozen_prefix + rollout5` 的 Core ML / ANE 路线，已经不像之前那样有明显数值失真风险。

第二层，是端到端价值仍然受制于 prefix 路径。现在的真实 rollout 包虽然已经不是玩具图：`.mlpackage` 大约 `603MB`，真实权重是 `gemma_2b + gemma_300m` 这套 base 组合，而且有 `18` 层；但它仍然是 `text_only` prefix，metadata 里 `prefix_pad_masks_shape=[1,48]`，每层 KV cache 也是 `[1,1,48,256]`。这说明当前测到的是一个只有 `48` 个 prefix token 的小上下文，不是真实多相机 observation prefix。只要 prefix 还没换成真实图像/多模态输入，现在这条 ANE 结果就仍然只能说明：对“小前缀、已冻结”的 rollout 子图，ANE 很有希望；对真实视觉前缀下的完整 openpi 推理，还没有证据。

所以，这份新报告其实把前面的观点做了一个更重要的收缩：

不是“ANE 可能整体加速 openpi”。

而是更精确地说：ANE 现在已经对一个非常具体的目标显示出潜力，也就是 `prepare_prefix()` 之外的、固定步数的 flow rollout 内核。

这个更新有三层意义。

第一，它让 `rollout sidecar` 这个系统架构更可信了。也就是：prefix 继续放在 CPU / GPU / MLX 或别的后端上，先得到 prefix context；然后把 `x_init -> x_out` 这段 `5/10` 步的固定 rollout 图交给 Core ML / ANE。之前这只是工程想象；现在至少在真实 `pi0_base` 权重、`M1 Air / 16GB` 的机器上，它已经有了一组像样的速度和数值结果。

第二，它进一步证明“单步 `suffix_step` 不是 ANE 的最佳价值单元”。之前 `debug` 阶段已经看到单步 `suffix_step` 上 `cpu_and_ne` 和 `cpu_only` 基本没差；要到 `rollout5/10` 才开始拉开差距。新报告虽然没有重新测真实单步 Core ML，但真实 `rollout5` 的结果和上一阶段的趋势完全同向，所以现在可以更有把握地说：ANE 喜欢的是“多步合成后的深静态图”，不是“每一步单独 dispatch 的小图”。

第三，它还没有推翻“桌面上 MLX / Metal 可能更快”的那条质疑。因为这份报告仍然没有给出 MLX / Metal 的同形态 baseline。当前能确认的是：在这台 `M1 Air` 上，`cpu_and_ne` 明显优于 `cpu_only`；但这不等于它已经优于一个认真优化过的 MLX GPU 实现。也就是说，它已经证明“ANE 不是没用”，但还没有证明“ANE 是最优后端”。

从应用场景上看，这份结果最支持的是两类场景。

第一类是异步 `chunked` 控制。因为这次导出的是真实 `pi0_base` 的 `rollout5` 子图，输出仍然是 `[1, 50, 32]` 的动作 chunk；如果系统允许“prefix 低频更新、rollout 高频重用”，那 `61.7ms` 这种量级已经开始落进“可以作为 chunk 级后台推理”的区域。它离 `OmniXtreme` 那种 `10ms` 级端到端强实时还差很远，但作为一个后台 rollout 内核已经不算离谱。

第二类是并发候选 / 评估 sidecar。因为这条子图已经被压成了一个 `603MB` 的 Core ML 包，不再需要每次都把 `6.5GB` 的 PyTorch `bf16` checkpoint 整体拉起来。换句话说，就算 ANE 最终不适合端到端控制，它也越来越像一个可以长期驻留、用来跑固定 rollout 内核的“专用加速器”。这和之前说的“ANE 更像 sidecar，而不是全栈主执行器”是吻合的，只不过现在这个判断有了真实权重支持。

如果把总体结论压成四句更直接的话，就是：

1. 对“openpi 全栈搬上 ANE”，我仍然低信心。因为 prefix 仍是当前 warm 路径的最大瓶颈，而且现在还只是 `text_only`。

2. 对“真实权重下的 rollout 子图交给 ANE”，我已经从低信心升到中高信心。因为速度和数值两边都出现了真实证据。

3. 当前最大的工程机会，不是继续打磨单步，而是继续沿着 `frozen_prefix + rolloutN` 往下走。尤其是 `rollout10`，它会告诉你更深图是否继续放大 ANE 优势，还是开始撞到别的瓶颈。

4. 当前最大的科学问题，不是“ANE 能不能算”，而是“真实 observation prefix 一旦接进来，这个优势还剩多少”。这是下一阶段真正决定路线价值的实验。

所以，结合这份新报告，我会把 ANE 的定位从之前的“可能有一点局部潜力”，上调到：对 openpi 的真实 base 权重，ANE 已经显示出做“固定 rollout 内核加速器”的现实价值；但它的价值目前仍然是条件性的，前提是 prefix 已准备好、且系统允许把 rollout 当成一个独立 sidecar 子图来跑。

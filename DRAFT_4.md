这份新报告最重要的，不是把天花板抬高，而是把天花板具体化了：在这台 M1 Air / 16GB 机器上，当前“已验证可用”的 ANE 子图上限，不再泛泛地说成“rollout 越深越好”，而是明确收敛到 rollout8 + aloha_obs 的 CPU_AND_NE warm compiled path。rollout5/6/8 + aloha_obs 都已经证明了三件事：首轮 compiled load 能完成、warm reuse 后可稳定加载、warm 推理时 CPU_AND_NE 稳定快于 CPU_ONLY；而 rollout10 + aloha_obs 的 CPU_AND_NE 首轮 compiled load 还没有在合理时间内跑通，所以现在不能把 rollout10 写进“本机已验证能力”。这一步其实非常关键，因为它把我们之前“对 rollout10 持保留”的态度，正式落成了一个机器相关的、可操作的工程边界。 ￼

结合前两批报告一起看，趋势现在已经很清楚了。最早的 debug 原型里，单步 suffix_step 基本看不到 NE 价值，而 rollout5/10 才开始明显优于 CPU_ONLY；后来在真实 pi0_base 权重、但仍是 text_only frozen prefix 的条件下，rollout5 已经能做到 61.7ms vs 177.5ms，大约 2.9× 提升。现在再往前走一步，prefix 不再只是 text-only，而是推进到更真实的 aloha_obs frozen prefix 后，ANE 优势依然存在，但“可稳定跑通的深度上限”在这台机器上收缩到了 8 步。这说明之前那条主判断是对的：ANE 的价值单位不是单步 suffix，也不是 openpi 全栈，而是“冻结 prefix 后的固定 rollout 深静态图”；只是现在我们终于知道，这个“深图”在 M1/16GB 上的现实边界大概到哪里。 ￼ ￼ ￼

从 warm 推理本身看，这份报告其实是偏乐观的。rollout5/6/8 + aloha_obs 的 warm latency 分别是 119.959ms / 126.615ms / 166.175ms，对应 CPU_ONLY 的 263.537ms / 281.742ms / 457.132ms，也就是大约 2.20× / 2.23× / 2.75× 的提升。更有意思的是，如果按“每个 flow step”的平均成本粗算，ANE 反而随着 rollout 变深变得更划算：rollout5 约 24.0ms/step，rollout6 约 21.1ms/step，rollout8 约 20.8ms/step。这和我们一直在说的那条经验法则方向一致：ANE 不喜欢碎小步，喜欢更深、更静态、更少外部交互的图。换句话说，这份报告不是在告诉我们“8 比 5 更神奇”，而是在告诉我们“至少在 8 以内，按每 step 的 warm steady-state 粗看，更深的 rollout 图仍在改善 ANE 侧的工程利用率”。 ￼ ￼

但从首轮 compiled load看，这份报告又是偏保守的，甚至可以说把真实难点暴露得更清楚了。CPU_AND_NE 的首轮 compiled load 从 rollout5 的 63.566s，涨到 rollout6 的 79.526s，再到 rollout8 的 101.889s；rollout10 则还没在合理时间内完成。也就是说，当前的瓶颈已经很明确：不是 ANE 跑不动 warm inference，而是图一旦继续加深，首轮编译/加载成本会迅速膨胀，并在这台机器上碰到 cliff。这会把 ANE 的角色限定得非常清楚：它更像一个常驻、预编译、反复复用的 rollout kernel，而不是你临时 export 一个图、临时跑一次就划算的后端。按“CPU_AND_NE 相对 CPU_ONLY 多出来的首轮 load 成本 / warm steady-state 单次节省”粗算，回本大概要复用 200–300 次 warm 调用；其中 rollout8 大约在 229 次左右。这个数字可以用来表达量级，但不应当被理解成稳定不变的普遍门槛。 ￼

这会直接修正我们前面对 ANE 价值的说法。现在我会把它说成：

第一，对“openpi 全链路搬上 ANE”仍然低信心。 这份新报告自己也明确说了，不应把它解读成“ANE 已经解决 openpi 全链路”，也不应解读成“ANE 已经优于所有 Apple GPU / MLX 路径”。它证明的是一个更窄、更硬的命题：当前公开 Core ML 路径下，rollout8 已经是一个可运行、可复用、且相对 CPU_ONLY 有明确推理收益的 ANE 子图基线。  ￼

第二，对“ANE 作为 rollout sidecar”的信心明显上升。 不是单步，不是动态 prefix，不是全栈，而是 frozen_prefix + rolloutN 这种固定 flow 子图。之前真实权重 rollout5 已经证明了这条路可导出、可运行、数值偏差也能压到比较小；这次 aloha_obs 又证明它不是只在 text-only toy case 里成立。 ￼ ￼

第三，对“rollout 越深越好”的乐观要收回来。 当前最稳妥的表述不是 rollout10，也不是“继续往上就行”，而是：在这台机器上，rollout8 warm path 是当前安全的工程基线。 这和我们之前那种“可以一路推到更深图”的讨论相比，是一次必要的收缩。 ￼

把它放回你前面关心的“延迟极限”和“吞吐最大化”两个场景里看，结论也更清楚了。

对延迟极限来说，这个结果仍然不支持把 ANE 当作“每个 20ms 控制 tick 都要同步依赖”的主推理器。rollout8 的 166ms warm latency，离 OmniXtreme 那种 10ms 级端到端还有很大距离。但如果你把它放进 VLASH 那类 chunked / asynchronous 结构里，它就开始有意义了：因为 openpi 的输出本来就是 action chunk，之前真实 checkpoint 报告里 action_horizon 仍是 50，所以这个 rollout kernel 更像“后台生成下一段 chunk”的部件，而不是“卡在当前控制 tick 上的硬同步部件”。也就是说，它更像一个异步 rollout 内核，而不是强实时 controller。  ￼ ￼

对吞吐最大化来说，这份报告反而是利好。因为 compile cliff 一旦被摊平，warm path 的速度优势是真实存在的；而吞吐场景本来就最适合“编一次、跑很多次”。所以在多候选 rollout、批量 candidate evaluation、或者长期驻留的 rollout service 这类工作负载上，ANE 的价值比在“单次端到端最短 latency”场景里更大。只是这里也要把预期放实：当前报告证明的是单个已编译 kernel 的可复用，并没有证明“多 kernel / 多候选 / 多 in-flight 同时排队后还能稳定扩展到队列满载”。我们之前关于 127 in-flight 的想象，现在仍然属于系统层假说，还不是这份实验直接验证过的东西。 ￼

还有一点我觉得现在可以更明确地说：当前看到的上限，更像 public Core ML 路线下的 compile/load cliff，而不是 warm inference cliff。这很重要。因为它意味着下一步优化方向，不该只盯着“算子还能不能再快”，而要盯着“为什么 rollout10 在这台机器上 compile 不动”。一个很合理的怀疑是：当前导出链路因为 Core ML 不接受 traced 图里的 bf16 常量，被迫走了 float32 导出，而真实 pi0_base 权重本身又是 bf16；这会放大 package 和 compile 压力。这个点在前两批报告里已经出现过，但现在还只是推测，不是被这份新报告直接证明的事实。 ￼ ￼

所以，结合这一批新结果，我会把总判断更新成一句尽量不夸张的话：

ANE 对 openpi 的价值，现在已经可以明确落到“预编译、warm-reused、固定 5–8 步 rollout 内核”这个层级上；它不是全链路解法，也还不是这台机器上的绝对最快后端，但它已经从‘局部可能有用’升级成了‘在明确边界内，确实有工程价值’。  ￼

接下来最值钱的实验只剩三个。先做 rollout8 vs rollout10 的任务质量比较，看看 8 步是不是已经足够；再补一个 MLX / Metal 同形态 baseline，避免把 CPU_AND_NE > CPU_ONLY 误读成“ANE 全局最优”；最后在 rollout10 compile 时记录 memory pressure / swap / compile 日志，把“这到底是统一内存限制、图规模限制，还是编译器问题”区分开。这样下一轮讨论就不会再停留在“有潜力没潜力”，而能直接进入“这条路线值不值得继续投工程时间”。

结合这几份报告，我会把结论收紧成一句话：

**ANE 对 openpi 的价值，已经从“概念上可能有用”，升级成了“在明确边界内、对真实权重和真实 observation 前缀都已显示工程价值”；但这个价值目前仍然严格局限在 `frozen_prefix + 固定 rollout 内核`，而不是 openpi 全链路。当前这台 M1 Air / 16GB 机器上，已验证可用的上限就是 `rollout8 + aloha_obs` 的 `CPU_AND_NE` warm compiled path。**  

这几批实验串起来，路线已经很清楚了。最早的 debug 阶段证明了：**在当前这台机器和当前公开 Core ML 路径下，单步 `suffix_step` 没有显示出足够独立价值**，因为 `CPU_AND_NE` 和 `CPU_ONLY` 在单步上几乎没差；但一旦把 5/10 个 Euler steps 合成更深的 `rollout` 图，ANE 才开始明显拉开差距。那时 `rollout10` 在 debug 图上已经能做到约 `1.936 ms` 对 `4.844 ms`，说明“深静态图”才是 ANE 的价值单位。

接着，真实 `pi0_base` 权重把这条判断从 toy 原型推进到了真实模型。`frozen_prefix + rollout5` 在真实权重下，`CPU_AND_NE` 是 `61.699 ms/iter`，而 `CPU_ONLY` 是 `177.479 ms/iter`，接近 **2.9×**；同时数值偏差还更小。这说明 ANE 的收益不是只存在于 random-init/debug 小图里，而是已经出现在真实 18 层、`gemma_2b + gemma_300m` 组合的 rollout 子图上。

最新这一批真正把边界画清了。真实 `aloha_obs` 前缀已经接通，prefix 不再是 48-token 的 text-only 小原型，而是 `prefix_len=816`、每层 KV cache 为 `[1, 1, 816, 256]` 的真实视觉规模；在这个条件下，`rollout5/6/8 + aloha_obs` 都已经证明了三件事：首轮 `CPU_AND_NE` compiled load 能完成、warm reuse 后能稳定跑、而且 warm latency 稳定优于 `CPU_ONLY`。对应的 warm latency 分别是：

* `rollout5`: `119.959 ms` vs `263.537 ms`
* `rollout6`: `126.615 ms` vs `281.742 ms`
* `rollout8`: `166.175 ms` vs `457.132 ms`

也就是大约 **2.20× / 2.23× / 2.75×** 的提升。

更重要的是，**`rollout8` 现在已经不只是“能跑的最深图”，还是当前最合理的性能-质量折中点**。离线 batch4 质量对比里，相对 `rollout10` 的平均 `mean_abs_diff`，`rollout5` 是 `0.013056`，`rollout6` 是 `0.008810`，而 `rollout8` 已经降到 `0.003241`。这意味着把 `rollout8` 选成当前默认 ANE 基线，不只是因为它在这台机器上能跑通，更因为它已经明显比 `rollout5/6` 更接近 `rollout10` 的行为。

所以现在最该更新的不是“ANE 能不能加速”，而是**ANE 到底在加速 openpi 的哪一部分**。答案已经很具体了：
它在加速的是 **`prepare_prefix()` 之后、`x_init -> x_out` 这一段固定步数的 flow rollout 内核**。
它**没有**解决的仍然是：

* 全链路 prefix 计算
* 首轮 load / compile 成本
* 更深 rollout（当前至少到 `rollout10 + aloha_obs`）的 `CPU_AND_NE` load cliff
* 与完整 MLX / Metal 实现的同形态最终对标。  

尤其是 `rollout10` 的最新诊断，实际上把一个常见误解纠正掉了：**当前瓶颈更像 ANE backend-specific 的 load/compile latency cliff，而不是简单的 OOM 或“统一内存不够”。** 证据有两层：一层是压力采样里，`rollout10 + aloha_obs` 的 `cpu_and_ne load_sec = 96.383`，但 `peak_rss_kb = 1125712`，反而比 `cpu_only` 的 `5742480` 小很多；另一层是隔离缓存实验里，空缓存环境下 `cpu_and_ne` 在 `MLModel(...) load` 之前 90 秒内都没完成，而 `cpu_only` 可以在约 55 秒内完成。再往系统路径里追，`cpu_and_ne` 已经明确进入了 `main_ane/ane_mil_model` 这条分支，而不是 generic Core ML 路径。 

这点对我们之前关于统一内存的讨论也有直接修正：**现在还不能把 `rollout10` 的 cliff 简单归因成“16GB 统一内存不够”**。更准确的表述是：在这台机器上，当前已观察到的是 **ANE 相关 load/compile 路径的系统级 cliff**，而不是已经被证明的 hard OOM cliff。

再说 MLX。最新进展里，MLX 已经不再是“理论备选”了：它已经推进到 `prefixkvlite` 原型，包含了真实 suffix embedding、一层真实 Gemma block、以及第一层真实 prefix KV interaction，`benchmark_ms_per_iter = 2.957`，`prefix_len = 816`，`total_kv_len = 867`。这很重要，因为它说明 **Apple GPU 路线不是死路**；并且在当前已接通的 Apple GPU 路线里，真正值得认真并行推进的是 MLX，而不是 PyTorch/MPS——后者在真实 prefix 直接路径上会 OOM，即便退化成 frozen rollout kernel，warm 也要 `1407.851 ms/iter`，远慢于当前 Core ML 的 `CPU_AND_NE` warm path。 

但同样要克制：**现在还不能用这组 MLX 数字去宣布 “MLX > ANE”**。因为当前 MLX 只推进到了第一层 prefix KV interaction，还没有形成和 `rollout8` 等价的多层 expert stack + 多层 cache propagation 实现；而当前 ANE 的 `166.175 ms` 是完整 `rollout8 + aloha_obs` warm path。两者不是同形态对比。最新报告最有价值的地方，不是给出谁赢谁输，而是把未来最合理的系统架构逼出来了：
**`MLX/CPU prefix + ANE rollout8` 的粗粒度混合架构，现在已经从“概念上有趣”变成“工程上值得认真考虑”，但 runtime handoff 成本和端到端收益还需要单独验证。** 

如果把这些结果放回我们前面讨论的两个场景里，结论也更稳定了。

对于**延迟极限 / 单站点强实时**，我仍然不会把 ANE 当成当前机器上的主控制器。`rollout8` warm 仍然要 `166.175 ms`，这和 “每 20ms 一个控制 tick” 不是一个量级；所以它更适合 **chunked / asynchronous** 的工作方式，而不是同步 per-tick 推理。

但对于**吞吐最大化 / sidecar 内核 / 候选并发评估**，ANE 的位置已经清楚了：
它适合做 **预编译、warm-reused、长期常驻** 的 rollout kernel。因为只要能把首轮 compile 成本摊平，warm path 的收益是真实存在的。按当前这台机器、当前 `rollout8` 口径下的首轮 load 增量和 warm latency 节省粗算，额外编译成本大概需要 **229 次** warm 调用后才会摊平；这意味着它不适合“一次性临时调用”，但很适合做长期驻留服务。

所以，结合目前所有报告，我会把最终判断压成四句：

**第一，ANE 路线已经被“局部坐实”了。**
不是全链路，但 `frozen_prefix + rollout5/6/8` 已经在真实权重和真实 observation 下显示出稳定收益。 

**第二，当前机器上的已验证上限就是 `rollout8 + aloha_obs` 的 `CPU_AND_NE` warm path。**
不要再把 `rollout10` 写成已验证能力。

**第三，MLX 已经从“备胎”升级成“必须认真并行推进的路线”。**
不是因为它已经赢了，而是因为它已经跨过了真实 suffix + 第一层 prefix KV interaction 的门槛。

**第四，最值得继续投工程时间的，不是单步 suffix，也不是 ANE all-in，而是：**

1. 把 `rollout8` 当成当前 production-like ANE 基线继续做任务级验证；
2. 单独攻 `rollout10 cpu_and_ne` 的 load/compile cliff；
3. 补全可与 `rollout8` 同形态对标的 MLX 多层实现；
4. 认真评估 `MLX/CPU prefix + ANE rollout8` 的混合架构。  

现在这条线最准确的定位，不是“ANE 能不能加速 openpi”，而是：

**ANE 已经被证明可以作为 openpi 的一个“固定 rollout 内核加速器”；而 MLX 已经被证明可以作为真实 prefix / GPU 路线的候选承接者。接下来的问题不再是可不可行，而是这两者怎么分工最划算。**

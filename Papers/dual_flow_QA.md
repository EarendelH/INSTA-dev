# Dual-Flow Guided Gate Sizing 项目 Q&A 文档

## 目录

- [一、基础概念](#一基础概念)
  - [Q1: 什么是时序图（Timing DAG）？](#q1-什么是时序图timing-dag)
  - [Q2: 什么是 delay、arrival time、required time、slack？](#q2-什么是-delayarrival-timerequired-timeslack)
  - [Q3: 什么是 Gate Sizing？](#q3-什么是-gate-sizing)
  - [Q4: 什么是 Buffer Insertion？](#q4-什么是-buffer-insertion)
- [二、核心理论](#二核心理论)
  - [Q5: 什么是 Dual-Flow（μ）？](#q5-什么是-dual-flowmu)
  - [Q6: 流守恒方程是什么？在项目中有什么用？](#q6-流守恒方程是什么在项目中有什么用)
  - [Q7: 什么是节点压力 ω？它和 slack 的对应关系是什么？](#q7-什么是节点压力-omega它和-slack-的对应关系是什么)
  - [Q8: μ = dT/dd 是如何求得的？是精确的还是近似的？](#q8-mu--dtdd-是如何求得的是精确的还是近似的)
  - [Q9: 解 LP 对偶问题的复杂度如何？](#q9-解-lp-对偶问题的复杂度如何)
- [三、Dual-Flow vs Criticality](#三dual-flow-vs-criticality)
  - [Q10: Dual-Flow 和 Criticality 的本质区别是什么？](#q10-dual-flow-和-criticality-的本质区别是什么)
  - [Q11: 什么是"假 critical"？为什么 Dual-Flow 能识别它？](#q11-什么是假-critical为什么-dual-flow-能识别它)
  - [Q12: 什么是 Shared Bottleneck？为什么 Criticality 看不到？](#q12-什么是-shared-bottleneck为什么-criticality-看不到)
- [四、优化中的使用](#四优化中的使用)
  - [Q13: ω 在优化过程中具体怎么用？](#q13-omega-在优化过程中具体怎么用)
  - [Q14: 与 Fusion 论文的关系：Dual-Flow 如何嵌入联合优化框架？](#q14-与-fusion-论文的关系dual-flow-如何嵌入联合优化框架)
  - [Q15: 用 μ 替换 dTNS/dd 是否让优化目标更直接？](#q15-用-mu-替换-dtnsd-是否让优化目标更直接)
- [五、实现与工程](#五实现与工程)
  - [Q16: 流守恒方程在代码中指导哪些部分？](#q16-流守恒方程在代码中指导哪些部分)
  - [Q17: 能否用 CUDA Kernel 加速 Dual-Flow 的求解？](#q17-能否用-cuda-kernel-加速-dual-flow-的求解)
- [六、提案总览](#六提案总览)
  - [Q18: 整个提案的全局总结](#q18-整个提案的全局总结)

---

## 一、基础概念

### Q1: 什么是时序图（Timing DAG）？

一个数字电路可以抽象成一个有向无环图（DAG）。每个节点是一个 gate（逻辑门），每条边是信号传播路径。信号从 source（输入端口或寄存器输出）出发，经过若干 gate，到达 sink（输出端口或寄存器输入）。

```
输入 --> Gate A --> Gate B --> Gate C --> 输出
```

信号经过每个 gate 需要时间，这就是 delay。

---

### Q2: 什么是 delay、arrival time、required time、slack？

**Delay**：信号经过一个 gate 或一段 wire 所需的时间。

**Arrival time**：信号从 source 出发，实际到达某节点的时间。沿路径逐级累加 delay。

**Required time**：信号最晚必须到达某节点的时间。对 sink 来说就是时钟周期 T。

**Slack = Required - Arrival**：
- slack > 0：有余量，安全
- slack = 0：刚好卡在边界，是 critical path
- slack < 0：来不及，有 timing violation

**例子**：

```
S --> A --> B --> T (sink)
delay: 2ps  3ps  2ps

T = 8ps (时钟周期)
Arrival at T = 2+3+2 = 7ps
Slack = 8 - 7 = 1ps (安全)
```

---

### Q3: 什么是 Gate Sizing？

每个逻辑门在 cell library 里有多个尺寸可选，比如 INV_X1、INV_X2、INV_X4。

**尺寸越大 --> 驱动能力越强 --> delay 越小**（代价是面积和功耗更大）。

```
换大门前:  A --[delay=5ps]--> B
换大门后:  A --[delay=3ps]--> B  (A 从 X1 换成 X4)
```

Gate sizing 就是：**选择性地把某些门换成更大的版本，减少 delay**。

核心问题：预算有限（面积/功耗约束），**应该优先 upsize 哪些 gate？**

---

### Q4: 什么是 Buffer Insertion？

信号在导线上传播时，线越长 delay 越大（RC delay，和长度的平方成正比）。

Buffer 是一个信号放大器/中继器。在长线中间插一个 buffer，把一段长线变成两段短线，**总 delay 反而更小**。

```
插buffer前:  A ----很长的线 delay=10ps----> B
插buffer后:  A --3ps--> BUF --3ps--> B   (总delay=6ps)
```

核心问题：插 buffer 有面积/功耗代价，**应该在哪里插？**

Gate sizing 和 buffer insertion 的共同本质：**花面积/功耗的代价，换取 delay 的减少。预算有限，核心是优先级排序。**

---

## 二、核心理论

### Q5: 什么是 Dual-Flow（μ）？

对时序图 DAG 上每条 arc 的约束 $t_j - t_i \ge d_{ij}$ 引入 Lagrange 乘子 $\mu_{ij}$，由 KKT 条件可得流守恒方程——μ 在 timing DAG 上形成一个守恒流场。

最优 μ 的物理意义：

$$\mu^*_{ij} = \frac{\partial T}{\partial d_{ij}}$$

即：**如果把 arc (i,j) 的 delay 减少 1ps，时钟周期 T 能改善多少。**

这是提案的核心对象——用 μ 替代传统的 criticality/slack 来指导优化决策。

---

### Q6: 流守恒方程是什么？在项目中有什么用？

**方程**：

$$\sum_{k:(k,i)\in E}\mu_{ki} = \sum_{j:(i,j)\in E}\mu_{ij} + \nu_i \cdot \mathbf{1}[i \in V_{\text{sink}}]$$

即：进入节点 i 的总流量 = 离开节点 i 的总流量 + 在汇点被吸收的流量。

**在项目中的三层用途**：

| 层次 | 用途 | 具体形式 |
|------|------|---------|
| 理论层 | 证明 μ 是全局一致的"流"，不是任意标量 | μ 不会凭空产生或消失 |
| 计算层 (Route A) | 作为 LP 的等式约束 | LP 约束矩阵的每一行 |
| 计算层 (Route B) | 作为近似 μ 的投影修正条件 | 反向遍历时逐节点检查 in_flow = out_flow |
| 应用层 | 保证 ω（节点压力）的物理意义 | 因为 μ 满足守恒，ω 才是真实的压力密度 |

**Criticality 不满足流守恒**——它是每个 arc 独立计算的标量，没有全局一致性。这是 dual-flow 和 criticality 的根本区别。

---

### Q7: 什么是节点压力 ω？它和 slack 的对应关系是什么？

**定义**：

$$\omega_i = \sum_{(k,i)\in E}\mu_{ki} + \sum_{(i,j)\in E}\mu_{ij}$$

即经过节点 i 的总 timing 压力通量。

**与 slack 的关系——互补松弛条件**：

$$\mu_{ij} \cdot \text{slack}_{ij} = 0$$

- slack > 0 --> μ = 0 --> 对 ω 无贡献
- slack = 0 --> μ >= 0，可能大于零
- μ > 0 --> 必然 slack = 0

**四种典型情况**：

| 情况 | slack | μ | ω | 含义 |
|------|-------|---|---|------|
| 非 critical | > 0 | = 0 | 低 | 不是瓶颈 |
| 真 critical，单路径 | = 0 | 小正值 | 中 | 瓶颈，但只有少量路径经过 |
| 真 critical，多路径汇聚 | = 0 | 大正值 | **高** | shared bottleneck，多条 critical path 汇聚 |
| **假 critical** | = 0 | 约等于 0 | **低** | slack=0 但改善它对 T 没帮助 |

**核心区别**：
- **slack 是二值门槛**（=0 或 >0），告诉你"这里有没有问题"
- **ω 是连续强度**，告诉你"这里的问题有多严重、改善它的全局收益有多大"

**例子**：

```
        S (source)
        |
        A  (shared prefix)
       / \
      B    C
      |    |
      T1   T2
```

所有 arc 的 slack = 0（无法区分），但：
- 改善 S-->A 1ps: Path 1 和 Path 2 **同时变快** --> T 改善 --> μ_{S->A} = 1
- 改善 A-->B 1ps: 只有 Path 1 变快，Path 2 不变 --> T 不变 --> μ_{A->B} = 0

ω(S) 和 ω(A) 高，ω(B) 和 ω(C) 低。**Slack 完全看不到这个差异。**

---

### Q8: μ = dT/dd 是如何求得的？是精确的还是近似的？

**关键点：μ = dT/dd 不是通过求导算出来的，而是通过对偶理论间接得到的。**

**为什么不能直接求导？**

T = max(所有路径的delay)。max 函数在多条路径并列时不可微（左导数和右导数不同）。而多条 critical path 并列恰好是 timing 优化中最常见的情况。

**三种计算方式**：

| 方式 | 本质 | 精确性 | 满足流守恒 | 计算成本 |
|------|------|--------|-----------|---------|
| 可微 STA 反传（Fusion等论文） | 对 softmax(T) 链式求导 | **近似**（softmax 近似 max） | 不满足 | 低 |
| Route A（LP 对偶） | 解 LP 对偶问题，由强对偶定理保证 μ* = dT/dd | **精确** | **满足**（是约束） | 中 |
| Route B（Bootstrap） | 从 STA 数据启发式构造 + 流守恒投影 | **近似** | **满足**（投影强制） | 低 |

**直觉对比**：

```
可微STA:   "我用一个光滑曲线去近似max，然后对这个光滑曲线求导"
            --> 得到的是近似曲线的精确梯度，但不是原始问题的精确梯度

Route A:    "我不求导，我解对偶问题，对偶变量就是灵敏度"
            --> 得到的是原始问题的精确灵敏度

Route B:    "我从现有STA数据出发，构造一个满足流守恒的近似灵敏度"
            --> 介于两者之间
```

---

### Q9: 解 LP 对偶问题的复杂度如何？

**LP（线性规划）是多项式时间可解的，不是 NP-C。**

| 问题类型 | 复杂度 | 例子 |
|---------|--------|------|
| LP（线性规划） | P（多项式时间） | 本提案的 Route A |
| ILP（整数线性规划） | NP-C | gate sizing 的离散选择 |
| Gate sizing 原问题 | NP-Hard | 从离散尺寸集合中选最优 |

**关键观察：本提案的 LP 有特殊结构。** 它是 DAG 上的最小费用流问题，在总流量=1 时退化为最长路径问题。

| 方法 | 复杂度 | 实际表现 |
|------|--------|---------|
| 通用 LP solver | O(n^3.5) | 分钟级 |
| 最小费用流专用算法 | O(VE log V) | 秒级 |
| **DAG 上拓扑排序 + 反向分配** | **O(V + E)** | **毫秒级** |

**不需要调用通用 LP solver**，利用 DAG 结构可以用拓扑排序 + 线性扫描在 O(V+E) 内求解，和一次 STA 开销相当。

---

## 三、Dual-Flow vs Criticality

### Q10: Dual-Flow 和 Criticality 的本质区别是什么？

| | Criticality | Dual-Flow |
|---|---|---|
| 语义 | 这条路径有多差 | 改善这条 arc 对 T 的边际贡献 |
| 粒度 | 路径级/net级标量 | Arc级，满足全局流守恒 |
| 能否识别 shared bottleneck | 不能 | 能 |
| 能否识别"假 critical" | 不能 | 能 |
| 全局一致性 | 不满足任何守恒律 | 满足流守恒 |

**Criticality 回答的是"哪个 arc 差"。Dual-flow 回答的是"改善哪个 arc 对 T 的边际贡献最大"。这两个问题的答案在有 shared prefix 和 reconvergence 的电路中是不一样的。**

---

### Q11: 什么是"假 critical"？为什么 Dual-Flow 能识别它？

**假 critical：一条 arc 的 slack = 0，但改善它对 T 没有任何帮助。**

**例子**：

```
S --> A --> B --> T1   (delay = 4+2+2 = 8ps, slack = 0)
X --> Y --> B --> T1   (delay = 3+3+2 = 8ps, slack = 0)
```

Arc S-->A 的 slack = 0，criticality 认为它是 critical。

但改善 S-->A 1ps:
- Path S-->A-->B-->T1: delay = 3+2+2 = 7ps
- Path X-->Y-->B-->T1: 还是 8ps
- T = 8ps，**没变！**

所以 μ_{S->A} = 0。**S-->A 是假 critical**——即使改善了它，另一条路径还是卡住 T。

Dual-flow 通过流守恒自然识别这种情况：流从 T1 反向传播时，两条路径在 B 处汇聚，流量分配给两条路径，S-->A 分到的流量自然变小。

---

### Q12: 什么是 Shared Bottleneck？为什么 Criticality 看不到？

**Shared bottleneck：多条 critical path 共享的瓶颈 arc/node，改善它能同时改善多条路径。**

**例子**：

```
        S
        |
        A  <-- shared prefix，两条critical path都经过
       / \
      B    C
      |    |
      T1   T2
```

Path S-->A-->B-->T1 和 Path S-->A-->C-->T2 的 delay 都是 8ps，slack 都是 0。

**Criticality 视角**：所有 arc 的 criticality = 1.0，无法区分。

**Dual-flow 视角**：
- μ_{S->A} = 1（改善它，两条路径同时变快）
- μ_{A->B} = 0（改善它，只有 Path 1 变快，Path 2 还卡着）

**改善 S-->A 的 ROI 远高于改善 A-->B，但 criticality 完全看不到这个差异。**

类比：城市交通中，多条拥堵路线都经过同一个路口 --> 在这个路口修立交桥，所有路线同时畅通。Criticality 只能告诉你"这些路线都堵了"，dual-flow 告诉你"堵在哪个路口"。

---

## 四、优化中的使用

### Q13: ω 在优化过程中具体怎么用？

ω 在三个优化阶段中分别扮演不同角色：

**场景一：Gate Sizing 目标选择——"先 upsize 谁"**

```python
# 所有slack=0的gate按ω排序，取前budget个upsize
critical_gates.sort(key=lambda g: omega[g.id], reverse=True)
targets = critical_gates[:budget]
for gate in targets:
    gate.size = next_larger_size(gate)
```

效果：同样 upsize 100 个 gate，ω 指导的选择能改善更多条 critical path。

**场景二：Buffer Insertion 位置选择——"在哪插 buffer"**

ω 高的节点是 shared bottleneck，在此处插 buffer 同时改善多条路径，ROI 最高。

```python
# 计算每条net的总压力，按压力排序
net_pressure[net] = sum(omega[pin.node_id] for pin in net.pins)
sorted_nets = sorted(nets, key=lambda n: net_pressure[n], reverse=True)
buffer_targets = sorted_nets[:budget]
```

**场景三：Legalization 位移权重——"谁不能动"**

ω 高的 cell 在 legalization 时尽量少挪，保护 timing 结构。

$$L_{leg} = \sum_i \omega_i \cdot \|x_i^{legal} - x_i^{gp}\|^2$$

ω 大 --> displacement 惩罚重 --> 优化器尽量不挪它。

**完整优化循环**：

```
Step 1: STA --> 得到 slack/delay
Step 2: 计算 μ 和 ω
Step 3: Gate Sizing（用 ω 选目标，ω 大的优先 upsize）
Step 4: Buffer Insertion（用 ω 选位置，ω 大的位置优先插 buffer）
Step 5: 重新跑 STA（sizing 和 buffer 改变了 delay）
Step 6: 检查收敛 --> 未收敛则回到 Step 2
```

ω 是动态更新的：上一轮的 bottleneck 被解决后，新的 bottleneck 会浮现。

---

### Q14: 与 Fusion 论文的关系：Dual-Flow 如何嵌入联合优化框架？

Fusion 论文（公式 3）将 placement (x,y) 和 sizing (s) 统一优化：

$$\min_{x,y,s} \text{WL} + \lambda_1 D + \lambda_2 \text{Leak} + \lambda_3 \text{L1Loss} + t_1 \text{WNS} + t_2 \text{TNS}$$

**Fusion 的问题**：timing 权重 t1、t2 对所有 gate 一视同仁，timing 梯度的分配依赖可微 STA 反传（本质是连续 criticality），有前述的所有问题。

**Dual-flow 的嵌入方式：用 μ 调制 timing 梯度**

不需要改 Fusion 的目标函数结构，只需替换 timing 梯度的权重：

```
原始:  timing_grad[g] = Σ (dd/ds_g) * (dTNS/dd_ij)   <-- 可微STA反传
修改:  timing_grad[g] = Σ (dd/ds_g) * μ_ij            <-- dual-flow权重
```

等价地，可以写成新的目标项：

$$\min_{x,y,s} \text{WL} + \lambda_1 D + \lambda_2 \text{Leak} + \lambda_3 \text{L1Loss} + \sum_{(i,j)\in E} \mu_{ij} \cdot d_{ij}(x,y;s)$$

其中 μ 每隔 K 轮外层更新，内层梯度下降时 μ 作为常数不参与反传。

**代码流程**：

```
for iteration in range(max_iter):
    # Forward: STA + 所有目标计算
    arrivals, slacks = differentiable_STA(x, y, s)
    wl, density, leak, l1 = compute_other_objectives(x, y, s)

    # 每隔K轮更新dual-flow
    if iteration % K == 0:
        mu = compute_dual_flow(timing_dag, slacks)

    # Backward: 用μ加权timing梯度
    for gate_g in all_gates:
        timing_grad = sum(dd_ds[arc] * mu[arc] for arc in gate_g.arcs)
        total_grad = wl_grad + lambda1*den_grad + lambda2*leak_grad + timing_grad

    # Update
    s -= lr_s * grad_s
    x -= lr_x * grad_x
```

**效果对比**：

```
Fusion 原始:
  gate A (shared bottleneck, ω=5):  timing_grad = dTNS/dd = -0.8
  gate B (假critical, ω=0.1):       timing_grad = dTNS/dd = -0.7
  --> 两个gate收到差不多的梯度，优化器平均用力

Dual-flow 版:
  gate A:  timing_grad = μ * dd/ds = 5.0 * dd/ds   <-- 大梯度，强力upsize
  gate B:  timing_grad = μ * dd/ds = 0.1 * dd/ds   <-- 小梯度，几乎不动
  --> 优化器集中火力在真正的bottleneck上
```

**Story**：Fusion 解决了"如何联合优化 x,y,s"（how to optimize），Dual-flow 解决的是"timing 梯度应该分配给谁"（where to optimize）。

---

### Q15: 用 μ 替换 dTNS/dd 是否让优化目标更直接？

**部分正确，但需要修正。**

μ = dT/dd 优化的是 T（时钟周期/WNS），dTNS/dd 优化的是 TNS（所有 violated endpoints 的 slack 之和）。两者优化的目标不同。

**用 μ 替换的真正好处不是"目标更直接"，而是"梯度信号质量更高"**：

| 性质 | dTNS/dd（可微STA反传） | μ（dual-flow） |
|------|----------------------|----------------|
| 流守恒 | 不满足 | 满足 |
| Shared bottleneck 识别 | 弱（各endpoint独立反传再加和） | 强（流自然汇聚） |
| Softmax 近似误差 | 有（τ 参数影响） | 无（不经过 softmax） |
| 假 critical 识别 | 不能 | 能 |

**准确表述**：

> 不是优化目标更直接，而是梯度信号的质量更高——满足流守恒的 μ 比可微 STA 反传的 dTNS/dd 更能反映每条 arc 的真实全局重要性，从而让有限的优化步数产生更大的 timing 改善。

**代理目标视角**：优化 Σ μ·d 是一个 surrogate objective（代理目标）。它不直接等于 T 或 TNS，但每 K 轮更新 μ 后，代理目标会持续追踪真实目标，且梯度方向比 dTNS/dd 更高效。

---

## 五、实现与工程

### Q16: 流守恒方程在代码中指导哪些部分？

**三个具体落点**：

#### 落点 1：Route A——LP 的等式约束

```python
# 每个节点一个等式约束: 入流 = 出流 (+ sink吸收)
for node in timing_dag:
    row = np.zeros(num_vars)
    for pred, arc_id in get_predecessors(node):
        row[arc_id] += 1.0        # 入边
    for succ, arc_id in timing_dag[node]:
        row[arc_id] -= 1.0        # 出边
    if node in sink_nodes:
        row[sink_var_idx] = -1.0  # sink吸收项
    A_eq.append(row)
    b_eq.append(0.0)
```

#### 落点 2：Route B——反向传播修正

```python
# 从sink到source，逐节点修正，强制 in_flow = out_flow
for node in reversed(topo_order):
    out_flow = sum(mu[arc] for arc in outgoing_arcs(node))
    in_flow = sum(mu[arc] for arc in incoming_arcs(node))
    if node not in sink_nodes and in_flow > 0 and out_flow > 0:
        scale = out_flow / in_flow
        for arc in incoming_arcs(node):
            mu[arc] *= scale  # 按比例缩放入边
```

#### 落点 3：节点压力计算

```python
# 因为μ满足流守恒，ω才有"通量"的物理意义
omega[node] = sum(mu[arc] for arc in incoming_arcs(node)) \
            + sum(mu[arc] for arc in outgoing_arcs(node))
```

不满足流守恒的 μ 算出的 ω 没有意义（入流10、出流1，ω=11 是不自洽的虚假数值）。

---

### Q17: 能否用 CUDA Kernel 加速 Dual-Flow 的求解？

**可以，而且结构和 GPU-STA（INSTA）完全一样。**

**为什么可以并行？**

Dual-flow 的计算是按 level 反向传播，同一 level 内的节点互相独立，可以完全并行：

```
Level 0 (sinks):    T1  T2  T3  T4  T5  ... (几千个endpoint)  --> 并行
Level 1:            G1  G2  G3  G4  G5  ... (几万个gate)      --> 并行
...
Level N (sources):  S1  S2  S3  ...                            --> 并行
```

**CUDA Kernel 伪代码**：

```cuda
__global__ void dual_flow_backward_kernel(
    int* node_list,     // 当前level的节点
    float* arc_slack,   // 每条arc的slack
    float* node_flow,   // 节点累积流量
    float* mu,          // 输出: arc dual flow
    float epsilon
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int node = node_list[idx];
    float flow = node_flow[node];
    if (flow < epsilon) return;

    // 数紧入边
    int tight_count = 0;
    for (int arc : incoming_arcs(node))
        if (arc_slack[arc] <= epsilon) tight_count++;

    // 均分流量到紧入边
    if (tight_count > 0) {
        float share = flow / tight_count;
        for (int arc : incoming_arcs(node)) {
            if (arc_slack[arc] <= epsilon) {
                mu[arc] = share;
                atomicAdd(&node_flow[predecessor(arc)], share);
            }
        }
    }
}
```

**与 INSTA 的对比**：

| | INSTA 前向 STA | INSTA 反向 STA | Dual-flow |
|---|---|---|---|
| 方向 | source --> sink | sink --> source | sink --> source |
| 每个 thread 做什么 | 算 arrival time | 算 required time | **分配流量** |
| 同一 level 并行 | 是 | 是 | **是** |
| 需要 atomicAdd | 是 | 是 | **是** |
| 复杂度 | O(V+E) / L 轮 | O(V+E) / L 轮 | **O(V+E) / L 轮** |

**可以直接复用 INSTA 的 level 划分、数据结构和 launch 框架**，只需替换 kernel 内部逻辑。

**性能预估**（参考 INSTA 数据）：

| 设计规模 | STA 耗时 (INSTA) | Dual-flow 预估耗时 |
|---------|-----------------|-------------------|
| 10 万 gate | ~1ms | ~1ms |
| 100 万 gate | ~10ms | ~10ms |
| 1000 万 gate | ~100ms | ~100ms |

**每隔 K=10 轮算一次 dual-flow，额外开销约 10%，完全可接受。**

这是论文的一个强卖点：**精确的对偶变量 + GPU 加速 + 几乎零额外开销**。

---

## 六、提案总览

### Q18: 整个提案的全局总结

**核心思想**：用 STA Lagrangian 对偶变量（dual-flow μ）替代传统的 criticality/slack 作为时序优化的上层指导信号。

**两篇文档的分工**：

| 文档 | 聚焦阶段 | 核心应用 |
|------|---------|---------|
| proposal.md | Placement | net weighting, pair emphasis, legalization |
| gate_sizing.md | Gate Sizing + Buffer Insertion | sizing 目标选择, buffer 位置选择, joint optimization |

**两条实现路径**：

| 路径 | 方法 | 精度 | 工程量 | 建议 |
|------|------|------|--------|------|
| Route B | Bootstrap 近似 + 流守恒投影 | 近似 | 小 | **先做** |
| Route A | LP 对偶 / DAG 上反向分配 | 精确 | 中 | 验证价值后做 |

**实验路线**：

```
Phase 0（决策节点）: 验证 dual-flow 和 criticality 的差异是否显著
  不一致率 > 20% --> 继续
  不一致率 < 10% --> 重新定位

Phase 1: Dual-flow-guided gate sizing vs criticality-guided sizing
Phase 2: Shared bottleneck buffer insertion
Phase 3: Joint sizing + buffering 统一压力场
```

**定位**：

> 不是另一个 timing loss 或 differentiable STA，而是一个基于约束对偶的统一时序压力表示框架，回答"应该优先优化哪里"这个最基本的问题。

**相关论文景观**：

| 论文 | 核心贡献 | 与提案的关系 |
|------|---------|------------|
| Fusion (ICCAD'24) | placement + sizing 联合可微优化 | 提案的 μ 可替换其 timing 梯度权重 |
| DPO Gate Sizing (ISEDA'25) | gradient clipping + calibration | 提案的 sizing 目标选择可叠加在此框架上 |
| INSTA (DAC'25) | 工业级 GPU-STA，0.999 相关性 | 提案的 dual-flow kernel 可复用 INSTA 框架 |
| C3PO (ASP-DAC'26) | 商业级 GPU placer，MGDA 权重平衡 | 提案的 dual-flow weighting 可替换其 arc-based weighting |
| Efficient-TDP | Pin-to-pin attraction | 提案不替换其 pair primitive，用 dual-flow reweight |

**主要风险**：

| 风险 | 应对 |
|------|------|
| 真实电路上 dual-flow 和 criticality 差异不大 | Phase 0 必须先做 |
| Route B 近似不够精确 | 需要实现 Route A（O(V+E)，可 GPU 加速） |
| 与现有 Lagrangian sizing 工作重叠 | 差异化定位：诊断 + 实证对比 + 统一框架 |

# Dual-Flow-Guided Gate Sizing and Buffer Insertion

## 基于 STA Lagrangian 对偶变量的时序优化研究提案

---

## 1. 核心问题：一个简单但深刻的追问

**为什么存在 timing violation？**

Criticality 的回答是：这条路径的 delay 太长了，我们需要 upsizing。

Dual-flow 的回答是：timing pressure 在某个 shared bottleneck 上汇聚了，所有路径都在争抢同一个资源——改善其他任何地方都没有用。

这是同一个现象的两种完全不同的理解方式。

---

## 2. 理论框架：从 STA 约束到 Lagrangian 对偶

### 2.1 时序约束的数学建模

设时序图为 DAG，$G = (V, E)$。对每条时序弧$(i, j)$，定义约束：

$$
t_j - t_i \ge d_{ij}(x, s)
$$

其中：

- $x$ 是placement坐标向量
- $s$ 是cell尺寸/驱动强度向量
- $t_i$ 是arrival-like时序变量
- $d_{ij}(x, s)$ 是arc delay，包含cell delay和wire delay

时钟周期$T$的优化问题写作：

$$
\min_{x, s, t} \; T
$$

受限于：

$$
t_j - t_i \ge d_{ij}(x, s), \quad \forall (i, j) \in E \tag{1}
$$

$$
t_v \le T, \quad \forall v \in V_{\text{sink}} \tag{2}
$$

### 2.2 Lagrangian 对偶

对每条timing arc约束$(i,j)$引入Lagrange乘子 $\mu_{ij} \ge 0$，对每个endpoint约束引入 $\nu_v \ge 0$：

$$
\mathcal{L}(x, s, t, \mu, \nu)
= T
- \sum_{(i,j)\in E}\mu_{ij}\bigl(t_j - t_i - d_{ij}(x,s)\bigr)
+ \sum_{v \in V_{\text{sink}}}\nu_v (t_v - T)
$$

### 2.3  Stationarity条件

对$t_i$求导得到：

$$
\sum_{k:(k,i)\in E}\mu_{ki}
= \sum_{j:(i,j)\in E}\mu_{ij}
+ \nu_i \cdot \mathbf{1}[i \in V_{\text{sink}}] \tag{3}
$$

**这是流守恒方程**：进入节点$i$的总流量 = 离开节点$i$的总流量 + 在汇点被吸收的流量。

### 2.4 Dual-Flow 的定义

由强对偶定理，最优$\mu^*$满足：

$$
\mu^*_{ij} = \frac{\partial T}{\partial d_{ij}} \tag{4}
$$

即：**$\mu_{ij}$是时钟周期$T$对arc delay的边际灵敏度**。如果把arc $(i,j)$的delay减少1ps，$T$能改善多少？

这正是我们需要的：**在gate sizing中，每个arc应该被upsize多少，取决于改善它的delay能让$T$改善多少**。

### 2.5 节点级压力

定义节点$i$的累积压力：

$$
\omega_i = \sum_{(k,i)\in E}\mu_{ki} + \sum_{(i,j)\in E}\mu_{ij} \tag{5}
$$

$\omega_i$衡量节点$i$处的timing压力密度，可用于指导在该节点附近插入buffer。

---

## 3. 核心洞察：Dual-Flow vs Criticality 的本质区别

### 3.1 Criticality 是什么

Criticality = 1 - slack/T，衡量一条路径占总延迟的比例，本质上是一个**局部的、路径级别的指标**。

它告诉你：**这条路径有多差**。

但它不告诉你：

- 改善这条路径上的某个arc，实际上能让$T$改善多少
- 这个arc是否是一个shared bottleneck的一部分
- 多条路径是否共享同一个瓶颈，改善一处能否同时改善多条路径

### 3.2 Dual-Flow 是什么

Dual-flow = $\mu_{ij} = \partial T / \partial d_{ij}$，衡量每个arc对时钟周期的**边际贡献**，本质上是**全局的、流守恒的约束对偶变量**。

它告诉你：**改善这个arc，$T$能改善多少**。

### 3.3 关键区别的例子

考虑如下timing DAG：

```
          S
         / \
        A   B        （S 是 shared prefix）
        |   |
        C   D
         \ /
          E
```

假设三条独立路径均delay = 8ps，slack = 0。

**Criticality告诉你**：Path1、Path2、Path3都是critical，criticality = 1.0。无法区分优先级。

**Dual-flow告诉你**：

- $\mu_{S\to A} = 1.0$：S→A是shared prefix，改善它能让所有经过它的路径受益
- $\mu_{A\to C} = 0.67$：只影响Path1和Path2
- $\mu_{B\to D} = 0.33$：只影响Path3

同样的criticality，不同的$\mu$——**改善S→A的ROI是改善B→D的3倍**。Criticality完全看不到这个差异。

### 3.4 Slack ≈ 0 但 μ ≈ 0：最危险的误导

考虑这个例子：

```
S → A → B → T1   (delay=8, slack=0, critical)
S → A → C → T2   (delay=6, slack=2, non-critical)
```

此时：
- arc S→A：slack = 0（紧约束），但 $\mu = 0$！
- arc A→B：slack = 0，$\mu > 0$

**改善S→A对$T$没有任何帮助**（因为T2不受S→A影响），但criticality/slack会错误地告诉你S→A需要优化。

这是dual-flow独有的能力：**识别"假critical"arc**——那些看起来紧但实际上不是真正瓶颈的arc。

### 3.5 为什么Gate Sizing是最适合Dual-Flow的场景

| 优化决策 | Dual-flow 适合程度 | 原因 |
|---------|-----------------|------|
| Gate sizing 目标选择 | ✅ **最适合** | $\mu_{ij}$ 直接对应 upsizing 的收益 |
| Buffer insertion 目标选择 | ✅ 适合 | shared bottleneck 识别，汇聚压力 |
| Wire routing 优先级 | ✅ 适合 | arc-level $\mu$ 精细 |
| Placement pair forces | ⚠️ 有限 | $\mu$ 不编码方向，粒度问题 |
| Placement net weights | ⚠️ 有限 | $\mu$ 是arc-level，需要聚合 |

Gate sizing是**直接优化cell delay**，所以$\mu_{ij}$对应$\partial T / \partial d_{ij}$，和sizing的物理意义完全对齐。Placement涉及wirelength和几何方向，$\mu$是arc-level标量，不包含方向信息，所以直接用性较差。

---

## 4. Dual-Flow的计算：两条实现路径

### 4.1 Route A：STA Lagrangian 对偶（理论基准）

直接构造STA的Lagrangian对偶问题并求解。

**优点**：理论最干净，得到的就是$\mu^* = \partial T / \partial d_{ij}$。

**缺点**：需要解一个大规模线性规划，在全芯片STA图上可能很慢。

**实现思路**：
- 构造所有timing constraints的线性松弛
- 解min-cost-flow-like对偶问题
- 得到每个arc的$\mu_{ij}$

### 4.2 Route B：Bootstrap近似（实用）

从现有STA数据构造近似的dual-flow，绕开LP求解。

**步骤**：
1. 从critical paths提取：count每个arc出现在critical paths中的次数
2. 计算arc criticality作为初始权重
3. 对每个endpoint的slack做反向传播
4. 用softmax/温度归一化，施加流守恒约束

**形式化**：

$$
\mu_{ij} = \frac{\exp(\text{criticality}_{ij} / \tau)}{\sum_{(k,l)\in \text{prefix}(j)} \exp(\text{criticality}_{kl} / \tau)}
$$

其中$\tau$是温度参数，$\text{criticality}_{ij}$可以从现有STA获得。

**优点**：实现简单，可以集成到现有OpenROAD/OpenSTA流程中。

**缺点**：不如Route A精确。需要验证Route B和Route A的差距。

**推荐策略**：先用Route B做实验验证，如果价值显著，再实现Route A。

---

## 5. 研究问题

### 5.1 主问题

STA Lagrangian对偶变量（dual-flow）能否比传统criticality更有效地指导gate sizing和buffer insertion的联合优化？

### 5.2 子问题

**问题1（诊断，必做）**：Route B近似 vs Route A精确

Route B（bootstrap）和Route A（解LP对偶）在真实电路上差距有多大？

**问题2（诊断，必做）**：Dual-flow vs Criticality在真实电路上有什么差异？

有多少arcs的$\mu$排序和criticality排序不一致？差异集中在什么拓扑结构（shared prefix、reconvergence、高fanout）？

**问题3（应用）**：Dual-flow-guided sizing vs Criticality-guided sizing

用$\mu$选择sizing目标 vs 用criticality选择目标，最终QoR差异有多少？

**问题4（系统）**：Joint sizing + buffering的统一压力场

能否用同一个dual-flow $\mu$场贯穿sizing和buffering两个阶段？

---

## 6. 实验设计

### 6.0 诊断实验：Dual-flow vs Criticality差异有多大？

这是整个提案的**决策节点**。必须最先做，结果决定后续方向。

**实验0.1：Route B vs Route A精度对比**

方法：
- 在5-10个benchmarks上，分别用Route A和Route B计算$\mu_{ij}$
- 对比cosine similarity和排序相关性（Spearman $\rho$）
- 测试不同$\tau$和采样数对Route B的影响

判断标准：
- $\rho > 0.9$：Route B够用
- $\rho < 0.8$：Route B不够，需要Route A

**实验0.2：Dual-flow vs Criticality排序不一致率**

方法：
- 提取真实电路的arc-level $\mu$和arc criticality
- 计算排序不一致率：有多少arcs的$\mu$排名和criticality排名差超过10%？
- 特别关注：slack ≈ 0但$\mu$ ≈ 0的"假critical" arcs

判断标准：
- 不一致率 > 20%：dual-flow捕获了criticality遗漏的信息
- 不一致率 < 10%：实际价值可能有限

**实验0.3：Bottleneck识别能力**

方法：
- 在有明显shared prefix和reconvergence的电路模块上
- 分别用dual-flow和criticality识别top-10值得优先处理的arcs
- 对比重叠率

### 6.1 Phase 1：Dual-Flow-Guided Gate Sizing

**目标**：在gate sizing中验证dual-flow优于criticality的假设。

**Baseline**：
- OpenROAD Resizer：用criticality/slack选择sizing目标

**三个对照实验**：
- A. Criticality-guided sizing：用arc criticality作为sizing优先级
- B. Dual-flow-guided sizing (Route B)：用bootstrap $\mu$作为优先级
- C. Dual-flow-guided sizing (Route A)：用LP对偶$\mu$作为优先级

**实验流程**：
1. 给定初始netlist和placement
2. 分别用A/B/C三种方法选择sizing targets
3. 执行gate sizing优化（限制总的area预算）
4. 对比最终TNS/WNS改善、area开销、runtime

**关键指标**：
- TNS改善：三种方法相比无sizing的baseline
- Sizing targets重叠率：A/B/C三种方法的top-K arcs有多少重叠
- 收敛速度：达到相同TNS改善需要的迭代次数

### 6.2 Phase 2：Shared Bottleneck-Guided Buffer Insertion

**目标**：验证dual-flow在识别shared bottlenecks方面的独特价值。

**核心问题**：在哪条net的哪个位置插入buffer ROI最高？

**关键洞察**：Dual-flow能识别criticality看不到的汇聚效应。

如果有3条路径汇聚在节点N：
- A→N、B→N、C→N的arc-level $\mu$都很低（不是各自独占的bottleneck）
- 但N的节点压力 $\omega_N = \Sigma_{(k,N)}\mu_{kN}$ 很大
- → 在N附近插入buffer，同时改善3条路径
- → Criticality完全看不到这个"汇聚效应"

**Baseline**：
- 在criticality最高的nets上插入buffer

**对照**：
- 在total arc flow（$\Sigma\mu$）最高的nets上插入buffer
- 对比：相同buffer预算下的TNS改善

### 6.3 Phase 3（探索）：Joint Sizing + Buffering

**目标**：探索用同一个dual-flow $\mu$场统一指导sizing和buffering。

**框架**：

```
Placement x
    ↓
Gate Sizing    (dual-flow guided: 选择哪些cell优先upsizing)
    ↓
Buffer Insertion (dual-flow guided: 选择哪些net优先buffer)
    ↓
STA (updated)
    ↓
Dual-flow μ (updated) ← 回到第一步
```

**独特价值**：
- 不是每个阶段独立计算criticality
- 同一个$\mu$场在sizing和buffering之间保持全局一致性
- Flow conservation保证timing压力在整个优化过程中保持一致

---

## 7. 工具链与基础设施

### 7.1 核心工具

| 工具 | 用途 | 集成点 |
|------|------|--------|
| OpenROAD | Placement + Routing | Resizer（gate sizing）+ Timer |
| OpenSTA | STA engine | 用于提取timing graph |
| INSTA | CUDA加速STA | 可选，加速诊断实验 |
| DualFlow Engine | 新增：计算$\mu_{ij}$ | 集成到OpenROAD Timer之后 |

### 7.2 DualFlow Engine设计

```
Timer (OpenROAD/OpenSTA)
    ↓  [timing graph: slacks, arrivals, arcs]
DualFlow Engine
    ↓  Route A or Route B
μ_ij (arc-level) → 用于sizing目标选择
ω_i (node-level) → 用于buffer insertion目标选择
```

DualFlow Engine支持两种模式：
- Route A：解STA LP对偶（理论基准，需要单独开发）
- Route B：Bootstrap近似（集成到现有Timer流程中）

### 7.3 Resizer集成

修改OpenROAD Resizer的sizing目标选择逻辑：
- 现状：用slack/criticality排序
- 修改后：用$\mu_{ij}$排序
- 保持其他所有优化逻辑不变（只改目标选择）

---

## 8. 时间线（12个月）

| 阶段 | 时间 | 内容 |
|------|------|------|
| 基础设施 | Month 1-2 | Route B实现（bootstrap），在OpenROAD Timer之后集成；Route A原型 |
| **诊断实验** | Month 3-4 | 实验0.1-0.3 → **决策节点**：dual-flow是否有足够差异？ |
| Phase 1 | Month 5-6 | Dual-flow-guided sizing vs criticality-guided sizing |
| Phase 2 | Month 7-8 | Shared bottleneck buffer insertion实验 |
| Phase 3 | Month 9-10 | Joint sizing + buffering探索 + 论文写作 |
| 定稿 | Month 11-12 | 论文投稿 + 答辩准备 |

**决策原则**：如果Phase 0显示不一致率<10%，重新定位。

---

## 9. 风险与应对

| 风险 | 可能性 | 影响 | 应对 |
|------|--------|------|------|
| Dual-flow和criticality在真实电路上差异很小 | 中 | 高 | Phase 0必须最先做；差异小则转向sizing算法本身创新 |
| Route B和Route A差距很大 | 中 | 中 | 需要实现Route A，增加工程量 |
| Sizing中dual-flow不比criticality好 | 中 | 高 | 检查假设：是否sizing本身对目标选择不敏感？|
| 已有工作覆盖此方向（Aito等） | 低 | 中 | 精读相关工作，找差异化定位 |

---

## 10. 预期贡献

### 核心贡献（必须有）

**贡献1**：STA Lagrangian对偶变量的精确计算方法
- Route A：STA LP对偶求解
- Route B：Bootstrap近似 + 精度分析
- Route A vs Route B在真实电路上的精度对比

**贡献2**：Dual-flow vs Criticality的实证分析
- 首次在真实电路上系统对比dual-flow和criticality的差异
- 揭示哪些电路拓扑下dual-flow的优势最明显

**贡献3**：Dual-flow-Guided Gate Sizing
- 在sizing中验证dual-flow > criticality的假设
- 对比实验：量化dual-flow-guided sizing的实际收益

### 扩展贡献（如果有时间）

**贡献4**：Joint Sizing + Buffering统一压力场
- 用同一个dual-flow $\mu$场贯穿sizing和buffering
- 实验验证统一压力场是否优于各自独立优化

---

## 11. 与现有工作的区分

| 工作 | 核心方法 | 本文区别 |
|------|---------|---------|
| AiTO | Joint sizing + buffering，启发式目标选择 | 本文用dual-flow替换启发式criticality |
| Lagrangian Sizing papers | Lagrangian dual variables for sizing | 本文关注dual-flow的计算精度和相比criticality的实证差异 |
| OpenROAD Resizer | Slack-based sizing | 本文在Resizer基础上替换目标选择逻辑 |
| Nitro | Lagrangian timing-driven placement | 本文关注sizing/buffering而非placement forces |

---

## 12. 定位

**本文不是**：
- 另一个不同的timing loss函数
- 替换Efficient-TDP的pair primitive
- 全芯片placement大改写

**本文是**：
> 用STA Lagrangian对偶变量回答一个最基本的问题：在gate sizing中，**应该先upsizing哪个cell？**

Criticality回答的是"哪个arc差"。Dual-flow回答的是"改善哪个arc对改善时钟周期最有边际贡献"。这两个问题的答案，在有shared prefix和reconvergence的电路中，是不一样的。

---

## 13. 最重要的开放问题

**Dual-flow和criticality的实际差异有多大，只有实验能回答。**

如果Phase 0显示：
- **差异大**（>20% arcs排序不一致）→ 继续Phase 1-3，论文主打dual-flow的分析优势 + sizing应用
- **差异小**（<10%）→ 重新定位，可能的价值：dual-flow的优势在于"稳定性"（flow conservation的平滑效应），或转向sizing算法本身的创新

Phase 0是整个提案的决策节点。在Phase 0结果出来之前，不应该投入大量工程时间做Phase 1-3。

# Dual-Flow Guided Placement + Gate Sizing 项目开发指导文档

## 基于 DREAMPlace 4.0 的实现方案

---

## 目录

1. [项目概述与技术路线](#1-项目概述与技术路线)
2. [DREAMPlace 4.0 代码架构分析](#2-dreamplace-40-代码架构分析)
3. [开发阶段划分](#3-开发阶段划分)
4. [Phase 0: 环境搭建与代码熟悉](#4-phase-0-环境搭建与代码熟悉)
5. [Phase 1: Dual-Flow 计算模块](#5-phase-1-dual-flow-计算模块)
6. [Phase 2: Gate Sizing 变量引入](#6-phase-2-gate-sizing-变量引入)
7. [Phase 3: Dual-Flow 嵌入优化循环](#7-phase-3-dual-flow-嵌入优化循环)
8. [Phase 4: LP 对偶精确求解 (Route A)](#8-phase-4-lp-对偶精确求解-route-a)
9. [Phase 5: CUDA Kernel 加速](#9-phase-5-cuda-kernel-加速)
10. [Phase 6: 可微 Buffer Insertion (扩展)](#10-phase-6-可微-buffer-insertion-扩展)
11. [实验设计与评估](#11-实验设计与评估)
12. [风险与应对](#12-风险与应对)
13. [文件清单与代码量估计](#13-文件清单与代码量估计)

---

## 1. 项目概述与技术路线

### 1.1 核心目标

在 DREAMPlace 4.0 的 timing-driven placement 框架中：
1. 引入 gate sizing 变量（参考 Fusion 论文）
2. 实现 dual-flow μ 计算（Route B 近似 + Route A 精确）
3. 用 μ 替换 timing 梯度权重，指导 placement 和 sizing 的联合优化

### 1.2 技术路线图

```
DREAMPlace 4.0 (开源基座)
    │
    ├── Phase 1: Dual-Flow 计算模块 (Route B)
    │     └── 从 STA 数据计算 μ, ω
    │
    ├── Phase 2: Gate Sizing 变量 (参考 Fusion)
    │     └── 连续 size 变量 s, 可微 delay/leak/area
    │
    ├── Phase 3: 嵌入优化循环
    │     └── μ-weighted timing gradient
    │
    ├── Phase 4: Route A 精确求解
    │     └── DAG 上 O(V+E) 反向流分配
    │
    ├── Phase 5: CUDA 加速
    │     └── dual-flow backward kernel
    │
    └── Phase 6 (扩展): 可微 Buffer Insertion
          └── 连续 buffer 变量 α, p
```

### 1.3 开发原则

- **最小改动原则**：尽量不修改 DREAMPlace 核心代码，通过新增模块和插入点实现
- **逐步验证**：每个 Phase 完成后都可独立运行和验证
- **参考 Fusion 但不复现 Fusion**：只借鉴其 sizing 连续化思路，不复现全部细节

---

## 2. DREAMPlace 4.0 代码架构分析

### 2.1 仓库结构

```
DREAMPlace/
├── dreamplace/
│   ├── Placer.py                    # 入口：解析参数，调用 NonLinearPlace
│   ├── NonLinearPlace.py            # ★ 核心：主优化循环
│   ├── PlaceObj.py                  # ★ 目标函数：组装各项 loss 和梯度
│   ├── PlaceDB.py                   # 数据库：存储 netlist, placement 信息
│   ├── BasicPlace.py                # 基础类
│   ├── configure.py                 # 配置管理
│   │
│   └── ops/                         # ★ 所有算子（每个子目录一个功能模块）
│       ├── wirelength/              # HPWL / weighted wirelength
│       ├── density/                 # density penalty (电场模型)
│       ├── timing/                  # ★ timing 分析 (OpenTimer 接口)
│       │   ├── timing.py            #   Python 封装
│       │   └── src/                 #   C++ 实现
│       ├── net_weighting/           # ★ timing-driven net weighting
│       │   ├── net_weighting.py     #   权重计算逻辑
│       │   └── src/                 #   C++ 实现
│       ├── legalize/                # legalization (Abacus)
│       ├── move_boundary/           # boundary handling
│       ├── pin_pos/                 # pin position calculation
│       ├── hpwl/                    # half-perimeter wirelength
│       └── ...
│
├── thirdparty/
│   └── OpenTimer/                   # STA 引擎
│
├── test/                            # benchmark 配置文件
│   └── ispd2015/
│       └── lefdef/
│           ├── superblue1.json
│           └── ...
│
└── CMakeLists.txt
```

### 2.2 核心数据流

```
NonLinearPlace.py 主循环:
┌─────────────────────────────────────────────────────────┐
│  for iteration in range(max_iterations):                │
│                                                         │
│    ┌─ 每隔 timing_refresh_interval 轮 ─────────────┐   │
│    │  1. 调用 OpenTimer 跑 STA                      │   │
│    │  2. 提取 slack, arrival, required              │   │
│    │  3. 计算 net_weights (criticality-based)       │   │
│    │  4. 更新 placedb.net_weights                   │   │
│    └────────────────────────────────────────────────┘   │
│                                                         │
│    5. Forward: 计算 WL + Density + (Timing) loss        │
│    6. Backward: 计算梯度                                 │
│    7. 优化器更新 (x, y)                                  │
│                                                         │
│  收敛后:                                                 │
│    8. Legalization (Abacus)                              │
│    9. Detailed Placement                                 │
└─────────────────────────────────────────────────────────┘
```

### 2.3 关键插入点

| 插入点 | 文件 | 行为 | 我们要做什么 |
|--------|------|------|------------|
| **A: Timing refresh** | `NonLinearPlace.py` | STA + net weight 更新 | **插入 dual-flow 计算** |
| **B: 目标函数** | `PlaceObj.py` | 组装 loss 项 | **加 μ-weighted delay loss + sizing loss** |
| **C: 梯度合并** | `PlaceObj.py` | 合并各项梯度 | **加 sizing 梯度通道** |
| **D: 优化器更新** | `NonLinearPlace.py` | 更新 (x, y) | **扩展为更新 (x, y, s)** |
| **E: Net weighting** | `ops/net_weighting/` | 计算 net 权重 | **用 μ 替换 criticality** |
| **F: Legalization** | `ops/legalize/` | Abacus legalization | **加 ω 权重** |

---

## 3. 开发阶段划分

| Phase | 内容 | 前置依赖 | 预计工期 | 可独立验证 |
|-------|------|---------|---------|-----------|
| 0 | 环境搭建 + 跑通 baseline | 无 | 1 周 | 是 |
| 1 | Dual-Flow 计算模块 (Route B) | Phase 0 | 2 周 | 是 |
| 2 | Gate Sizing 变量引入 | Phase 0 | 3 周 | 是 |
| 3 | Dual-Flow 嵌入优化循环 | Phase 1 + 2 | 2 周 | 是 |
| 4 | Route A 精确求解 | Phase 1 | 1 周 | 是 |
| 5 | CUDA Kernel 加速 | Phase 4 | 2 周 | 是 |
| 6 | 可微 Buffer Insertion (扩展) | Phase 3 | 4 周 | 是 |

**最小可发表版本 = Phase 0 + 1 + 2 + 3**（约 8 周）

---

## 4. Phase 0: 环境搭建与代码熟悉

### 4.1 环境要求

```bash
# 硬件
# GPU: NVIDIA A40/A100 (48GB+ VRAM)
# CPU: 8+ cores
# RAM: 64GB+

# 软件
# CUDA 11.x / 12.x
# Python 3.8+
# PyTorch 1.x / 2.x (with CUDA)
# CMake 3.14+
# GCC 7.5+
```

### 4.2 编译运行

```bash
# 克隆仓库 / Clone repository
git clone --recursive https://github.com/limbo018/DREAMPlace.git
cd DREAMPlace

# 编译 / Build
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=<install_dir>
make -j$(nproc)
make install

# 跑 baseline / Run baseline
cd <install_dir>
python dreamplace/Placer.py test/ispd2015/lefdef/superblue1.json
```

### 4.3 代码熟悉清单

在开始开发前，必须通读以下文件并理解其逻辑：

| 优先级 | 文件 | 重点理解 |
|--------|------|---------|
| P0 | `NonLinearPlace.py` | 主循环结构、timing refresh 位置、收敛判断 |
| P0 | `PlaceObj.py` | 目标函数组装、forward/backward 如何调用各 op |
| P0 | `PlaceDB.py` | 数据结构：`net_weights`, `node2pin_map`, `pin2net_map` |
| P1 | `ops/timing/timing.py` | OpenTimer 接口：如何调用 STA、如何提取 slack |
| P1 | `ops/net_weighting/net_weighting.py` | 当前 net weight 计算逻辑（criticality-based） |
| P2 | `ops/wirelength/` | weighted wirelength 如何使用 net_weights |
| P2 | `ops/density/` | density penalty 的 forward/backward |
| P3 | `ops/legalize/` | Abacus legalization 接口 |

### 4.4 建立开发分支

```bash
git checkout -b dual-flow-sizing
```

---

## 5. Phase 1: Dual-Flow 计算模块

### 5.1 目标

实现独立的 dual-flow 计算模块，输入 STA 数据，输出 arc-level μ 和 node-level ω。

### 5.2 模块位置

```
dreamplace/ops/
└── dual_flow/                       # 新增模块
    ├── __init__.py
    ├── dual_flow.py                 # ★ 主接口
    ├── route_b.py                   # Route B: Bootstrap 近似
    ├── route_a.py                   # Route A: DAG 精确求解 (Phase 4 实现)
    ├── timing_graph.py              # timing DAG 数据结构
    └── src/                         # C++/CUDA 实现 (Phase 5)
        ├── dual_flow_cuda.cu
        └── dual_flow_cuda_kernel.cu
```

### 5.3 Timing Graph 数据结构

```python
# dreamplace/ops/dual_flow/timing_graph.py

class TimingGraph:
    """
    从 OpenTimer 的 STA 结果构建 timing DAG
    Build timing DAG from OpenTimer STA results
    """
    def __init__(self):
        self.num_nodes = 0          # 节点数 / number of nodes
        self.num_arcs = 0           # arc数 / number of arcs

        # CSR 格式存储 DAG 邻接关系 / CSR format for DAG adjacency
        # 正向: node -> successors / Forward: node -> successors
        self.fwd_arc_start = None   # [num_nodes+1], 每个节点的出边起始位置
        self.fwd_arc_dest = None    # [num_arcs], 出边的目标节点
        self.fwd_arc_id = None      # [num_arcs], 出边的arc编号

        # 反向: node -> predecessors / Backward: node -> predecessors
        self.bwd_arc_start = None   # [num_nodes+1]
        self.bwd_arc_dest = None    # [num_arcs]
        self.bwd_arc_id = None      # [num_arcs]

        # 拓扑信息 / Topological info
        self.topo_order = None      # [num_nodes], 拓扑排序
        self.levels = None          # list of list, 每层的节点
        self.num_levels = 0

        # 节点属性 / Node attributes
        self.is_source = None       # [num_nodes], bool
        self.is_sink = None         # [num_nodes], bool
        self.node_to_gate = None    # [num_nodes], 映射到 placedb 的 gate index

        # Arc 属性 / Arc attributes
        self.arc_delay = None       # [num_arcs], arc delay
        self.arc_slack = None       # [num_arcs], arc slack
        self.arc_to_net = None      # [num_arcs], 映射到 placedb 的 net index

    @staticmethod
    def build_from_timer(timer_interface, placedb):
        """
        从 OpenTimer STA 结果构建 TimingGraph
        Build TimingGraph from OpenTimer results

        timer_interface: DREAMPlace 的 timing op
        placedb: DREAMPlace 的 PlaceDB
        """
        graph = TimingGraph()

        # 1. 从 OpenTimer 提取所有 timing arc
        # Extract all timing arcs from OpenTimer
        arcs = timer_interface.get_timing_arcs()

        # 2. 构建 CSR 邻接表
        # Build CSR adjacency lists
        # ...

        # 3. 拓扑排序和分层
        # Topological sort and levelization
        graph.topo_order = topological_sort(graph)
        graph.levels = levelize(graph)
        graph.num_levels = len(graph.levels)

        # 4. 提取 slack 和 delay
        # Extract slack and delay for each arc
        graph.arc_slack = timer_interface.get_arc_slacks()
        graph.arc_delay = timer_interface.get_arc_delays()

        return graph
```

### 5.4 Route B: Bootstrap 近似

```python
# dreamplace/ops/dual_flow/route_b.py

import torch
import numpy as np

class DualFlowRouteB:
    """
    Route B: 从 STA 数据 bootstrap 构造近似 dual-flow
    Route B: Bootstrap approximate dual-flow from STA data
    """

    def __init__(self, temperature=0.1, min_flow=1e-8):
        self.temperature = temperature  # softmax 温度 / softmax temperature
        self.min_flow = min_flow

    def compute(self, timing_graph):
        """
        计算 arc-level μ 和 node-level ω
        Compute arc-level μ and node-level ω

        Args:
            timing_graph: TimingGraph 对象

        Returns:
            mu: torch.Tensor [num_arcs], arc-level dual flow
            omega: torch.Tensor [num_nodes], node-level pressure
        """
        num_arcs = timing_graph.num_arcs
        num_nodes = timing_graph.num_nodes

        mu = torch.zeros(num_arcs)
        node_flow = torch.zeros(num_nodes)

        # === Step 1: 在 sink 节点注入流量 ===
        # Inject flow at sink nodes based on slack violation
        for node in range(num_nodes):
            if timing_graph.is_sink[node]:
                # 用 endpoint slack 的严重程度作为注入量
                # Use endpoint slack severity as injection amount
                worst_slack = self._get_worst_incoming_slack(
                    node, timing_graph
                )
                if worst_slack <= 0:
                    # slack 越负，注入越多 / more negative slack -> more flow
                    node_flow[node] = torch.exp(
                        torch.tensor(-worst_slack / self.temperature)
                    )

        # 归一化: 总流量 = 1 / Normalize: total flow = 1
        total = node_flow.sum()
        if total > 0:
            node_flow /= total

        # === Step 2: 反向传播分配流量 ===
        # Backward pass: distribute flow from sinks to sources
        for level_idx in range(timing_graph.num_levels - 1, -1, -1):
            level_nodes = timing_graph.levels[level_idx]

            for node in level_nodes:
                flow = node_flow[node]
                if flow < self.min_flow:
                    continue

                # 找所有紧入边 (slack <= epsilon)
                # Find all tight incoming arcs
                tight_arcs = []
                arc_start = timing_graph.bwd_arc_start[node]
                arc_end = timing_graph.bwd_arc_start[node + 1]

                for idx in range(arc_start, arc_end):
                    arc_id = timing_graph.bwd_arc_id[idx]
                    if timing_graph.arc_slack[arc_id] <= self.min_flow:
                        tight_arcs.append(
                            (arc_id, timing_graph.bwd_arc_dest[idx])
                        )

                if not tight_arcs:
                    # 无紧入边: 放松阈值，选slack最小的入边
                    # No tight arcs: relax threshold, pick smallest slack
                    tight_arcs = self._get_min_slack_arcs(
                        node, timing_graph, arc_start, arc_end
                    )

                if not tight_arcs:
                    continue

                # 均分流量 / Distribute flow equally
                share = flow / len(tight_arcs)
                for arc_id, pred_node in tight_arcs:
                    mu[arc_id] = share
                    node_flow[pred_node] += share

        # === Step 3: 计算 node-level ω ===
        # Compute node-level pressure
        omega = self._compute_omega(mu, timing_graph)

        return mu, omega

    def _compute_omega(self, mu, timing_graph):
        """
        ω_i = Σ_{入边} μ + Σ_{出边} μ
        """
        omega = torch.zeros(timing_graph.num_nodes)
        for node in range(timing_graph.num_nodes):
            # 入边 / incoming arcs
            start = timing_graph.bwd_arc_start[node]
            end = timing_graph.bwd_arc_start[node + 1]
            for idx in range(start, end):
                omega[node] += mu[timing_graph.bwd_arc_id[idx]]

            # 出边 / outgoing arcs
            start = timing_graph.fwd_arc_start[node]
            end = timing_graph.fwd_arc_start[node + 1]
            for idx in range(start, end):
                omega[node] += mu[timing_graph.fwd_arc_id[idx]]

        return omega

    def _get_worst_incoming_slack(self, node, timing_graph):
        """获取节点最差入边slack / Get worst incoming arc slack"""
        start = timing_graph.bwd_arc_start[node]
        end = timing_graph.bwd_arc_start[node + 1]
        if start == end:
            return float('inf')
        worst = float('inf')
        for idx in range(start, end):
            arc_id = timing_graph.bwd_arc_id[idx]
            worst = min(worst, timing_graph.arc_slack[arc_id].item())
        return worst

    def _get_min_slack_arcs(self, node, timing_graph, arc_start, arc_end):
        """选slack最小的入边 / Select incoming arc with minimum slack"""
        if arc_start == arc_end:
            return []
        min_slack = float('inf')
        min_arc = None
        min_pred = None
        for idx in range(arc_start, arc_end):
            arc_id = timing_graph.bwd_arc_id[idx]
            s = timing_graph.arc_slack[arc_id].item()
            if s < min_slack:
                min_slack = s
                min_arc = arc_id
                min_pred = timing_graph.bwd_arc_dest[idx]
        if min_arc is not None:
            return [(min_arc, min_pred)]
        return []
```

### 5.5 主接口

```python
# dreamplace/ops/dual_flow/dual_flow.py

import torch
from .timing_graph import TimingGraph
from .route_b import DualFlowRouteB

class DualFlowEngine:
    """
    Dual-Flow 计算引擎: 统一管理 Route A/B 的切换和更新
    Dual-Flow computation engine: manages Route A/B switching and updates
    """

    def __init__(self, params):
        self.route = params.get("dual_flow_route", "B")  # "A" or "B"
        self.temperature = params.get("dual_flow_temperature", 0.1)
        self.refresh_interval = params.get("dual_flow_refresh_interval", 10)

        self.route_b = DualFlowRouteB(temperature=self.temperature)
        self.route_a = None  # Phase 4 实现 / Implemented in Phase 4

        # 缓存 / Cache
        self.timing_graph = None
        self.mu = None             # [num_arcs]
        self.omega = None          # [num_nodes]
        self.net_weights = None    # [num_nets], 从 μ 聚合到 net 级
        self.last_update = -1

    def should_update(self, iteration):
        """是否需要更新 / Whether to update"""
        return (iteration - self.last_update) >= self.refresh_interval

    def update(self, timer_interface, placedb, iteration):
        """
        更新 dual-flow
        Update dual-flow

        Args:
            timer_interface: OpenTimer 接口
            placedb: PlaceDB
            iteration: 当前迭代次数
        """
        # 1. 构建 / 更新 timing graph
        # Build / update timing graph
        self.timing_graph = TimingGraph.build_from_timer(
            timer_interface, placedb
        )

        # 2. 计算 μ 和 ω
        # Compute μ and ω
        if self.route == "B":
            self.mu, self.omega = self.route_b.compute(self.timing_graph)
        elif self.route == "A":
            self.mu, self.omega = self.route_a.compute(self.timing_graph)

        # 3. 聚合到 net-level 权重
        # Aggregate to net-level weights
        self.net_weights = self._aggregate_to_nets(placedb)

        self.last_update = iteration

    def _aggregate_to_nets(self, placedb):
        """
        将 arc-level μ 聚合到 net-level 权重
        Aggregate arc-level μ to net-level weights

        每条 net 的权重 = 该 net 上所有 arc 的 μ 之和
        Net weight = sum of μ for all arcs on this net
        """
        num_nets = placedb.num_nets
        net_weights = torch.zeros(num_nets)

        for arc_id in range(self.timing_graph.num_arcs):
            net_id = self.timing_graph.arc_to_net[arc_id]
            if net_id >= 0:
                net_weights[net_id] += self.mu[arc_id]

        # 归一化到 [0, max_weight] 范围
        # Normalize to [0, max_weight] range
        max_w = net_weights.max()
        if max_w > 0:
            net_weights /= max_w

        return net_weights

    def get_arc_weights(self):
        """返回 arc-level μ / Return arc-level μ"""
        return self.mu

    def get_node_pressure(self):
        """返回 node-level ω / Return node-level ω"""
        return self.omega

    def get_net_weights(self):
        """返回 net-level 权重 / Return net-level weights"""
        return self.net_weights
```

### 5.6 验证方法

```python
# 独立测试脚本 / Standalone test script
# test/test_dual_flow.py

def test_dual_flow():
    """验证 dual-flow 的基本性质 / Verify basic properties"""

    # 1. 流守恒验证: 每个中间节点 in_flow == out_flow
    # Flow conservation: in_flow == out_flow at internal nodes
    for node in range(graph.num_nodes):
        if graph.is_source[node] or graph.is_sink[node]:
            continue
        in_flow = sum(mu[a] for a in incoming_arcs(node))
        out_flow = sum(mu[a] for a in outgoing_arcs(node))
        assert abs(in_flow - out_flow) < 1e-6, \
            f"Flow conservation violated at node {node}"

    # 2. 互补松弛验证: slack > 0 的 arc 的 μ == 0
    # Complementary slackness: μ == 0 for arcs with slack > 0
    for arc_id in range(graph.num_arcs):
        if graph.arc_slack[arc_id] > 1e-6:
            assert mu[arc_id] < 1e-6, \
                f"Complementary slackness violated at arc {arc_id}"

    # 3. 非负性: μ >= 0
    # Non-negativity: μ >= 0
    assert (mu >= -1e-8).all(), "μ has negative values"

    # 4. 与 criticality 的对比
    # Compare with criticality ranking
    criticality = compute_criticality(graph)
    spearman_rho = compute_spearman(mu, criticality)
    disagreement_rate = compute_disagreement(mu, criticality, top_percent=10)
    print(f"Spearman ρ = {spearman_rho:.3f}")
    print(f"Top-10% disagreement rate = {disagreement_rate:.1%}")
```

---

## 6. Phase 2: Gate Sizing 变量引入

### 6.1 目标

参考 Fusion 论文，将 gate size 作为连续优化变量引入 DREAMPlace 的优化循环。

### 6.2 关键概念

Fusion 的连续化方法：
- 每个 gate 的 size 用连续变量 s_g 表示（在相邻离散尺寸之间插值）
- delay, area, leakage power 都通过线性插值变为 s_g 的可微函数
- L1 discretization loss 推动 s_g 趋向最近的离散值

### 6.3 数据结构扩展

```python
# dreamplace/PlaceDB.py 中需要扩展的字段

class PlaceDB:
    # ... 原有字段 ...

    # === 新增: sizing 相关 ===
    # Gate sizing variables
    self.num_size_options = None     # [num_nodes], 每个gate的可选尺寸数
    self.size_options = None         # dict: gate_type -> list of sizes
    self.gate_sizes = None           # [num_movable_nodes], 连续size变量
    self.gate_size_min = None        # [num_movable_nodes], 最小size index
    self.gate_size_max = None        # [num_movable_nodes], 最大size index

    # Library data (从 .lib 文件读取)
    # Library data (parsed from .lib file)
    self.lib_cell_delay = None       # LUT: (cell_type, size) -> delay table
    self.lib_cell_leak = None        # LUT: (cell_type, size) -> leakage
    self.lib_cell_area = None        # LUT: (cell_type, size) -> area
    self.lib_cell_cap = None         # LUT: (cell_type, size) -> capacitance
```

### 6.4 可微 Sizing Objectives

```python
# dreamplace/ops/gate_sizing/sizing_objectives.py

import torch

class DifferentiableSizingObjectives:
    """
    参考 Fusion 论文 Section 3.2-3.4 的可微 sizing 目标
    Differentiable sizing objectives following Fusion paper
    """

    def __init__(self, placedb):
        self.placedb = placedb

    def interpolate(self, values_floor, values_ceil, s_frac):
        """
        线性插值: F(s) = F(floor(s)) * (ceil(s) - s) + F(ceil(s)) * (s - floor(s))
        Linear interpolation between adjacent discrete sizes

        Fusion 论文公式 (1)
        """
        return values_floor * (1.0 - s_frac) + values_ceil * s_frac

    def compute_leakage(self, gate_sizes):
        """
        可微 leakage power
        Differentiable leakage power

        Fusion 论文公式 (4)-(6)
        ∂Leak/∂s_g = Leak(ceil(s_g)) - Leak(floor(s_g))
        """
        s_floor = torch.floor(gate_sizes).long()
        s_ceil = torch.ceil(gate_sizes).long()
        s_frac = gate_sizes - s_floor.float()

        leak_floor = self._lookup_leakage(s_floor)
        leak_ceil = self._lookup_leakage(s_ceil)

        leak_per_gate = self.interpolate(leak_floor, leak_ceil, s_frac)
        total_leak = leak_per_gate.sum()
        return total_leak

    def compute_area(self, gate_sizes):
        """
        可微 area (用于 density penalty)
        Differentiable area (for density penalty)

        Fusion 论文公式 (17)-(19)
        """
        s_floor = torch.floor(gate_sizes).long()
        s_ceil = torch.ceil(gate_sizes).long()
        s_frac = gate_sizes - s_floor.float()

        area_floor = self._lookup_area(s_floor)
        area_ceil = self._lookup_area(s_ceil)

        area_per_gate = self.interpolate(area_floor, area_ceil, s_frac)
        return area_per_gate

    def compute_delay(self, gate_sizes, input_slew, output_load):
        """
        可微 gate delay (NLDM LUT 插值)
        Differentiable gate delay (NLDM LUT interpolation)

        Fusion 论文公式 (10)
        d_ij(s_g) = d_ij(floor(s_g)) * (ceil-s) + d_ij(ceil(s_g)) * (s-floor)
        """
        s_floor = torch.floor(gate_sizes).long()
        s_ceil = torch.ceil(gate_sizes).long()
        s_frac = gate_sizes - s_floor.float()

        delay_floor = self._lookup_delay(s_floor, input_slew, output_load)
        delay_ceil = self._lookup_delay(s_ceil, input_slew, output_load)

        delay = self.interpolate(delay_floor, delay_ceil, s_frac)
        return delay

    def compute_discretization_loss(self, gate_sizes):
        """
        L1 离散化 loss: 推动 s 趋向最近整数
        L1 discretization loss: push s toward nearest integer

        Fusion 论文: L1Loss(s, Round(s)) = |s - Round(s)|
        """
        rounded = torch.round(gate_sizes)
        return torch.abs(gate_sizes - rounded).sum()

    def _lookup_leakage(self, size_indices):
        """从 library 查找 leakage / Lookup leakage from library"""
        # 实际实现需要根据 gate type 查不同的 LUT
        # Actual implementation looks up different LUTs by gate type
        pass

    def _lookup_area(self, size_indices):
        """从 library 查找 area / Lookup area from library"""
        pass

    def _lookup_delay(self, size_indices, input_slew, output_load):
        """从 NLDM LUT 查找 delay / Lookup delay from NLDM LUT"""
        pass
```

### 6.5 PlaceObj.py 修改

```python
# dreamplace/PlaceObj.py 中需要修改的部分

class PlaceObj:
    def __init__(self, ...):
        # ... 原有初始化 ...

        # === 新增: sizing 相关 ===
        self.sizing_objectives = DifferentiableSizingObjectives(placedb)
        self.gate_sizes = torch.ones(placedb.num_movable_nodes,
                                      requires_grad=True)  # 初始化为1 (最小尺寸)

        # sizing 目标权重 / Sizing objective weights
        self.lambda_leak = params.get("lambda_leak", 1.0)
        self.lambda_l1 = params.get("lambda_l1", 0.01)

    def forward(self, pos):
        """
        修改 forward: 加入 sizing loss 项
        Modified forward: add sizing loss terms
        """
        # === 原有 loss ===
        wl_loss = self.wirelength_op(pos)
        density_loss = self.density_op(pos)

        # === 新增: sizing loss ===
        leak_loss = self.sizing_objectives.compute_leakage(self.gate_sizes)
        l1_loss = self.sizing_objectives.compute_discretization_loss(
            self.gate_sizes
        )

        # === 总 loss ===
        total = (wl_loss
                 + self.lambda_density * density_loss
                 + self.lambda_leak * leak_loss
                 + self.lambda_l1 * l1_loss)

        return total
```

### 6.6 优化器扩展

```python
# dreamplace/NonLinearPlace.py 中需要修改的部分

def solve(self, ...):
    # === 原有: 只优化 pos (x, y) ===
    # pos = torch.tensor([x1, y1, x2, y2, ...], requires_grad=True)

    # === 修改: 同时优化 pos 和 gate_sizes ===
    pos = ...  # 原有 placement 变量
    gate_sizes = place_obj.gate_sizes  # 新增 sizing 变量

    # 使用两个优化器或一个联合优化器
    # Use two optimizers or one joint optimizer
    optimizer_pos = torch.optim.Adam([pos], lr=lr_pos)
    optimizer_size = torch.optim.Adam([gate_sizes], lr=lr_size)

    for iteration in range(max_iterations):
        optimizer_pos.zero_grad()
        optimizer_size.zero_grad()

        loss = place_obj.forward(pos)
        loss.backward()

        # === 参考 Fusion: sizing 梯度裁剪和预处理 ===
        # Gradient clipping and preconditioning for sizing
        # Fusion 论文 Section 3.6
        with torch.no_grad():
            # 梯度裁剪 [-0.3, 0.3] / Gradient clipping
            gate_sizes.grad.clamp_(-0.3, 0.3)

            # 预处理: 大 gate 的梯度缩小 / Preconditioning
            # Fusion 论文公式 (20)
            precond = (placedb.num_pins_per_gate
                       + lambda1 * sizing_obj.compute_area(gate_sizes))
            gate_sizes.grad /= precond

            # sizing 梯度额外缩小 (相对于 placement)
            # Scale down sizing gradient relative to placement
            gate_sizes.grad /= 1800.0

        optimizer_pos.step()
        optimizer_size.step()

        # === 约束 size 范围 ===
        # Clamp size to valid range
        with torch.no_grad():
            gate_sizes.clamp_(1.0, placedb.gate_size_max)

        # === Timing refresh + dual-flow 更新 (Phase 3) ===
        if iteration % timing_refresh_interval == 0:
            # ...
            pass

        # === 每隔若干轮更新离散 pin offset ===
        # Update discrete pin offsets periodically
        # (Fusion 论文: 每10轮, 因为pin offset不可微)
        if iteration % 10 == 0:
            update_pin_offsets(gate_sizes, placedb)
```

---

## 7. Phase 3: Dual-Flow 嵌入优化循环

### 7.1 目标

将 Phase 1 的 dual-flow 和 Phase 2 的 sizing 整合到 DREAMPlace 的主循环中。

### 7.2 核心修改: NonLinearPlace.py

```python
# dreamplace/NonLinearPlace.py 修改后的主循环

from dreamplace.ops.dual_flow.dual_flow import DualFlowEngine

def solve(self, params, placedb, place_obj, timer_interface):

    # === 初始化 dual-flow 引擎 ===
    dual_flow_engine = DualFlowEngine(params)

    for iteration in range(max_iterations):

        # ============================================
        # Timing Refresh (每隔 K 轮)
        # ============================================
        if iteration % timing_refresh_interval == 0:

            # 1. 跑 STA / Run STA
            timer_interface.update_timing(pos, gate_sizes)

            # 2. 计算 dual-flow / Compute dual-flow
            if dual_flow_engine.should_update(iteration):
                dual_flow_engine.update(
                    timer_interface, placedb, iteration
                )

            # 3. ★ 用 dual-flow 替换 net weights ★
            # Replace net weights with dual-flow derived weights
            if params.get("use_dual_flow_weights", True):
                df_weights = dual_flow_engine.get_net_weights()
                # 混合: α * dual_flow + (1-α) * original_criticality
                # Blend: α * dual_flow + (1-α) * original_criticality
                alpha = params.get("dual_flow_blend", 1.0)
                original_weights = compute_criticality_weights(
                    timer_interface, placedb
                )
                blended = alpha * df_weights + (1 - alpha) * original_weights
                placedb.net_weights = blended
            else:
                # 原始 criticality-based / Original criticality-based
                placedb.net_weights = compute_criticality_weights(
                    timer_interface, placedb
                )

        # ============================================
        # Forward + Backward
        # ============================================
        optimizer_pos.zero_grad()
        optimizer_size.zero_grad()

        # Forward: WL + Density + Leak + L1 + Timing
        loss = place_obj.forward(pos)

        # ★ 加入 μ-weighted delay loss ★
        # Add μ-weighted delay loss
        if dual_flow_engine.mu is not None:
            mu_delay_loss = compute_mu_weighted_delay(
                dual_flow_engine.mu,
                dual_flow_engine.timing_graph,
                pos, gate_sizes, placedb
            )
            loss = loss + params.get("lambda_mu_delay", 1.0) * mu_delay_loss

        loss.backward()

        # === Sizing 梯度处理 ===
        # Sizing gradient processing
        with torch.no_grad():
            gate_sizes.grad.clamp_(-0.3, 0.3)
            gate_sizes.grad /= 1800.0

        optimizer_pos.step()
        optimizer_size.step()

        with torch.no_grad():
            gate_sizes.clamp_(1.0, placedb.gate_size_max)

    # ============================================
    # Legalization (用 ω 加权)
    # ============================================
    if dual_flow_engine.omega is not None:
        omega = dual_flow_engine.get_node_pressure()
        legalize_with_omega(pos, placedb, omega)
    else:
        standard_legalize(pos, placedb)


def compute_mu_weighted_delay(mu, timing_graph, pos, gate_sizes, placedb):
    """
    计算 μ-weighted delay loss: Σ μ_ij · d_ij(x, y; s)
    Compute μ-weighted delay loss

    这是 dual-flow 嵌入 loss function 的核心
    This is the core of dual-flow integration into loss function
    """
    total = torch.tensor(0.0, requires_grad=True)
    for arc_id in range(timing_graph.num_arcs):
        if mu[arc_id] < 1e-8:
            continue  # 跳过零流量的arc / Skip zero-flow arcs

        # 计算当前 arc 的 delay (依赖 pos 和 gate_sizes)
        # Compute current arc delay (depends on pos and gate_sizes)
        delay = compute_arc_delay(
            arc_id, timing_graph, pos, gate_sizes, placedb
        )
        total = total + mu[arc_id].detach() * delay
        # .detach(): μ 不参与反传，只作为常数权重
        # .detach(): μ does not participate in backprop, only as constant weight

    return total


def legalize_with_omega(pos, placedb, omega):
    """
    ω-weighted legalization: 高压力节点少挪
    ω-weighted legalization: high-pressure nodes move less

    L_leg = Σ ω_i · ||x_legal - x_gp||^2
    """
    # 将 ω 映射到 node weights
    # Map ω to node weights for Abacus
    node_weights = omega[placedb.movable_node_indices]

    # 归一化到合理范围 / Normalize to reasonable range
    node_weights = node_weights / (node_weights.max() + 1e-8)
    node_weights = 1.0 + 10.0 * node_weights  # [1, 11] 范围

    # 调用 Abacus with weights
    legalize_op(pos, node_weights=node_weights)
```

### 7.3 配置文件扩展

```json
// test/ispd2015/lefdef/superblue1.json 中新增参数

{
    // ... 原有参数 ...

    // Dual-flow 参数
    "use_dual_flow_weights": true,
    "dual_flow_route": "B",
    "dual_flow_temperature": 0.1,
    "dual_flow_refresh_interval": 10,
    "dual_flow_blend": 1.0,
    "lambda_mu_delay": 1.0,

    // Sizing 参数
    "enable_sizing": true,
    "lr_sizing": 0.01,
    "lambda_leak": 1.0,
    "lambda_l1": 0.01,
    "sizing_start_iteration": 100,
    "sizing_gradient_scale": 1800.0,
    "sizing_gradient_clip": 0.3
}
```

---

## 8. Phase 4: LP 对偶精确求解 (Route A)

### 8.1 目标

实现 DAG 上 O(V+E) 的精确 dual-flow 求解，替代 Route B 的近似。

### 8.2 算法

```python
# dreamplace/ops/dual_flow/route_a.py

import torch

class DualFlowRouteA:
    """
    Route A: DAG 上精确 dual-flow 求解
    Route A: Exact dual-flow computation on DAG

    利用 timing DAG 的特殊结构，将 LP 对偶退化为反向流分配问题
    复杂度 O(V+E)，和一次 STA 相当
    Exploit DAG structure to reduce LP dual to backward flow assignment
    Complexity O(V+E), same as one STA pass
    """

    def __init__(self, epsilon=1e-6, distribution="proportional"):
        """
        Args:
            epsilon: slack 阈值，小于此值视为紧约束
                     Slack threshold, arcs below this are tight
            distribution: 流量分配策略
                          Flow distribution strategy
                "equal": 紧入边均分 / Equal among tight incoming arcs
                "proportional": 按 delay 比例分 / Proportional to delay
                "softmax": softmax 加权分 / Softmax weighted
        """
        self.epsilon = epsilon
        self.distribution = distribution

    def compute(self, timing_graph):
        """
        精确计算 arc-level μ 和 node-level ω
        Exact computation of arc-level μ and node-level ω

        Returns:
            mu: torch.Tensor [num_arcs]
            omega: torch.Tensor [num_nodes]
        """
        num_arcs = timing_graph.num_arcs
        num_nodes = timing_graph.num_nodes

        mu = torch.zeros(num_arcs)
        node_flow = torch.zeros(num_nodes)

        # === Step 1: 确定 T (当前时钟周期 / WNS) ===
        # Determine T (current clock period / WNS)
        T = self._compute_T(timing_graph)

        # === Step 2: sink 节点流量注入 ===
        # Inject flow at sink nodes
        # 只在 violated endpoints (arrival >= T) 注入
        # Only inject at violated endpoints
        num_violated = 0
        for node in range(num_nodes):
            if not timing_graph.is_sink[node]:
                continue
            node_arrival = self._get_node_arrival(node, timing_graph)
            if node_arrival >= T - self.epsilon:
                node_flow[node] = 1.0
                num_violated += 1

        # 归一化 / Normalize
        if num_violated > 0:
            node_flow /= num_violated

        # === Step 3: 反向拓扑序分配流量 ===
        # Backward topological order: distribute flow to arcs
        for level_idx in range(timing_graph.num_levels - 1, -1, -1):
            for node in timing_graph.levels[level_idx]:
                flow = node_flow[node]
                if flow < 1e-12:
                    continue

                # 收集紧入边 / Collect tight incoming arcs
                tight_arcs = []
                tight_delays = []
                start = timing_graph.bwd_arc_start[node]
                end = timing_graph.bwd_arc_start[node + 1]

                for idx in range(start, end):
                    arc_id = timing_graph.bwd_arc_id[idx]
                    pred = timing_graph.bwd_arc_dest[idx]

                    # 紧约束判断: 前驱的 arrival + arc_delay >= 本节点的 arrival
                    # Tight constraint: pred arrival + delay >= node arrival
                    pred_arr = self._get_node_arrival(pred, timing_graph)
                    node_arr = self._get_node_arrival(node, timing_graph)
                    arc_delay = timing_graph.arc_delay[arc_id]

                    if abs(pred_arr + arc_delay - node_arr) <= self.epsilon:
                        tight_arcs.append((arc_id, pred))
                        tight_delays.append(arc_delay.item())

                if not tight_arcs:
                    continue

                # 分配流量 / Distribute flow
                shares = self._distribute(flow, tight_arcs, tight_delays)
                for (arc_id, pred), share in zip(tight_arcs, shares):
                    mu[arc_id] = share
                    node_flow[pred] += share

        # === Step 4: 计算 ω ===
        omega = self._compute_omega(mu, timing_graph)

        return mu, omega

    def _distribute(self, flow, tight_arcs, tight_delays):
        """
        在紧入边之间分配流量
        Distribute flow among tight incoming arcs

        这是 Route A 和 Route B 的关键区别之一:
        Route A 基于精确的紧约束判断
        Route B 基于 slack 阈值的近似判断
        """
        n = len(tight_arcs)
        if self.distribution == "equal":
            return [flow / n] * n
        elif self.distribution == "proportional":
            total_d = sum(tight_delays)
            if total_d > 0:
                return [flow * d / total_d for d in tight_delays]
            return [flow / n] * n
        elif self.distribution == "softmax":
            import math
            tau = 0.1
            exps = [math.exp(d / tau) for d in tight_delays]
            total = sum(exps)
            return [flow * e / total for e in exps]
        return [flow / n] * n

    def _compute_T(self, timing_graph):
        """计算当前 WNS / Compute current WNS"""
        worst = 0.0
        for node in range(timing_graph.num_nodes):
            if timing_graph.is_sink[node]:
                arr = self._get_node_arrival(node, timing_graph)
                worst = max(worst, arr)
        return worst

    def _get_node_arrival(self, node, timing_graph):
        """获取节点的 arrival time / Get node arrival time"""
        # 从 timing_graph 的缓存中读取
        return timing_graph.node_arrival[node]

    def _compute_omega(self, mu, timing_graph):
        """计算 node-level ω / Compute node-level ω"""
        omega = torch.zeros(timing_graph.num_nodes)
        for node in range(timing_graph.num_nodes):
            start = timing_graph.bwd_arc_start[node]
            end = timing_graph.bwd_arc_start[node + 1]
            for idx in range(start, end):
                omega[node] += mu[timing_graph.bwd_arc_id[idx]]

            start = timing_graph.fwd_arc_start[node]
            end = timing_graph.fwd_arc_start[node + 1]
            for idx in range(start, end):
                omega[node] += mu[timing_graph.fwd_arc_id[idx]]
        return omega
```

### 8.3 Route A vs Route B 验证

```python
def compare_route_a_b(timing_graph):
    """
    对比 Route A 和 Route B 的精度
    Compare accuracy of Route A vs Route B
    """
    route_a = DualFlowRouteA()
    route_b = DualFlowRouteB()

    mu_a, _ = route_a.compute(timing_graph)
    mu_b, _ = route_b.compute(timing_graph)

    # Cosine similarity
    cos_sim = torch.cosine_similarity(mu_a.unsqueeze(0),
                                       mu_b.unsqueeze(0)).item()

    # Spearman rank correlation
    from scipy.stats import spearmanr
    rho, _ = spearmanr(mu_a.numpy(), mu_b.numpy())

    print(f"Cosine similarity: {cos_sim:.4f}")
    print(f"Spearman ρ: {rho:.4f}")
    # ρ > 0.9: Route B 够用 / Route B sufficient
    # ρ < 0.8: 需要 Route A / Route A needed
```

---

## 9. Phase 5: CUDA Kernel 加速

### 9.1 目标

将 Route A 的 O(V+E) 算法迁移到 GPU，利用 level 内并行加速。

### 9.2 数据结构（GPU 端）

```cpp
// dreamplace/ops/dual_flow/src/dual_flow_cuda_kernel.cu

// GPU 端数据结构 / GPU-side data structure
struct DualFlowData {
    // CSR 格式的反向邻接表 / CSR backward adjacency
    int* bwd_arc_start;    // [num_nodes + 1]
    int* bwd_arc_dest;     // [num_arcs]
    int* bwd_arc_id;       // [num_arcs]

    // Level 信息 / Level info
    int* level_start;      // [num_levels + 1], 每层起始位置
    int* level_nodes;      // [num_nodes], 按 level 排序的节点列表

    // Arc 属性 / Arc attributes
    float* arc_slack;      // [num_arcs]
    float* arc_delay;      // [num_arcs]
    float* node_arrival;   // [num_nodes]

    // 输出 / Output
    float* mu;             // [num_arcs]
    float* node_flow;      // [num_nodes]
    float* omega;          // [num_nodes]

    int num_nodes;
    int num_arcs;
    int num_levels;
    float epsilon;
};
```

### 9.3 CUDA Kernel

```cuda
// dreamplace/ops/dual_flow/src/dual_flow_cuda_kernel.cu

// ============================================
// Kernel 1: Sink 初始化
// Initialize flow at sink nodes
// ============================================
__global__ void init_sink_flow_kernel(
    const bool* is_sink,
    const float* node_arrival,
    float* node_flow,
    float T,
    float epsilon,
    int num_nodes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    if (is_sink[idx] && node_arrival[idx] >= T - epsilon) {
        node_flow[idx] = 1.0f;
    }
}

// ============================================
// Kernel 2: 单层反向流分配 (核心)
// Single-level backward flow distribution (core)
// ============================================
__global__ void backward_flow_kernel(
    const int* level_nodes,      // 当前层的节点列表
    int level_start,             // 当前层在 level_nodes 中的起始位置
    int level_size,              // 当前层的节点数
    const int* bwd_arc_start,
    const int* bwd_arc_dest,
    const int* bwd_arc_id,
    const float* node_arrival,
    const float* arc_delay,
    float* node_flow,
    float* mu,
    float epsilon
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= level_size) return;

    int node = level_nodes[level_start + tid];
    float flow = node_flow[node];
    if (flow < 1e-12f) return;

    float node_arr = node_arrival[node];

    // 第一遍: 数紧入边 / First pass: count tight incoming arcs
    int start = bwd_arc_start[node];
    int end = bwd_arc_start[node + 1];
    int tight_count = 0;

    for (int i = start; i < end; i++) {
        int arc_id = bwd_arc_id[i];
        int pred = bwd_arc_dest[i];
        float pred_arr = node_arrival[pred];
        float delay = arc_delay[arc_id];

        if (fabsf(pred_arr + delay - node_arr) <= epsilon) {
            tight_count++;
        }
    }

    if (tight_count == 0) return;

    // 第二遍: 分配流量 / Second pass: distribute flow
    float share = flow / (float)tight_count;
    for (int i = start; i < end; i++) {
        int arc_id = bwd_arc_id[i];
        int pred = bwd_arc_dest[i];
        float pred_arr = node_arrival[pred];
        float delay = arc_delay[arc_id];

        if (fabsf(pred_arr + delay - node_arr) <= epsilon) {
            mu[arc_id] = share;
            atomicAdd(&node_flow[pred], share);
        }
    }
}

// ============================================
// Kernel 3: 计算 ω
// Compute node-level pressure ω
// ============================================
__global__ void compute_omega_kernel(
    const int* fwd_arc_start,
    const int* fwd_arc_id,
    const int* bwd_arc_start,
    const int* bwd_arc_id,
    const float* mu,
    float* omega,
    int num_nodes
) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    float w = 0.0f;

    // 入边 / Incoming arcs
    int start = bwd_arc_start[node];
    int end = bwd_arc_start[node + 1];
    for (int i = start; i < end; i++) {
        w += mu[bwd_arc_id[i]];
    }

    // 出边 / Outgoing arcs
    start = fwd_arc_start[node];
    end = fwd_arc_start[node + 1];
    for (int i = start; i < end; i++) {
        w += mu[fwd_arc_id[i]];
    }

    omega[node] = w;
}
```

### 9.4 Host 端调度

```cpp
// dreamplace/ops/dual_flow/src/dual_flow_cuda.cu

void compute_dual_flow_cuda(DualFlowData& data) {
    int block_size = 256;

    // Step 1: 初始化 sink 流量 / Initialize sink flow
    int grid1 = (data.num_nodes + block_size - 1) / block_size;
    init_sink_flow_kernel<<<grid1, block_size>>>(
        data.is_sink, data.node_arrival, data.node_flow,
        data.T, data.epsilon, data.num_nodes
    );
    cudaDeviceSynchronize();

    // 归一化 / Normalize
    normalize_flow(data.node_flow, data.num_nodes);

    // Step 2: 逐 level 反向传播 / Level-by-level backward pass
    for (int lev = data.num_levels - 1; lev >= 0; lev--) {
        int level_start = data.level_start[lev];
        int level_size = data.level_start[lev + 1] - level_start;

        if (level_size == 0) continue;

        int grid2 = (level_size + block_size - 1) / block_size;
        backward_flow_kernel<<<grid2, block_size>>>(
            data.level_nodes, level_start, level_size,
            data.bwd_arc_start, data.bwd_arc_dest, data.bwd_arc_id,
            data.node_arrival, data.arc_delay,
            data.node_flow, data.mu,
            data.epsilon
        );
        cudaDeviceSynchronize();  // 层间同步 / Synchronize between levels
    }

    // Step 3: 计算 ω / Compute ω
    int grid3 = (data.num_nodes + block_size - 1) / block_size;
    compute_omega_kernel<<<grid3, block_size>>>(
        data.fwd_arc_start, data.fwd_arc_id,
        data.bwd_arc_start, data.bwd_arc_id,
        data.mu, data.omega, data.num_nodes
    );
    cudaDeviceSynchronize();
}
```

### 9.5 Python 绑定

```python
# dreamplace/ops/dual_flow/dual_flow_cuda.py

import torch
from torch.utils.cpp_extension import load

# JIT 编译 CUDA 扩展 / JIT compile CUDA extension
dual_flow_cuda = load(
    name="dual_flow_cuda",
    sources=[
        "dreamplace/ops/dual_flow/src/dual_flow_cuda.cu",
        "dreamplace/ops/dual_flow/src/dual_flow_cuda_kernel.cu",
    ],
    verbose=True
)

def compute_dual_flow_gpu(timing_graph):
    """
    GPU 加速的 dual-flow 计算
    GPU-accelerated dual-flow computation
    """
    mu, omega = dual_flow_cuda.forward(
        timing_graph.bwd_arc_start,
        timing_graph.bwd_arc_dest,
        timing_graph.bwd_arc_id,
        timing_graph.fwd_arc_start,
        timing_graph.fwd_arc_id,
        timing_graph.node_arrival,
        timing_graph.arc_delay,
        timing_graph.is_sink,
        timing_graph.level_start,
        timing_graph.level_nodes,
        timing_graph.T,
        timing_graph.epsilon
    )
    return mu, omega
```

---

## 10. Phase 6: 可微 Buffer Insertion (扩展)

### 10.1 目标

将 buffer insertion 的离散决策转化为连续优化变量，融入联合优化框架。

### 10.2 Buffer 变量定义

```python
# dreamplace/ops/buffer_insertion/differentiable_buffer.py

class DifferentiableBuffer:
    """
    可微 buffer insertion
    Differentiable buffer insertion

    每条候选 net 引入三个连续变量:
    For each candidate net, introduce three continuous variables:
      α ∈ [0, 1]: buffer 存在强度 / buffer existence strength
      p ∈ [0, 1]: buffer 在 wire 上的位置 / buffer position on wire
      s_buf: buffer 尺寸 / buffer size
    """

    def __init__(self, placedb, omega, threshold_percentile=90):
        # 用 ω 筛选候选 net / Use ω to select candidate nets
        omega_threshold = torch.quantile(omega, threshold_percentile / 100.0)
        self.candidate_nets = (omega > omega_threshold).nonzero().squeeze()
        num_candidates = len(self.candidate_nets)

        # 初始化 buffer 变量 / Initialize buffer variables
        self.alpha = torch.zeros(num_candidates, requires_grad=True)  # 初始: 无buffer
        self.position = torch.full((num_candidates,), 0.5,
                                    requires_grad=True)  # 初始: wire中点
        self.buf_size = torch.ones(num_candidates, requires_grad=True)

    def compute_buffered_delay(self, net_id, wire_delay_func, buf_delay_func):
        """
        计算含虚拟 buffer 的 net delay
        Compute net delay with virtual buffer

        delay = (1-α) · D_wire(L) + α · [D_wire(pL) + D_buf(s) + D_wire((1-p)L)]
        """
        idx = self._get_candidate_idx(net_id)
        if idx is None:
            return wire_delay_func(net_id)  # 不是候选net，原始delay

        a = torch.sigmoid(self.alpha[idx])  # sigmoid 确保 [0,1]
        p = torch.sigmoid(self.position[idx])
        s = self.buf_size[idx]

        L = get_wire_length(net_id)
        original_delay = wire_delay_func(net_id)
        buffered_delay = (wire_delay_func(net_id, length=p * L)
                         + buf_delay_func(s)
                         + wire_delay_func(net_id, length=(1 - p) * L))

        return (1 - a) * original_delay + a * buffered_delay

    def compute_buffer_area(self):
        """α * Area(s_buf) 总面积 / Total buffer area"""
        a = torch.sigmoid(self.alpha)
        areas = self._lookup_buffer_area(self.buf_size)
        return (a * areas).sum()

    def compute_discretization_loss(self):
        """推动 α 趋向 0 或 1 / Push α toward 0 or 1"""
        a = torch.sigmoid(self.alpha)
        return torch.min(a, 1 - a).sum()
```

---

## 11. 实验设计与评估

### 11.1 Benchmark

使用 DREAMPlace 自带的 ISPD 2015 benchmark 和 Fusion 使用的 CircuitNet-N28:

| Benchmark | Cells | Nets | 来源 |
|-----------|-------|------|------|
| superblue1-18 | 500K-2M | 500K-2M | ISPD 2015 (DREAMPlace 自带) |
| RISCY-a/b | 34K-54K | 36K-54K | CircuitNet-N28 |
| NVDLA-small | 338K | 353K | CircuitNet-N28 |
| OpenC910-1 | 808K | 818K | CircuitNet-N28 |

### 11.2 对照实验

| 实验编号 | 配置 | 目的 |
|---------|------|------|
| E0 | DREAMPlace 4.0 原始 | Baseline (placement only) |
| E1 | E0 + sizing (Fusion 复现) | Sizing 效果验证 |
| E2 | E0 + dual-flow net weighting (无 sizing) | μ 替换 criticality 的 placement 效果 |
| E3 | E1 + dual-flow (Route B) | **主实验**: sizing + dual-flow |
| E4 | E1 + dual-flow (Route A) | Route A vs Route B 精度对比 |
| E5 | E3 + ω-weighted legalization | ω 对 legalization 的效果 |
| E6 | E3 + differentiable buffer | 扩展实验 |

### 11.3 评估指标

| 指标 | 含义 | 工具 |
|------|------|------|
| TNS (ns) | Total Negative Slack | OpenSTA |
| WNS (ns) | Worst Negative Slack | OpenSTA |
| HPWL (um) | Half-Perimeter Wirelength | DREAMPlace |
| Power (mW) | Leakage Power | OpenSTA |
| Area (mm^2) | Total Cell Area | DREAMPlace |
| Runtime (s) | 总运行时间 | wall clock |

### 11.4 诊断指标 (Phase 0 验证)

| 指标 | 含义 | 判断标准 |
|------|------|---------|
| μ vs criticality Spearman ρ | 排序相关性 | < 0.9 说明有差异 |
| Top-10% 不一致率 | 高 μ arc 和高 criticality arc 的重叠率 | > 20% 说明值得做 |
| Route A vs Route B Spearman ρ | 近似精度 | > 0.9 说明 Route B 够用 |
| "假 critical" 比例 | slack=0 但 μ≈0 的 arc 占比 | > 5% 说明 μ 有独特价值 |

---

## 12. 风险与应对

| 风险 | 可能性 | 影响 | 应对 |
|------|--------|------|------|
| Fusion sizing 复现困难 | 中 | 高 | 先做 E2（不加 sizing），只做 dual-flow net weighting |
| Dual-flow 和 criticality 差异小 | 中 | 高 | Phase 0 先验证；差异小则转向 legalization |
| OpenTimer 接口不支持 arc-level slack | 中 | 中 | 检查 OpenTimer API；必要时改用 OpenSTA |
| CUDA kernel 数值不稳定 | 低 | 中 | atomicAdd 精度问题，用 double 或分层归约 |
| 大规模设计内存不足 | 中 | 中 | timing graph 用 CSR 稀疏格式，μ/ω 只存非零值 |

---

## 13. 文件清单与代码量估计

### 13.1 新增文件

```
dreamplace/ops/dual_flow/
├── __init__.py                          ~10 行
├── dual_flow.py          (主接口)       ~150 行
├── timing_graph.py       (数据结构)     ~200 行
├── route_b.py            (Bootstrap)    ~200 行
├── route_a.py            (精确求解)     ~200 行
└── src/
    ├── dual_flow_cuda.cu  (host调度)    ~150 行
    └── dual_flow_cuda_kernel.cu (kernel) ~200 行

dreamplace/ops/gate_sizing/
├── __init__.py                          ~10 行
├── sizing_objectives.py  (可微目标)     ~300 行
├── library_parser.py     (LUT解析)      ~200 行
└── src/
    └── sizing_cuda.cu    (GPU加速)      ~200 行

dreamplace/ops/buffer_insertion/         (Phase 6)
├── __init__.py                          ~10 行
└── differentiable_buffer.py             ~200 行
```

### 13.2 修改文件

```
dreamplace/
├── NonLinearPlace.py     (主循环)       ~100 行修改
├── PlaceObj.py           (目标函数)     ~80 行修改
├── PlaceDB.py            (数据结构)     ~50 行修改
└── configure.py          (配置)         ~20 行修改
```

### 13.3 总代码量估计

| 类别 | 行数 |
|------|------|
| 新增 Python | ~1300 行 |
| 新增 C++/CUDA | ~550 行 |
| 修改现有代码 | ~250 行 |
| 测试脚本 | ~200 行 |
| **总计** | **~2300 行** |

### 13.4 里程碑

| 里程碑 | 完成标志 | 代码量 |
|--------|---------|--------|
| M1: 环境就绪 | DREAMPlace baseline 跑通 | 0 |
| M2: Dual-flow 可用 | Route B 输出 μ/ω，通过守恒验证 | ~600 行 |
| M3: Sizing 可用 | 连续 size 变量可微优化 | ~700 行 |
| M4: 联合优化 | μ-weighted timing gradient 跑通 | ~300 行 |
| M5: Route A + GPU | CUDA kernel 通过精度验证 | ~550 行 |
| M6: 实验完成 | 所有对照实验结果齐全 | ~200 行 |

# Dual-Flow Guided Placement-Centered Optimization

## A Constraint-Dual Framework for Timing-Driven Placement, Legalization, and Beyond

## 1. Motivation

Timing-driven placement has made clear progress through three major lines of work:

- net weighting
- differentiable timing analysis
- path or pin-pair attraction

However, these approaches still share a common weakness: they directly design optimization signals, but rarely model the dual structure of timing constraints themselves.

In practice, this means current methods often answer:

- which net should get a larger weight?
- which pair should receive stronger attraction?
- which timing loss should be differentiated?

but do not explicitly answer:

- which timing constraints are truly exerting pressure at the current solution?
- how does that pressure propagate, branch, and merge on the timing DAG?
- how can the same timing signal remain meaningful across global placement, legalization, and later physical optimization?

This proposal argues that a better upper-level representation for timing-driven placement is not heuristic criticality, nor raw timing loss, but the dual-flow field induced by timing constraints.

---

## 2. Core Idea

Let the timing graph be a DAG \(G = (V, E)\). For each timing arc \((i, j)\), define the timing constraint:

\[
t_j - t_i \ge d_{ij}(x)
\]

where:

- \(x\) is the placement coordinate vector
- \(t_i\) is an arrival-like timing variable
- \(d_{ij}(x)\) is the arc delay, including cell and wire delay

Then timing-driven placement can be written as:

\[
\min_{x, t} \; L_{\mathrm{wl}}(x) + \lambda_d L_{\mathrm{den}}(x)
\]

subject to

\[
t_j - t_i \ge d_{ij}(x), \quad \forall (i, j) \in E
\]

\[
t_v \le T_v, \quad \forall v \in V_{\mathrm{sink}}
\]

Introduce Lagrange multipliers:

- \(\mu_{ij} \ge 0\) for timing arc constraints
- \(\nu_v \ge 0\) for endpoint timing constraints

The Lagrangian becomes:

\[
\mathcal{L}(x,t,\mu,\nu)
=
L_{\mathrm{wl}}(x) + \lambda_d L_{\mathrm{den}}(x)
- \sum_{(i,j)\in E}\mu_{ij}\bigl(t_j - t_i - d_{ij}(x)\bigr)
+ \sum_{v \in V_{\mathrm{sink}}}\nu_v (t_v - T_v)
\]

Taking stationarity with respect to \(t_i\) yields:

\[
\sum_{k:(k,i)\in E}\mu_{ki}
=
\sum_{j:(i,j)\in E}\mu_{ij}
+ \nu_i \mathbf{1}[i \in V_{\mathrm{sink}}]
\]

This means the optimal dual variables form a conserved flow on the timing DAG.

That flow tells us:

- where timing pressure originates
- how it propagates through shared prefixes and reconvergent cones
- which endpoints absorb final signoff pressure

This is the central object of the proposal.

---

## 3. Research Hypothesis

The key hypothesis is:

> The most appropriate upper-level representation for timing-driven placement is a dual-flow field over timing constraints, not heuristic scalar weights.

This dual-flow field has three attractive properties:

1. It is induced by the constrained optimization problem itself.
2. It obeys global flow conservation on the timing DAG.
3. It can be translated into multiple physical optimization actuators:
   - net weighting
   - pair weighting
   - node weighting for legalization
   - optional sizing priority

---

## 4. Proposed Method

The method contains three main modules.

### 4.1 Dual-Flow Extraction

Given the current placement and timing graph, estimate a timing dual-flow field:

\[
\hat{\mu} = \mathrm{DualFlow}(H_{\mathrm{timing}}, x)
\]

Two implementation routes are possible.

#### Route A: Optimization-based

Construct and solve an approximate dual problem or min-cost-flow-like relaxation directly on the timing DAG.

Advantages:

- clean theoretical grounding
- strongest optimization interpretation

Disadvantages:

- more engineering complexity
- requires careful approximation design

#### Route B: Bootstrapped approximation

Construct an approximate dual flow from existing timing data:

- critical paths
- arc/path usage counts
- endpoint slack
- path criticality

Then impose conservation-style normalization and back-propagation on the DAG.

Advantages:

- much easier to integrate into existing code
- ideal for proof-of-concept

Disadvantages:

- less theoretically pure

Recommended roadmap:

- start with Route B
- validate usefulness
- then move toward Route A

### 4.2 Dual-Flow to Placement Guidance

The dual flow is not used to replace strong local optimization primitives. Instead, it serves as a principled controller over them.

#### 4.2.1 Net-Level Guidance

Aggregate arc dual flow onto each net:

\[
w_n = \Psi_{\mathrm{net}}\bigl(\{\hat{\mu}_{ij} : (i,j)\in \text{arcs of net } n\}\bigr)
\]

Use this to replace heuristic timing-derived net weights in weighted wirelength.

#### 4.2.2 Pair-Level Guidance

Efficient-TDP experiments suggest that pair primitives are strong local actuators. Therefore, the goal is not to replace pair attraction, but to reweight it:

\[
w_{pq}^{\mathrm{pair}} = \Psi_{\mathrm{pair}}(\hat{\mu}, p, q)
\]

Intuition:

- pairs on high-flow arcs or shared bottlenecks receive stronger emphasis
- pairs that are merely symptoms rather than actual high-pressure structures receive less weight

This is a key design decision:

> dual flow should guide pair primitives, not replace them.

#### 4.2.3 Direction-Aware Scaling

Dual flow can be combined with local geometry to induce direction-aware guidance:

\[
w_{pq}^{x}, w_{pq}^{y}
=
\Psi_{\mathrm{dir}}(\hat{\mu}, \Delta x, \Delta y, \rho)
\]

where \(\rho\) denotes local density or congestion context.

This enables:

- x/y asymmetric pair emphasis
- local geometry-aware timing forces

without requiring a full rewrite of the main wirelength kernel.

### 4.3 Timing-Preserving Legalization

Timing structure formed during global placement is often degraded by legalization, because legalization usually minimizes total displacement with little timing awareness.

Define node-level pressure:

\[
\omega_i = \sum_{(k,i)\in E}\hat{\mu}_{ki} + \sum_{(i,j)\in E}\hat{\mu}_{ij}
\]

Then use \(\omega_i\) to bias legalization toward preserving important nodes and high-flow relative structures:

\[
L_{\mathrm{leg}}
=
\sum_i \omega_i \|x_i^{\mathrm{leg}} - x_i^{\mathrm{gp}}\|^2
+ \beta \sum_{(i,j)\in E_{\mathrm{hi-flow}}}
\left\|
(x_j-x_i)^{\mathrm{leg}} - (x_j-x_i)^{\mathrm{gp}}
\right\|^2
\]

This turns legalization from a purely geometric clean-up step into a timing-structure-preserving stage.

### 4.4 Optional Extension: Joint Placement and Sizing

If delay is written as \(d_{ij}(x,s)\), where \(s\) denotes cell size or drive strength, then the same dual flow enters:

\[
\frac{\partial \mathcal{L}}{\partial x}
\quad \text{and} \quad
\frac{\partial \mathcal{L}}{\partial s}
\]

This suggests a natural future extension where the same dual-pressure field guides:

- placement moves
- gate sizing priorities

This should be treated as a second-stage extension, not as the first core claim.

---

## 5. Why This Is Different from Prior Work

### Compared with DREAMPlace-style Net Weighting

Existing methods usually derive scalar net weights from slack or path criticality via heuristic mappings.

This proposal instead derives a pressure field from the dual of timing constraints themselves. The difference is:

- global consistency instead of independent scalar scores
- flow conservation instead of ad-hoc weighting
- shared timing causes emerge naturally rather than through repeated path counting

### Compared with Differentiable STA

Differentiable STA solves the problem of how to obtain timing gradients.

This proposal tackles a different question:

> what is the right upper-level variable for representing timing pressure?

The claim is that even if timing gradients are available, scalar criticality or raw timing loss is still not the most principled object. Dual flow is.

### Compared with Efficient-TDP

Efficient-TDP's pair primitive is a strong local executor.

This proposal does not seek to replace that primitive. Instead, it adds a more principled upper-level controller that can:

- guide net weighting
- guide pair emphasis
- persist timing structure into legalization
- potentially unify placement and sizing later

In short:

- Efficient-TDP provides a strong actuator
- dual flow provides a stronger pressure representation

---

## 6. ML-Compatible Variant

If machine learning is introduced, the most natural target is not coordinates, but dual-flow inference:

\[
q_{\phi}(H_{\mathrm{timing}}, x, \rho) \to \hat{\mu}
\]

Inputs:

- timing DAG features: slack, arrival, required, slew, fanout, level
- placement features: coordinates, local net span
- physical context: density and congestion maps

Outputs:

- arc-level dual pressure
- or a compressed edge-family-level dual pressure

In this formulation, ML is used for:

- amortized dual inference
- dual-flow denoising
- dual-to-actuator mapping

This is much more aligned with placement physics than directly learning placement coordinates.

---

## 7. Experimental Plan

### Phase 0: Feasibility Diagnostics

Goal:

- verify that dual flow contains more stable and more useful structure than heuristic criticality

Experiments:

- extract approximate dual flow on benchmark timing DAGs
- compare:
  - arc flow concentration
  - path overlap versus flow overlap
  - stability across refreshes
  - correlation with post-legalization timing degradation

If dual flow does not outperform heuristic criticality on these diagnostics, the direction should be reconsidered early.

### Phase 1: Timing-Aware Legalization

Goal:

- demonstrate downstream value with minimal change to the placer backbone

Baseline:

- standard Abacus legalization
- uniform node displacement weights

Test:

- dual-flow-weighted node importance
- optional preservation of top high-flow relative structures

Metrics:

- post-legalization WNS/TNS degradation
- total displacement
- legality
- runtime overhead

### Phase 2: Dual-Flow Net Weighting

Goal:

- replace heuristic timing-derived net weights

Baseline:

- current net weighting in Efficient-TDP or DREAMPlace-style timing placement

Test:

- dual-flow-derived net weights

Metrics:

- GP TNS/WNS
- post-legalization TNS/WNS
- convergence speed

### Phase 3: Dual-Flow-Guided Pair Emphasis

Goal:

- preserve pair primitives while improving their upper-level guidance

Baseline:

- original Efficient-TDP pair weighting

Test:

- dual-flow-based pair selection or pair reweighting

Metrics:

- GP timing
- post-legalization timing
- post-route timing if available
- timing versus runtime tradeoff

### Phase 4: Optional Placement + Sizing

This should be treated as thesis extension rather than first-paper scope.

---

## 8. Applicability to the Current Efficient-TDP / DREAMPlace Framework

This idea is compatible with the current framework, but not in the form of a full "spacetime placement engine".

### 8.1 Directly Applicable

#### A. Replace heuristic net weighting

The current timing refresh already has a stable insertion point for net weighting in:

- `dreamplace/NonLinearPlace.py`

The existing pipeline updates `placedb.net_weights` and copies them into the main weighted wirelength objective. This means the easiest first integration is:

- keep the backbone unchanged
- replace only the internal weight-generation logic with dual-flow-derived weights

#### B. Reweight pair guidance

The pair objective already exists in the current framework. This means dual flow can naturally guide:

- pair selection
- pair weighting
- pair prioritization

without rewriting the pair operator itself.

#### C. Legalization node weights

The legalization database and Abacus interface already expose `node_weights`. Therefore, a timing-aware legalization experiment is unusually easy to integrate.

### 8.2 Moderately Applicable

#### D. Direction-aware pair scaling

This can be implemented by modifying auxiliary timing forces, not necessarily the main wirelength kernel.

### 8.3 Not Recommended as a First Step

#### E. Full spacetime or pseudo-Riemannian placer rewrite

The current DREAMPlace/Efficient-TDP backbone is fundamentally Euclidean in its main optimization kernels. A full metric rewrite would be too invasive and too risky for first-stage validation.

---

## 9. Expected Contributions

For a realistic first paper, the strongest claims should be:

1. A dual-flow representation for timing pressure derived from timing constraints
2. Dual-flow-guided net and pair weighting that is more principled than heuristic criticality mappings
3. A timing-preserving legalization strategy that reduces GP-to-legalization timing collapse

Placement+sizing unification should remain an extension claim unless fully implemented.

---

## 10. Main Risks

### Risk 1

Approximate dual flow may collapse into another heuristic if not validated carefully.

Mitigation:

- do Phase 0 structural diagnostics first

### Risk 2

Dual flow may help more as a controller than as a direct GP QoR booster.

Mitigation:

- evaluate post-legalization and post-route consistency, not only GP terminal TNS

### Risk 3

Trying to replace strong pair primitives with dual-flow structure may reduce QoR.

Mitigation:

- explicitly keep pair primitives as executors
- use dual flow as guidance, not replacement

---

## 11. Final Positioning

This work should not be positioned as:

- a pure spacetime placement engine
- another differentiable timing loss
- a replacement for Efficient-TDP

It is better positioned as:

> a dual-pressure framework that unifies timing guidance across placement stages

More concretely:

- during global placement, it provides more principled timing guidance
- during legalization, it preserves high-pressure timing structure
- in future extensions, it may unify placement and sizing under a shared pressure field

---

## 12. Practical Summary

The most realistic implementation order is:

1. dual-flow diagnostics
2. timing-aware legalization
3. dual-flow net weighting
4. dual-flow-guided pair emphasis
5. optional sizing extension

This path keeps the work grounded in the current framework while preserving a strong research identity.

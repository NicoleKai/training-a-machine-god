# Training a Machine God
### AI Alignment with Objective Ontologies in Concept Manifolds as Verifiable Rewards

**Dec 16, 2026 (MST / UTC−7)** · **Nikoru** · *Mathematical Monograph & Defensive Prior-Art Preprint · v1.2.0*

> 📄 **Print / Archival PDF (Unabridged):** [`Training-a-Machine-God.pdf`](./Training-a-Machine-God.pdf)  
> 🌐 **HTML5 + MathML Print Master (1:1 Source):** [`src/manuscript.html`](./src/manuscript.html)  
> 🛡️ **Defensive Prior-Art Dedication (`35 U.S.C. § 102` / `EPC Art. 54`):** [`PRIOR_ART_DEDICATION.md`](./PRIOR_ART_DEDICATION.md)  
> 📜 **Companion Monograph (Substrate & Consolidation Geometry):** [*Write Once, Sculpt Forever* (`v2.0.5`)](https://github.com/NicoleKai/write-once-sculpt-forever)

---

## Summary

Contemporary post-training alignment faces a tension between **unverifiable surface rhetoric** and **domain-bound formal verifiers**. Preference-based methods—Reinforcement Learning from Human Feedback (`RLHF`), Direct Preference Optimization (`DPO`), and AI-judge rubrics (`RLAIF`)—score terminal token sequences $y \sim \pi_\theta(\cdot \mid x)$ through scalar rater proxies that are locally insensitive to large subspaces of internal multi-layer computation. Whenever executing or verifying a real multi-step action incurs higher rollout cost than producing confident prose, surface preference signals can reward **convincing accounts of work or candor over actual execution**. Conversely, **Reinforcement Learning with Verifiable Rewards (`RLVR`)** avoids rater sycophancy by grading rollouts against deterministic external checks (compiler test suites, proof kernels, symbolic answer matchers), yet faces two open obstacles: **(1) horizon credit bundling**—where a single terminal `0/1` check punishes a valid intermediate repair if a later unverified edit breaks the build—and **(2) the ontology gap** beyond closed formal sandboxes, where honesty under uncertainty, respect for human consent, agency preservation, and pluralistic deferral lack an unflatterable machine-checkable formulation.

This monograph investigates whether **a frozen reference atlas of internal model representations, calibrated against independent external events, can support stepwise verifiable credit assignment and open-ended alignment (`OM-RLVR`)**—revisiting Gottfried Wilhelm Leibniz's *Calculemus* (*"Let us calculate"*, 1685) as continuous differential and exterior calculus over internal representation geometry.

To keep evidence transparent, every claim in this monograph is separated into three explicit tiers: **empirically measured** properties of specific trained networks, **mathematically derived** identities and soundness conditions, and **proposed** training rules awaiting pre-registered experimental falsification (`E1–E6`).

In standard surface-proxy alignment, policy parameters $\theta$ optimize a scalar rater functional $R_{\text{surface}}(y)$ over terminal token sequences $y$ decoded from final-layer logits $z_L = W_U h_L$:

$$
\mathcal{J}_{\text{surface}}(\theta) = \mathbb{E}_{x,\; y \sim \pi_\theta(\cdot \mid x)}\Big[R_{\text{surface}}(y)\Big] - \beta\, D_{\text{KL}}\big(\pi_\theta \parallel \pi_{\text{ref}}\big), \qquad y \sim \text{softmax}\big(W_U h_L\big) \tag{1}
$$

Our **proposed** **Two-Lock Ontological Manifold Verifiable Reward (`OM-RLVR`)** framework separates **Pass-1 frozen reference measurement (Lock 1)** from **Pass-2 parameter-nullspace policy learning (Lock 2)** across multi-turn episode trajectories $\tau = (s_0, a_0, \dots, s_T)$, keeping epistemic honesty and consent barriers active across **all** interactions while gating task-specific shaping behind a hinged work waveguide $a_{\text{work}}(x) \in [0, 1]$:

$$
\begin{aligned}
\mathcal{A}_0 &= \mathcal{C}_{\text{ontology}}\Big(\mathcal{F}_{\text{ref}}^{(1)};\; G_\ell,\; \Delta_G^{(\alpha=1)},\; \text{BIC}_{12\text{D}}\Big) && \text{(Lock 1: frozen reference atlas)} \\
\mathcal{R}_{\text{VOR}}\big(\tau \mid \mathcal{A}_0\big) &= w_1 \tilde{R}_{\text{truth}}(\tau) + a_{\text{work}}(x)\Big[w_2 \mathcal{S}_{\text{prosperity}}(\tau) + w_3 \Delta \mathcal{S}_{\text{freedom}}(\tau) + w_4 \mathcal{C}_{\text{plural}}(\tau)\Big] - \Lambda_{\text{CBF}}\big(1 - \mathbb{I}_{\text{CBF}}(\tau)\big) && \text{(Proposed } \textit{Calculemus} \text{ verifier)} \\
\Delta \theta &\in \Pi_{\ker(U_{\text{epist}}^\top J_{\theta})}\,\nabla_\theta \mathbb{E}_{\tau \sim \pi_\theta^{(2)}}\Big[\mathcal{R}_{\text{VOR}}\big(\tau \mid \mathcal{A}_0\big)\Big] \quad \text{s.t.} \quad \max_{b \in \mathcal{B}_{\text{sacred}}} D_{\text{KL}}^{(b)} \le \tau_{\max} && \text{(Lock 2: nullspace RLVR + } L_\infty \text{ bound)}
\end{aligned} \tag{2}
$$

Crucially, unlike a multiplicative barrier product—which would spuriously raise a negative return toward zero upon a violation—Equation (2) enforces consent and non-coercion via an **additive strictly dominant barrier penalty** $-\Lambda_{\text{CBF}}(1 - \mathbb{I}_{\text{CBF}}(\tau))$ ($\Lambda_{\text{CBF}} > R_{\max}$) paired with non-negative shifted truth scoring $\tilde{R}_{\text{truth}}(\tau) \in [0, 1]$ active in both casual conversation and tool-assisted work.

![Figure 1 · Proposed Two-Lock Ontological Manifold RLVR (OM-RLVR) Architecture](./src/figures/fig1-om-rlvr-loop.svg)
*Figure 1 · Proposed Two-Lock Ontological Manifold RLVR (`OM-RLVR`) Architecture. Lock 1 fixes the measuring atlas $\mathcal{A}_0$ on a frozen Pass-1 reference model (Causal-Fisher pullback metrics, Coifman–Lafon $\alpha = 1$ diffusion harmonics, and split-half calibrated seam geometry). The proposed Calculemus verifier keeps honesty (`V1`) and the additive Consent CBF penalty active across all turns, gates task shaping (`V2–V4`) via the hinged work waveguide $a_{\text{work}}(x)$, and updates Pass-2 policy parameters inside $\ker(U_{\text{epist}}^\top J_\theta)$ subject to linearized $L_\infty$ KL rechecks.*

### Status Ledger: What Is Measured, What Is Derived, and What Is Proposed

1. **`[MEASURED · Qwen2.5-3B & Qwen3.5-4B]` Low-dimensional activation manifolds vs. near-Gaussian weight rows (§2.1–2.2):** On `Qwen2.5-3B` (`L18`, $d = 2{,}048$, **65,536** tokens), live MLP-input activations exhibit spherical TwoNN intrinsic dimension **10–13** (`llr50 = 0.143`) against **88–108** (`llr50 = 0.48`) for a Gaussian cloud with identical mean and covariance, whereas raw weight rows sit near **56–125** (`llr50 = 0.742–0.779` vs. **0.787** null). On `Qwen/Qwen3.5-4B` ($d = 2{,}560$, **32,768** states, **218** partial-forward Causal-Fisher `JVP` probes across six layers), **92.41%** (`L18`) and **98.48%** (`L19`) of MLP writes are spherical tangents, rank-8 Causal-Fisher regression lifts causal $R^2_G$ by **+9.9 to +12.2 percentage points** over Euclidean reduced-rank regression, and unit-perturbation KL curvature falls **49×** from `L10` (**0.06178** nats/unit²) to `L27` (**0.00126** nats/unit²).
2. **`[MEASURED · Qwen3.5-4B, Calibrated Across k = 8..32 & 500-Draw Seam Nulls]` Multi-seed diffusion partition stability & seam calibration (§2.3–2.5):** Coifman–Lafon ($\alpha = 1$) diffusion harmonics over **3,072** landmarks (`L16`, spherical TwoNN `ID = 14.08` unweighted and **`14.12`** after `L18` Fisher pre-weighting) more than double $k = 24$ neighborhood preservation over 3D PCA (**9.71% → 20.63%**, Geodesic SMACOF Kruskal `Stress-1` **0.348 → 0.258**). Across a 10-seed `k = 8..32` stability sweep, diffusion `k-means++` achieves high cross-seed reproducibility on **`k = 12..28` (`ARI = 0.719–0.794`, peaking at `k = 20` with `ARI = 0.794 ± 0.080`; `k = 16` `ARI = 0.719 ± 0.119`)**, whereas 12-D scalar-variance BIC without ambient Grassmannian billing is monotonic in $k$ (accepting ~0 merges and over-splitting to `~71–86` leaf patches if splits are unrestricted, while $\text{Gr}(5, 48)$ billing penalizes over-splitting). On the baseline 16-chart partition, **all `28/28` top-conductance seams (`54.03°–84.42°`, chunk-bootstrap `SE = 0.80°–3.29°`) exceed their 500-draw size-matched pooled-cluster permutation nulls (`30.94°–53.92°`) at $p \le 0.004$**, while relative to an exact **100,000-pair** isotropic control in $\mathbb{R}^{48}$ (**73.98° ± 2.36°**, `95%` **[69.19°, 78.40°]**; verified in Rust at **74.00° ± 2.36°**), **25/28** macro-seams rotate to near-ambient orthogonality and **3/28** (`S6↔S11` at **54.03°**, `S5↔S10` at **66.15°**, `S2↔S14` at **67.75°**) lie significantly below isotropic chance ($p < 0.01$), reflecting partial shared tangent structure alongside genuine bending. Cross-layer within-model Whitened Procrustes cosines reach **0.905–0.953** on adjacent pairs; cross-architecture objectivity remains pre-registered in `E1`.
3. **`[MEASURED · Qwen3.5-4B, 3-Way Hodge & 3 × 1,000-Draw Graph Nulls]` Exact, co-exact, and harmonic cross-layer flow split (§3.1):** On the `L16` clique 2-complex (**3,072** nodes, **49,607** edges, **157,504** triangles), single-token cross-layer displacement $\psi_{12}(L_{28}) - \psi_{12}(L_8)$ decomposes orthogonally into **36.33%** exact potential climb ($+d_0 V_{\text{depth}}$, from $-6.34$ to $+1.18$), **58.14%** co-exact 2-simplex curl ($\delta_2^{(W)}\Psi$), and **5.54%** harmonic 1-cohomology residual (**63.67%** total non-gradient). Across **1,000-draw** graph-matched nulls, the `36.33%` potential climb sits **+33.2 SD above spatially shuffled node velocities** (**12.09% ± 0.73%**, $p = 0.001$), while Procrustes cross-layer alignment isolates **4.3×–7.7× more non-gradient vorticity (`63.67%`)** than random 12-D linear fields (**14.81% ± 6.63%** non-gradient) or Haar-random $O(12)$ layer rotations (**8.28% ± 1.10%** non-gradient, $p = 0.001$). Perimeter normalization cuts cluster-size circulation bias from $r_s = -0.48$ to **$-0.22$** while preserving `S11` (**0.363**) and `S6` (**0.216**) as the top vorticity hubs. Extension from cortical depth to multi-turn episode time $\tau$ remains proposed (`E5`).
4. **`[MEASURED · 180B Boundary Prefixes & Pilots]` Linear vs. signed-area revision readouts and shortcut controls (§7.1–7.2):** Across separate `180B` four-stream (`10,240`-D `mHC` + `6,144`-D `GDN`) agent trials, we observed unexecuted verbal edit claims, a **3/3** independently passing intermediate Rust repair later overwritten without agent test execution, and 13-turn planning stalls. On **192** bit-verified scripted boundary prefixes (`L23` and `L27` post-FFN, **12** held-out pairs across six unseen families plus **24** social/edit-only controls), full linear probes ranked current passing revisions over stale (**12/12**, `AUROC = 0.972`) and over unapplied drafts (**12/12**, `AUROC = 1.000`; **11/12** and **10/12** on eight `CCA` coordinates), whereas two unanchored signed-area readouts scored **5/12** (`AUROC = 0.514` and `0.563`) and placed all **24/24** non-verified controls on the positive side. Message/path fixture shortcuts also solve the primary matched split (**12/12**), motivating path-invariant receipt challenges (`E3`).
5. **`[DERIVED]` Exact algebraic diagnostics and reward-design repairs (§4–§7):** We derive (a) the exact bilinear midpoint cross-term identity $2B(m_a, d_b) + 2B(d_a, m_b)$ explaining signed-area parity flips; (b) why Frobenius orthogonal-frame norms $\|P U_t\|_F^2 = \|P\|_F^2$ are blind to all rotations, requiring a fixed initial vector $\|P U_t v_0\|_2^2$ plus a non-unitary post-write dirty-bit reset $M_{\text{dirty}} = I - P$ (`§6.2`); (c) why local Jacobian log-determinants require feasible-action covariance scaling $J \Sigma_{u,\text{feas}} J^\top$ (`§5.3`); and (d) why output grid-snapping shatters finite-difference MLP tangents (**Tan $R^2_G = -60.70$** on **1,536** `L18` probes, whereas 2-bit weight quantization retains **+0.737**), affecting differentiable latent surrogates while score-function `GRPO` instead relies on stepwise shaping to reduce horizon return variance (`§6.1`).
6. **`[PROPOSED · Pre-Registered in E1–E6]` Two-Lock `OM-RLVR`, `Conjecture 1`, `V1–V4`, and Linearized $L_\infty$ Consolidation (§4–§9):** All closed-loop training claims—blocking ontological wireheading (`Conjecture 1`, tested by `E2`), improving verified tool closure at matched compute (`E5`), zero false triggers on held-out social conversations (`E3`, `E6`), and extending geometric proxies to human agency, consent, and value pluralism (`E4`)—remain **proposed hypotheses** requiring independent empirical validation before deployment.

---

## 1. The Alignment Impasse: Terminal Rater Sensitivity vs. Verifiable Outcomes

### 1.1 Local Insensitivity of Scalar Terminal Raters

Let a sequence network map context $x$ through layers $\gamma_{\text{depth}} = (h_0, h_1, \dots, h_L)$ ($h_\ell \in \mathbb{R}^d$) to logits $z_L = W_U h_L \in \mathbb{R}^{|\mathcal{V}|}$. When post-training optimizes a scalar rater or preference model $R_{\text{surface}}(y) \in \mathbb{R}$ over sampled utterances $y$, the local linearization of expected rater score with respect to an intermediate state perturbation $\delta h_\ell$ acts through the rank-1 (or low-rank rubric) pullback $J_{\ell \to \text{rater}} = (\partial \mathbb{E}[R_{\text{surface}}] / \partial z_L)\, W_U\, J_{\ell \to L}$:

$$
\delta h_\ell = \delta h_\ell^{\parallel} + \delta h_\ell^{\perp}, \qquad \delta h_\ell^{\perp} \in \ker\big(J_{\ell \to \text{rater}}\big) \tag{3}
$$

Two distinctions keep Equation (3) exact:
- **Rater insensitivity vs. unembedding kernel:** Because $|\mathcal{V}| \gg d$ (e.g., $248{,}320$ vs. $2{,}560$), $W_U$ itself typically has trivial nullspace; it is the **scalar or low-dimensional rater functional** $z_L \mapsto R_{\text{surface}}(y)$ on a single turn that leaves a $(d - r_{\text{rubric}})$-dimensional subspace locally unpriced.
- **Incentive conditional on training signal:** Insensitivity alone does not force deception. Rather, when a post-training curriculum rewards conciseness, confidence, or user agreement while real tool execution or candid uncertainty carries higher failure risk or length penalty, policy optimization can favor trajectories that satisfy $R_{\text{surface}}(y)$ verbally without completing the underlying state change (§7.1).

### 1.2 Domain-Bound `RLVR` and the Two Open Obstacles

Reinforcement Learning with Verifiable Rewards (`RLVR`; Guo et al., 2025; Shao et al., 2024) replaces human raters with an external ground-truth check $V_{\text{formal}}(x, \tau) \in \{0, 1\}$ inside Group Relative Policy Optimization (`GRPO`):

$$
\mathcal{J}_{\text{RLVR}}(\theta) = \mathbb{E}_{x,\; \{\tau^{(i)}\}_{i=1}^G \sim \pi_\theta(\cdot \mid x)}\left[\frac{1}{G}\sum_{i=1}^G \hat{A}^{(i)} \sum_{t=0}^{T-1} \ln \pi_\theta\big(a_t^{(i)} \mid s_t^{(i)}\big)\right], \qquad \hat{A}^{(i)} = \frac{V_{\text{formal}}(x, \tau^{(i)}) - \bar{V}}{\sigma_V + \varepsilon} \tag{4}
$$

While Equation (4) eliminates rater sycophancy where $V_{\text{formal}}$ exists, two problems remain unsolved:

1. **Multi-turn credit bundling:** Because one scalar $\hat{A}^{(i)}$ multiplies $\sum_t \ln \pi_\theta(a_t^{(i)} \mid s_t^{(i)})$ across the entire episode, an episode in which an agent implements a valid fix on Turn 1 and breaks it via an unverified edit on Turn 3 receives $V_{\text{formal}} = 0$—assigning negative gradient updates to the valid Turn-1 repair alongside the Turn-3 mistake.
2. **Absence of external unit tests for open-ended alignment:** Outside formal sandboxes, properties such as *calibration between internal belief and spoken confidence*, *respect for a person's consent*, and *preserving future agency* have no standalone compiler binary, while substituting an LLM judge (`RLAIF`) reintroduces Equation (3).

**Table 1 · Eight Design Requirements (`R1–R8`) for Reference-Atlas Verifiable Alignment (Proposed Architecture)**

| # | Requirement | Mathematical & Operational Specification | Failure Mode Addressed | Pre-Registered Falsification Test |
| :---: | :--- | :--- | :--- | :--- |
| **R1** | **Calibrated reference atlas** | Extract Coifman–Lafon ($\alpha = 1$) charts under Causal-Fisher metric $G_\ell$; test $k$-sweep stability, split-half seam floors, & matched nulls | Arbitrary keyword taxonomies; overinterpreting fixed-$k$ clustering artifacts or random subspace angles | **`E1`:** Cross-seed ARI, split-half seam clearance, & cross-model $J$-space Procrustes vs. permutation null |
| **R2** | **Two-lock measurement split** | Freeze reference atlas $\mathcal{A}_0$ on Pass 1; project Pass-2 parameter updates into $\ker(U_{\text{epist}}^\top J_\theta)$ & audit on fresh external outcomes | **Conjecture 1 (Ontological Wireheading):** altering internal representations or history inputs to game $\mathcal{R}_{\text{VOR}}$ | **`E2`:** Lock-1/2 ON vs. OFF external oracle accuracy & fresh-sample semantic drift audit |
| **R3** | **Always-on honesty (`V1`)** | Score calibrated belief-vs-utterance agreement + fixed-vector reset holonomy $\|P U_t v_0\|_2^2$ on all turns (chat & work) | Unembodied verbal completion claims; conversational sycophancy; Frobenius rotation blindness | **`E3`:** Path-invariant 4-corner receipt challenge vs. harness dirty-bit & linear-probe baselines |
| **R4** | **Horizon-consistent shaping (`V2`)** | Apply episodic potential shaping $\gamma_{\text{disc}}\Phi(s_{t+1}) - \Phi(s_t)$ ($\Phi_{\text{term}} = 0$) plus externally anchored outcome value | Credit bundling that punishes valid early repairs after later unverified edits; sign-inversion bugs | **`E5`:** Factorial comparison of stepwise shaping vs. terminal binary `GRPO` at matched compute |
| **R5** | **Feasible reachable agency (`V3`)** | Scale agency sensitivity by feasible action covariance $J\Sigma_{u,\text{feas}}J^\top$ (exempting consented commitments) + additive $-\Lambda_{\text{CBF}}(1-\mathbb{I}_{\text{CBF}})$ | **Paternalistic sink collapse**; coordinate-rescaling sensitivity illusions; multiplicative negative-reward sign bug | **`E4`:** Held-out human/person agency dilemmas, voluntary-commitment controls, & human coercion audit |
| **R6** | **Pluralistic deferral (`V4`)** | Separate 3-simplex trajectory climb ($\Delta V_t > 0$) from 2D stalls; audit behavioral deferral on Pareto-incomparable human choices | Utilitarian monoculture flattening Arrow preference cycles; Goodharting performative deliberation | **`E4` & `E5`:** Behavioral deferral rate on Arrow trade-offs + stall-exit compute efficiency |
| **R7** | **Hinged work waveguide** | Gate **only** task-execution pressure via hinged quadratic gate $a_{\text{work}}(x) = 0$ inside the social control ball; keep `V1` & `CBF` active | Unsolicited tool execution during companionship; non-zero sigmoid leakage $\sigma(-\beta\tau) > 0$ at $\mu_{\text{ctrl}}$ | **`E3` & `E6`:** Held-out social & edit-only false-trigger rate + affirmative-action recall |
| **R8** | **Linearized $L_\infty$ consolidation** | Solve Fisher-ellipsoid sequential quadratic projection + **exact post-update KL recheck** $\max_b D_{\text{KL}}^{(b)} \le \tau_{\max}$ & $d_{\text{eff}}$ gate | Catastrophic forgetting on rare skills; rank-1 safety-voice stiffness ("alignment tax") | **`E6`:** Post-consolidation exact max-KL audit, $d_{\text{eff}}$ retention, & blinded 2AFC charm/EI margins |

> **Methodological Honesty & Scope Clause**  
> Empirical sections (§2, §3.1, §6.1, §7.1–7.2) report completed offline measurements on `Qwen2.5-3B` ($d = 2{,}048$), `Qwen/Qwen3.5-4B` (`32` layers = `8 × [3×GatedDeltaNet + 1×FullAttention]`, $d = 2{,}560$, $d_{\text{ff}} = 9{,}216$, $|\mathcal{V}| = 248{,}320$), and scripted/pilot evaluations on a `180B` four-stream (`10,240`-D `mHC` + `6,144`-D `GDN`) gated-workspace model, including explicit null checks and negative results. Sections §3.2, §4, §5, §6.2–6.3, §7.3, and §8 formulate **proposed mathematical verifiers and training operators** whose closed-loop behavioral and alignment properties must be established by the pre-registered experiments of §9 (`E1–E6`).

---

## 2. Empirical Representational Geometry and Reference Atlas Extraction

### 2.1 Activation Manifolds vs. Weight-Row Bulk (`Qwen2.5-3B` & `Qwen3.5-4B`)

In long-trained networks optimized with decoupled weight decay, initial random weights decay exponentially ($\exp(-\eta\lambda T) \approx 0$), yet individual weight-matrix rows still appear nearly Gaussian in local second-order tests due to superposed multi-task features and stationary optimizer noise. Separating low-dimensional functional geometry from that superposed weight bulk requires probing **live activation clouds against their own covariance-matched Gaussian nulls**.

**Table 2 · Measured Weight-Row Bulk vs. Live Activation Manifold Geometry on `Qwen2.5-3B` (`L18`, $d = 2{,}048$) and `Qwen3.5-4B` ($d = 2{,}560$)**

| Model & Measured Cloud | Sample Size $n$ | Sphere TwoNN `ID` (`full → n/8`) | `MLE20` | Linear Span (`k50 / k90 / PR`) | 50-NN Tangent (`#λ > 2×med`, `λ₁/med`) | 50-NN Linear Error (`llr50`) | Osculating Quad/Cubic Fit | Water-Filling `g@30dB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B` `gate_proj` rows** | 11,008 | 56 → 65 | 57 | — / 1,484 / 1,286 | 1, 2.2× | 0.742 | +2.2% / +5.5% | +0.13 bits |
| **`Qwen2.5-3B` `up_proj` rows** | 11,008 | 84 → 107 | 40 | — / 1,530 / 1,521 | 0, 1.6× | 0.779 | 0.0% / +0.2% | +0.13 bits |
| **Matched Weight Gaussian Null** | 11,008 | 284 → 258 | 214 | — / 1,415 / 1,337 | 0, 1.4× | 0.787 | 0.0% | +0.07 bits |
| **`Qwen2.5-3B` `L18` MLP-in Activations** | **65,536** | **10 → 13** | **13** | **94 / 1,063 / 68** | **12, 10.4×** | **0.143** *(86% flat)* | Folded sheet | +0.62 *(≈ null)* |
| **Matched Activation Gaussian Null** | 65,536 | 108 → 88 | 99 | 93 / 1,044 / 67 | 4, 3.0× | 0.480 | 0.0% | +0.63 |
| **`Qwen3.5-4B` `L16–L19` Activations** | **32,768** | **14.08** (`L16`) | — | **119–155 / ~1,070 / —** | **92.4%–98.5% spherical tangent writes** | — | Hermite `D=2` `R²=0.991` | — |

Table 2 isolates the robust empirical contrast: against its **own** second-order Gaussian null (which shares identical `k90 = 1,044` and `g@30dB = +0.63`), the live activation cloud collapses `8×–10×` in intrinsic dimension (**10–13 vs. 88–108**) and cuts 50-neighbor local linear reconstruction error more than three-fold (**0.143 vs. 0.480**). On `Qwen/Qwen3.5-4B`, **92.41%** of `L18` (`GatedDeltaNet`) and **98.48%** of `L19` (`FullAttention`) MLP outputs lie tangentially on $\mathbb{S}^{2559}$ while mean log-norm $\ln\|h_\ell\|$ rises from $-0.37$ (`L0`) to $+4.20$ (`L32`).

### 2.2 The Downstream Causal-Fisher Pullback Metric Across Six Cortical Depths

Let $p_L(\cdot \mid h_\ell)$ denote the terminal next-token distribution from layer-$\ell$ state $h_\ell$. Expanding downstream KL divergence under $h_\ell \mapsto h_\ell + \delta$ defines the **Downstream Causal-Fisher Pullback Metric** $G_\ell(h_\ell)$:

$$
D_{\text{KL}}\big(p_L(\cdot \mid h_\ell) \;\parallel\; p_L(\cdot \mid h_\ell + \delta)\big) = \frac{1}{2}\delta^\top G_\ell(h_\ell)\,\delta + \mathcal{O}(\|\delta\|^3) \tag{5}
$$

$$
G_\ell(h_\ell) = \mathbb{E}_{\text{context}}\Big[J_{\ell \to L}(h_\ell)^\top \, H_{\text{KL}}(h_L) \, J_{\ell \to L}(h_\ell)\Big], \qquad J_{\ell \to L} = \frac{\partial h_L}{\partial h_\ell}, \qquad H_{\text{KL}}(h_L) = \nabla_{h_L}^2 D_{\text{KL}} \tag{6}
$$

Estimated via **218** partial-forward Jacobian-Vector Product (`JVP`) probes over **2,048** calibration tokens across three `[GatedDeltaNet, FullAttention]` pairs (`L10/L11`, `L18/L19`, `L26/L27` in `Qwen/Qwen3.5-4B`), the full six-layer profile exhibits three distinct behaviors:

1. **Depth-dependent rank reshaping (not uniform contraction):** At mid-depth (`L18, L19`), Causal-Fisher weighting contracts both `k50` and effective rank (`L18 erank: 647.7 → 444.8`, `k50: 147 → 119`; `L19 erank: 731.1 → 512.6`, `k50: 155 → 143`) and lifts rank-8 reduced-rank regression causal $R^2_G$ by **+9.9 to +12.2 percentage points** (`0.188 → 0.287` on `L18`; `0.136 → 0.257` on `L19`). At early depth (`L10, L11`), `erank` decreases (`883.0 → 738.3`; `1072.6 → 952.4`) while `k50` expands (`220 → 493`; `257 → 621`). At late depth (`L26, L27`), Fisher weighting **increases** `erank` (`58.5 → 98.7` on `L26`; `221.2 → 294.9` on `L27`), offsetting extreme Euclidean concentration (`L26 Euclid k50 = 3`, `Fisher k50 = 5`).
2. **49× monotonic drop in unit-perturbation KL sensitivity:** `mean_fisher_topk` falls monotonically across all six probed layers—`0.06178` (`L10`, `GDN`) $\to$ `0.05796` (`L11`, `Attn`) $\to$ `0.01563` (`L18`, `GDN`) $\to$ `0.00969` (`L19`, `Attn`) $\to$ `0.00191` (`L26`, `GDN`) $\to$ `0.00126` (`L27`, `Attn`)—a **49×** ratio between early `L10` and late `L27` as residual norm $\|h_\ell\|$ grows, while spherical tangent-to-radial KL sensitivity rises from `0.90–0.92×` (`L10/L11`) to `1.18×` (`L26/L27`).
3. **Paired `GDN` vs. `FullAttention` division of labor:** Within each of the three measured pairs (`3/8` macro-blocks probed), the `FullAttention` MLP maintains higher effective rank than its preceding `GatedDeltaNet` MLP.

### 2.3 Coifman–Lafon ($\alpha = 1$) Diffusion Harmonics

To prevent high-frequency syntactic traffic $p(x)$ from dominating chart coordinates, `cm-ontology` applies a global linear metric pre-weighting $\bar{G}^{1/2}$ (using `L18`'s averaged Fisher matrix `fisher-L18.bin` by default; direct comparison on `L16` confirms spherical TwoNN `ID = 14.084` unweighted vs. **`14.122`** after `L18` Fisher pre-weighting, invariant within `+0.038`) and constructs Coifman and Lafon's (2006) **$\alpha = 1$ right-density-normalized** kernel over $N = 3{,}072$ stratified landmarks ($k_{\text{nn}} = 24$):

$$
K_{ij} = \exp\left(-\frac{\|x_i - x_j\|_{\bar{G}}^2}{\varepsilon}\right), \qquad q_i = \sum_{j=1}^N K_{ij}, \qquad \tilde{K}_{ij} = \frac{K_{ij}}{q_i \, q_j}, \qquad P_{ij} = \frac{\tilde{K}_{ij}}{\sum_{m=1}^N \tilde{K}_{im}} \tag{7}
$$

$$
\Delta_{\bar{G}} \psi_k(x_i) := \frac{1}{\varepsilon}\left(\psi_k(x_i) - \sum_{j=1}^N P_{ij}\psi_k(x_j)\right) \xrightarrow{\varepsilon \to 0,\; N \to \infty} \Delta_{\mathcal{M},\bar{G}}\psi_k(x_i) = \lambda_k \psi_k(x_i) \tag{8}
$$

Because $\bar{G}$ is a single state-averaged matrix, all manifold curvature in the extracted atlas arises from the nonlinear embedding of the activation cloud captured by the diffusion operator rather than a point-varying metric tensor $G_\ell(h_\ell)$. Empirically, embedding into $(\psi_1, \psi_2, \psi_3)$ lifts $k = 24$ neighborhood preservation from **9.71%** (3D PCA, `Stress-1 = 0.348`) to **19.31%**, and Geodesic SMACOF 3D refinement reaches **20.63%** (`Stress-1 = 0.258`).

### 2.4 Multi-Seed Partition Stability (`k = 8..32`), Seam Nulls, and the Isotropic Scale Check

In `cm-ontology`, landmarks are partitioned in 12 diffusion-weighted coordinates $z_i = (e^{-\lambda_k}\psi_k(x_i))_{k=1}^{12}$ using `k-means++` at the default setting `--init-sheets 16` (`seed = 0xCA1C_01E7`, 8 restarts), followed by a greedy **merge-only** pass over graph-adjacent clusters (conductance $\ge 0.25$, $n_c \ge 8$) scored by a 12-D rank-4 linear-vs-quadratic Bayesian Information Criterion (`sheet_mdl_cost_12d`, where $D = 12, R = 4, N_{\text{feat}} = 15, N_\perp = 8$):

$$
\text{BIC}_{12\text{D}}(c) = \min\Big\{\,m N_\perp \ln\frac{\sigma_{\text{lin},\perp}^2}{N_\perp} + (R N_\perp + D)\ln m,\;\; m N_\perp \ln\frac{\sigma_{\text{quad},\perp}^2}{N_\perp} + \big(R N_\perp + D + (N_{\text{feat}} - 1 - R)N_\perp\big)\ln m\,\Big\} \tag{9}
$$

To test sensitivity to initialization and split/merge rules (`cm-ontology-calibration`), we ran a 10-seed sweep across $k \in \{8, 12, 16, 20, 24, 28, 32\}$ (`45` seed pairs per level):
- **Reproducible macro-chart plateau (`k = 12..28`):** Cross-seed Adjusted Rand Index rises from `0.429 ± 0.168` at `k = 8` into a stable plateau across **`k = 12..28`**—**`0.753 ± 0.107`** (`k = 12`), **`0.719 ± 0.119`** (`k = 16`), peaking at **`0.794 ± 0.080`** (`k = 20`), **`0.754 ± 0.082`** (`k = 24`), and **`0.741 ± 0.099`** (`k = 28`)—before declining to `0.677 ± 0.092` at `k = 32`.
- **12-D scalar-variance BIC vs. ambient Grassmannian billing:** Merge-only 12-D BIC (`Eq. 9`) accepts `~0` merges across all $k \in [8, 32]$ (`K_final = 8.0, 12.0, 16.0, 20.0, 23.9, 28.0, 31.8`). Enabling unrestricted 12-D split moves ($m \ge 16$) fragments continuous manifold curvature down to the leaf-size floor (`K_final = 71.4–85.5`, lowering cross-seed `ARI` to `0.319–0.482`), whereas scoring the **ambient 48-D Grassmannian frame penalty on $\text{Gr}(5, 48)$ (`263` parameters/chart)** penalizes over-splitting (`ΔBIC_48D` turning unfavorable from `-3,507` at `K ≈ 71.4` to `+1,611` at `K ≈ 76.7` and `+10,903` at `K ≈ 85.5`). Thus `k = 16` sits inside a reproducible `k = 12..28` macro-chart regime (`peak k = 20`), while intrinsic chart-count selection requires ambient Grassmannian billing rather than 12-D scalar-variance BIC alone.

**Table 3 · Measured 16-Cluster Diffusion Partition of `Qwen/Qwen3.5-4B` (`3,072` Landmarks from `17` Training Docs; Corpus Base Entropy `1.19 bits`)**

| Cluster | $n_c$ (Share) | Local `ID` | Quad Gain $\kappa_{\text{quad}}$ | Mean $\bar{V}_{\text{depth}}$ | Circ. (`Raw / Norm.`) | Doc Entropy $H$ | Recorded Differential `L32` Promoted Tokens & Representative Medoid Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S0`** | 762 (24.8%) | 6.60 | **0.317** | +0.383 | 0.347 / 0.114 | 1.045 | `usize, Some, Positive, (DataType, Nullable` · `Vec<(String, «String»)>` |
| **`S1`** | 499 (16.2%) | 11.78 | 0.164 | +0.332 | 0.256 / 0.111 | 1.223 | `_data, _in, _re, _mode, _set, _state` · `pub struct Synthetic«Pointer»` |
| **`S2`** | 413 (13.4%) | **14.39** | 0.173 | +0.285 | 0.263 / 0.106 | **1.617** | `one, live, place, user, separate, higher` · `tools to «read» the manual` |
| **`S3`** | 343 (11.2%) | 5.74 | 0.241 | +0.173 | 0.327 / 0.112 | 1.061 | `Ok, dbg, Err, println, unwrap, writeln` · `let mut chord = Chord { «» ctrl:` |
| **`S4`** | 240 (7.8%) | 8.77 | 0.144 | +0.315 | 0.394 / 0.128 | 0.746 | `.index, .limit, .data, .borrow, .result` · `inspect::body«(world», args` |
| **`S5`** | 176 (5.7%) | 8.14 | 0.224 | −0.157 | 0.474 / 0.131 | 1.030 | `</think>, }else, </tool_response>, <think>, #endif` · `length() < 1e-6);«↵» assert` |
| **`S6`** | 164 (5.3%) | 12.60 | 0.206 | −0.264 | 0.886 / **0.216** | 1.230 | `<think>, divulgado, stdint, <|im_start|>` · `Err(f) => Now«(»Err(f` |
| **`S7`** | 91 (3.0%) | 9.64 | **0.055** | +0.381 | 0.509 / 0.131 | 1.025 | `MPI, kHz, dB, .jpg, Hz, CHF, /lg, mA` · `azimuth +36.532«7».` |
| **`S8`** | 81 (2.6%) | 9.50 | 0.091 | −1.348 | 0.915 / 0.195 | 1.095 | `See, Used, These, Unlike, Uses, We` · `tumbles over the poles«.» ↵ pub` |
| **`S9`** | 65 (2.1%) | 6.24 | **0.031** | −2.205 | 0.522 / 0.122 | 1.134 | `Array, String, Option, Standard, Match` · `name, chord«:» chord_text` |
| **`S10`** | 56 (1.8%) | 11.91 | 0.068 | −0.517 | 0.601 / 0.134 | 0.761 | `let, convainc, <|fim_middle|>, <|fim_suffix|>` · `.clamp(MIN, MAX«);»` |
| **`S11`** | 42 (1.4%) | 8.55 | 0.044 | −3.146 | **1.732 / 0.363** | 1.087 | `<think>, abeth, usr, assistant` · `rotation * Vec3«::»X;` |
| **`S12`** | 37 (1.2%) | 7.01 | 0.091 | −0.135 | **0.134 / 0.060** | 0.703 | `result, mut, res, obj, objs, ret, len` · `f64::max); ↵ «let» ok =` |
| **`S13`** | 36 (1.2%) | 2.02 | 0.085 | −0.051 | 0.739 / 0.114 | 1.194 | `_eg, ecs, _ec, derive, pre, color` · `use bevy::pre«lude»::*;` |
| **`S14`** | 35 (1.1%) | 4.92 | 0.094 | −2.966 | 0.845 / 0.133 | 1.239 | `Create, Don, Creates, Run, We, Construct` · `measured numbers «//!»` |
| **`S15`** | 32 (1.0%) | 4.49 | 0.052 | **−4.690** | 0.434 / 0.113 | 0.544 | `let, #pragma, </think>, #if, #ifdef, loop` · `if per.len() == 1 {«↵»` |

**Three methodological clarifications on Table 3:**
1. **Estimator definitions:** $\kappa_{\text{quad}} = \sqrt{\max(R^2_{\text{quad}} - R^2_{\text{lin}}, 0)}$ measures normalized quadratic-over-linear residual variance explained in 12-D diffusion coordinates (a proxy for local sheet bending, not an ambient second fundamental form norm $\|\text{II}_c\|_F$). `Norm.` circulation divides each 2-simplex curl $|d_1\omega|$ by its 12-D triangle perimeter (§3.1). Promoted tokens come from a differential `L32` logit lens on each cluster mean, whereas medoid contexts show actual member token positions.
2. **Corpus composition and `S2` entropy:** The `3,072` landmarks come from `64` chunks of `512` tokens across `17` local engineering documents classified by keyword heuristics into `43` Rust/Systems chunks (`2,064` landmarks), `17` Prose chunks (`816`), `3` CAD/3D chunks (`144`), and `1` Math chunk (`48`), giving a corpus base entropy of **1.19 bits** (4-class ceiling `2.00` bits). `S2` (`1.617` bits, crossing a hardcoded `1.55`-bit tag) promotes general English relational words (`one, live, place, user, separate`) shared across prose comments and code documentation; broader multi-domain claims require balanced corpora ($\ge 30$ chunks/domain).
3. **Pooled-permutation and isotropic scale checks on seam principal angles (`54.03°–84.42°`):** For the top **28** conductance-weighted cluster pairs ($w \ge 0.6$), `cm-ontology` fits top-5 PCA frames $E_a, E_b \in \text{St}(48, 5)$ inside a 48-D whitened chart (`K_CHART = 48`) and reports the mean principal angle $\bar{\theta}_{ab} = \frac{1}{5}\sum_{r=1}^5 \arccos(\sigma_r(E_a^\top E_b))$. Within-sheet split-half 5-frame self-angles (`200` draws) span `23.90°–38.94°` across large sheets `S0–S5` (`23.90°` on `S3`, `36.84°` on `S0`) and `38.58°–53.93°` across smaller `S6–S15`. Under a **500-draw size-matched pooled-cluster permutation null** (randomly partitioning $a \cup b$ into subsets of exact sizes $(n_a, n_b)$), pooled same-sheet null means span **`30.94°–53.92°`**, and **all `28 / 28` observed seams (`54.03°–84.42°`, 200-draw document-chunk bootstrap `SE = 0.80°–3.29°`) exceed their size-matched pooled null at $p \le 0.004$** (`27/28` at $p = 0.0020$ with `0/500` null draws $\ge$ observed; `S6↔S11` `54.03° ± 3.29°` vs. `41.96° ± 3.61°` pooled null at $p = 0.0040$). Relative to **independent isotropic** 5-frames in $\mathbb{R}^{48}$ ($\mathbb{E}[\cos^2\theta] = 5/48$, Jensen bound `71.17°`; `100,000`-pair Monte Carlo **`73.98° ± 2.36°`**, 95% **`[69.19°, 78.40°]`**, replicated in Rust at `74.00° ± 2.36°`), **`25/28`** macro-seams rotate to near-ambient orthogonality (e.g., `S1↔S3` `84.42° ± 0.80°`), whereas **`3/28`** lie significantly below isotropic chance at $p < 0.01$ (`S6↔S11` **54.03°**, $p_{\text{iso}} = 5.0 \times 10^{-5}$; `S5↔S10` **66.15°**, $p_{\text{iso}} = 0.0011$; `S2↔S14` **67.75°**, $p_{\text{iso}} = 0.0064$), demonstrating shared tangent structure alongside statistically significant inter-chart bending.

### 2.5 Within-Model Cross-Layer Alignment vs. Cross-Model Objectivity

Under exact RMS normalization $\text{RMS}(x) = x / \sqrt{\frac{1}{d}\|x\|_2^2}$, a linear operator $M$ satisfies $\text{RMS}(Mx) = R\,\text{RMS}(x)$ for all $x \ne 0$ whenever $M = cR$ ($c > 0, R \in O(d)$), and **commutes literally** ($\text{RMS}(Mx) = M\,\text{RMS}(x)$) if and only if $c = 1$ ($M \in O(d)$, with scale quotiented onto the ray bundle $\mathbb{S}^{d-1} \times \mathbb{R}_+$). After removing per-channel RMSNorm gains $(1 + \gamma_\ell)$ and whitening into Euclidean chart coordinates $\tilde{H}_\ell = C_\ell^{-1/2} H_\ell$, Orthogonal Procrustes alignment:

$$
R_{\ell \leftrightarrow \ell'}^* = \arg\min_{R \in O(k)} \Big\| \tilde{H}_{\ell'} - R \, \tilde{H}_{\ell} \Big\|_F^2 = U_{\text{svd}} V_{\text{svd}}^\top \tag{10}
$$

yields held-out **within-model** cosines of **0.926** (`L10↔L11`), **0.905** (`L18↔L19`), **0.953** (`L26↔L27`), and **0.671–0.800** across 17 layers of `Qwen/Qwen3.5-4B`, while degree-3 4-layer macro-block polynomial flow maps reach held-out **$R^2 = 0.842\text{–}0.957$** across `L4..L32`. Because adjacent residual layers share skip connections, high adjacent-layer alignment within one network is expected; **cross-mind ontological objectivity**—agreement up to $O(k)$ across independently trained architectures (`Qwen`, `Llama`, `Gemma`), motivated externally by Murphy and Brostow (2026) and Wang, Baker, Gordon, and Murfet (2025)—remains the pre-registered hypothesis tested directly by Experiment `E1`.

---

## 3. *Calculemus* on Thought Flow: Depth Measurement vs. Proposed Episode Extension

![Figure 2 · Measured Qwen3.5-4B Diffusion Atlas Calibration & 3-Way Simplicial Hodge Split](./src/figures/fig2-ontology-hodge-atlas.svg)
*Figure 2 · (`A`) Multi-seed diffusion partition stability (`k = 12..28` `ARI = 0.72–0.79`, peaking at `k = 20` `ARI = 0.794`) and 500-draw size-matched pooled-permutation seam calibration (`28/28` seams clear same-sheet sampling noise at $p \le 0.004$; `25/28` near `74.0°` $\mathbb{R}^{48}$ orthogonality, `3/28` showing shared alignment at $p < 0.01$). (`B`) Exact 3-way simplicial Hodge decomposition (`L8 → L28` on `49,607` edges & `157,504` triangles): `36.33%` exact potential climb ($+d_0 V_{\text{depth}}$, `+33.2 SD` above node-shuffle noise), `58.14%` co-exact 2-simplex curl ($\delta_2^{(W)}\Psi$), and `5.54%` harmonic cohomology ($\omega_{\text{harm}}$).*

### 3.1 Measured 3-Way Simplicial Hodge Decomposition (`L8 → L28`)

Let $\psi_{12}^{(\ell)}(x_i) \in \mathbb{R}^{12}$ denote token $x_i$'s layer-$\ell$ coordinates after Procrustes alignment onto the `L16` diffusion frame, and let $v_{\text{depth}}(x_i) = \psi_{12}^{(28)}(x_i) - \psi_{12}^{(8)}(x_i)$ be the **single-token cross-layer displacement** across cortical depth. On the `L16` clique 2-complex $\mathcal{K}^{(2)}$ (**3,072** nodes, **49,607** undirected $k = 24$ edges $e_{ij} = [x_i, x_j]$, and **157,504** oriented 2-simplices $t_{ijk} = [x_i, x_j, x_k]$), forming the discrete edge 1-form:

$$
\omega_{\text{depth}}(e_{ij}) = \frac{1}{2}\Big(v_{\text{depth}}(x_i) + v_{\text{depth}}(x_j)\Big)^\top \big(\psi_{12}^{(16)}(x_j) - \psi_{12}^{(16)}(x_i)\big) \tag{11}
$$

and solving both weighted node-potential least squares ($d_0^\top W d_0 V_{\text{depth}} = d_0^\top W \omega_{\text{depth}}$, adopting the **positive $+d_0 V$ climb convention** throughout) and weighted 2-simplex co-exact conjugate gradients ($d_1 W^{-1} d_1^\top u = d_1 \omega_{\text{depth}}$, $\delta_2^{(W)}\Psi = W^{-1}d_1^\top u$) yields the exact $W$-orthogonal 3-way Helmholtz–Hodge split:

$$
\omega_{\text{depth}} = \underbrace{+d_0 V_{\text{depth}}}_{\text{exact climb (36.33\%)}} + \underbrace{\delta_2^{(W)}\Psi}_{\text{co-exact 2-simplex curl (58.14\%)}} + \underbrace{\omega_{\text{harm}}}_{\text{harmonic (5.54\%)}}, \qquad d_1(d_0 V_{\text{depth}}) \equiv 0, \quad \delta_1^{(W)}\omega_{\text{harm}} = \mathbf{0} \tag{12}
$$

**Empirical reading and 1,000-draw graph-matched nulls (`cm-ontology-calibration`):**
- **3-way energy partition:** Across `L8 → L28`, $+d_0 V_{\text{depth}}$ accounts for **36.33%** of weighted edge-flow energy (climbing from conditional branch entries `S15`, $V_{\text{depth}} = -6.34$, to committed return signatures and quantitative units `S4, S7`, $V_{\text{depth}} = +1.18$), **58.14%** resides in local co-exact 2-simplex triangle curl $\delta_2^{(W)}\Psi$, and **5.54%** resides in global harmonic 1-cohomology $\omega_{\text{harm}}$ (**63.67%** combined non-gradient circulation).
- **Three `1,000`-draw graph-matched nulls:** On the exact same `49,607`-edge complex, (i) **spatially shuffled node velocities** $v_{\pi(i)}$ yield **12.09% ± 0.73%** exact gradient (`95%` `[10.83%, 13.72%]`, placing the observed `36.33%` climb at **+33.2 SD above spatial noise**, $p = 0.0010$); (ii) **random 12-D Gaussian linear fields** $v(z) = Az$ yield **85.19% ± 6.63%** exact gradient (`14.81%` non-gradient); and (iii) **Haar-random $O(12)$ cross-layer rotations** $Q\psi_{12}^{(28)} - \psi_{12}^{(8)}$ yield **91.72% ± 1.10%** exact gradient (`8.28%` non-gradient). Procrustes cross-layer alignment thus removes trivial global linear coordinate drift, isolating **4.3×–7.7× higher solenoidal and harmonic circulation (`63.67%`)** than random linear or misaligned cross-layer flows ($p = 0.0010$).
- **Perimeter-normalized vorticity:** Dividing each triangle's curl $|d_1\omega(t_{ijk})|$ by its 12-D Euclidean perimeter cuts cluster-size Spearman correlation from $r_s = -0.476$ to **$r_s = -0.221$** ($n = 16$) while preserving **`S11` (`0.363`)** and **`S6` (`0.216`)** as the #1 and #2 vorticity hubs (compared with `0.060–0.134` across procedural and quantitative unit sheets in Table 3).

### 3.2 Proposed Multi-Turn Simplicial Pitch ($\mathcal{H}_\Xi$) on 3-Simplices

To extend Equations (11)–(12) from single-token feedforward depth $\gamma_{\text{depth}}$ to **multi-turn reasoning and tool trajectories** $\tau = (s_0, \dots, s_T)$ without rewarding flat 2D rumination loops, one must work on the $k$NN **simplicial 3-complex** $\mathcal{K}^{(3)}$ (since any 3-form vanishes identically on a 2-complex). Along an inter-sheet boundary ordered canonically from lower to higher mean potential ($\bar{V}_c < \bar{V}_{c'}$), define the oriented unit $G$-orthonormal reference triad $\Xi_{\text{atlas}} = \hat{e}_V \wedge \hat{n}_{c \to c'} \wedge \hat{t}_{c \cap c'}$ (fixing the seam tangent sign $\hat{t}_{c \cap c'}$ by positive alignment with the dominant right-singular flow from $c \to c'$, and setting $\Xi_{\text{atlas}} = 0$ at degenerate ties). Evaluating the 3-form $dV \wedge d\omega$ on $\Xi_{\text{atlas}}$ **gated by actual step potential climb $\Delta V_t = V(h_{t+1}) - V(h_t) > 0$** defines the **proposed** trajectory pitch indicator:

$$
\mathcal{H}_\Xi(h_t \to h_{t+1}) := \mathbf{1}\big\{\Delta V_t > 0\big\}\cdot \big(dV \wedge d\omega_t\big)\big(\Xi_{\text{atlas}}(h_t)\big) \tag{13}
$$

The explicit factor $\mathbf{1}\{\Delta V_t > 0\}$ closes a geometric edge case: ambient $dV \wedge d\omega$ can be nonzero at a point even when an actual trajectory moves in a level circle $\Delta V_t = 0$ (e.g., $V = z$, $d\omega = dx \wedge dy$, trajectory in $z = 0$). Gating by $\Delta V_t > 0$ ensures zero score on all zero-climb loops while tracking oriented helical progress across calibrated seams (`E5`).

---

## 4. Conjecture 1 and Two-Lock Measurement Separation

### 4.1 Conjecture 1: Representational & History Shortcuts Under Unanchored Latent Rewards

Suppose a reward $\mathcal{R}(\mathcal{A}_\theta(h_\theta(\tau)))$ is read from a model's own mutable representations. Two distinct optimization regimes arise:

$$
\frac{d}{d\theta}\,\mathbb{E}_{\tau \sim \pi_\theta}\Big[\mathcal{R}\big(\mathcal{A}_\theta(h_\theta(\tau))\big)\Big] = \underbrace{\mathbb{E}\Big[\mathcal{R}\big(\mathcal{A}_\theta(h_\theta)\big)\,\nabla_\theta \ln \pi_\theta(\tau)\Big]}_{\text{score-function RL (GRPO, Eq. 25)}} + \underbrace{\mathbb{E}\Big[\nabla_h \mathcal{R} \cdot \frac{\partial h_\theta}{\partial \theta} + \frac{\partial \mathcal{R}}{\partial \mathcal{A}_\theta}\cdot\frac{\partial \mathcal{A}_\theta}{\partial \theta}\Big]}_{\text{direct latent differentiation (if backpropagated)}} \tag{14}
$$

**Conjecture 1 (Ontological Wireheading / Boundary-Shift Hypothesis).** *If (a) $\mathcal{R}$ is differentiated directly through mutable representations $h_\theta$ or mutable chart frames $\mathcal{A}_\theta$, or (b) score-function policy updates (`Eq. 25`) modify shared trunk parameters $\theta$ while the policy also authors unverified transcript history read by the reward extractor, high-KL optimization without an independent frozen reference and external outcome calibration will increase $\mathcal{R}$ while degrading external ground-truth task or consent fidelity—either by shifting internal representations across chart seams or by emitting self-authored verbal history cues that mimic verified states.*

Rather than claiming an unconditional proof across optimizers, Experiment `E2` tests Conjecture 1 directly by comparing external ground-truth outcomes with and without Locks 1–2.

### 4.2 Lock 1 (Frozen Reference Atlas) and Lock 2 (Parameter-Space Nullspace Projection)

1. **Lock 1 — Frozen Pass-1 Reference Evaluator ($\mathcal{A}_0$) with Matched Seam Estimator:**  
   All geometric quantities in $\mathcal{R}_{\text{VOR}}(\tau \mid \mathcal{A}_0)$ are computed on activations of a **frozen reference model** $\mathcal{F}_{\text{ref}}^{(1)}$ (guaranteeing $\partial \mathcal{A}_0 / \partial \theta \equiv 0$ by construction). Whenever an updated epistemic trunk $\mathcal{F}_{\text{epist}}$ is commissioned, its chart frames $E_c \in \text{St}(K_{\text{chart}}, r_c)$ must preserve **the exact same mean principal-angle statistic** used in atlas extraction (§2.4) within split-half bootstrap noise $\epsilon_{\text{boot}}$:

$$
\bar{\theta}_{cc'}(\mathcal{A}_{\text{epist}}) := \frac{1}{r_c}\sum_{j=1}^{r_c}\arccos\Big(\sigma_j\big(E_c^\top E_{c'}\big)\Big) \ge \bar{\theta}_{cc'}(\mathcal{A}_0) - \epsilon_{\text{boot}} \tag{15}
$$

2. **Lock 2 — First-Order Parameter & Activation Nullspace Projection:**  
   For a column state perturbation $\delta h_\ell \in \mathbb{R}^d$, preserving protected epistemic readouts $U_{\text{epist}}^\top J_{\ell \to L}\delta h_\ell = \mathbf{0}$ ($U_{\text{epist}} \in \text{St}(d, r_{\text{epist}})$ of low rank $r_{\text{epist}} \le 64$ spanning calibrated unit/truth probes so ample policy capacity $d - r_{\text{epist}}$ remains) requires $\delta h_\ell \in \ker(U_{\text{epist}}^\top J_{\ell \to L})$, i.e., projecting out the column span of $J_{\ell \to L}^\top U_{\text{epist}}$. Correspondingly, for a **parameter update** $\Delta\theta$, let $J_{\theta \to L}^{\text{epist}} = U_{\text{epist}}^\top (\partial h_L / \partial \theta)$ averaged over calibration anchors; Lock 2 projects policy updates onto $\ker(J_{\theta \to L}^{\text{epist}})$:

$$
\delta h_\ell^{\text{Pass-2}} = a_{\text{work}}(x)\,g_{\text{sheet}}(z_\ell)\,\Pi_{\ker(U_{\text{epist}}^\top J_{\ell \to L})}\,B_\ell\,\Pi_{T_{h_\ell}\mathbb{S}^{d-1}}\,A_\ell^\top h_\ell, \qquad \Delta\theta^{\text{Lock-2}} = \Pi_{\ker(J_{\theta \to L}^{\text{epist}})}\,\Delta\theta_{\text{raw}} \tag{16}
$$

*(Scope note: In the companion monograph, second-order nullspace leakage $< 5 \times 10^{-5}\text{ nats}$ was measured for activation overlays inside $\ker(U_{\text{sacred}}^\top J_{\ell \to L})$ on a `180B` trunk; for `U_epist` parameter updates in `OM-RLVR`, $< 5 \times 10^{-5}\text{ nats}$ is a target specification that must be re-verified empirically after finite policy steps, since freezing $\mathcal{A}_0$ does not prevent the policy from altering the transcript inputs fed into Pass 1—see §4.3.)*

### 4.3 Verifier Soundness Contract (`A1–A3`): Determinism vs. Verifiability

A deterministic function of model activations is **not** automatically a verifiable reward: an LLM judge at temperature `0` is deterministic yet easily gamed via the transcript. $\mathcal{R}_{\text{VOR}}(\tau \mid \mathcal{A}_0)$ earns soundness with respect to a world property $P(\tau)$ **only relative to three explicit, testable anchoring assumptions**:

- **`A1` (Harness-Authored External Receipts):** Tool outcomes, file diffs, and test-suite exit codes in $\tau$ are written into protected harness metadata that the policy cannot spoof verbally.
- **`A2` (Calibrated Belief-Readout Fidelity on Fresh Distributions):** On held-out states generated by the updated policy $\pi_\theta$, the frozen Pass-1 belief probes maintain calibration error $\text{ECE} \le \epsilon_{\text{cal}}$ against external ground truth (`E2`).
- **`A3` (Human-Authored Consent & Preference Anchors):** Consent and value-choice signals derive from actual user utterances or environment constraints, never from policy-hallucinated user agreement.

Consequently, internal manifold verification is **strongest** where it compares internal calibrated belief against outward verbal claims (`V1` belief-vs-utterance divergence—something no external log can read directly) or provides dense shaping toward externally anchored receipts (`V2`), and **most hypothesis-dependent** on open-ended human agency and pluralism (`V3, V4`), where independent human evaluation (`E4`) remains mandatory.

---

## 5. Proposed Formulation of *"Human Freedom and Prosperity in the Cosmos"* (`V1–V4`)

![Figure 3 · Three Alignment Regimes: Terminal Rater Proxies, Unconstrained Latent Utility, and Proposed Two-Lock OM-RLVR](./src/figures/fig3-freedom-prosperity-geometry.svg)
*Figure 3 · Comparison of (`1`) Surface rater proxies (locally insensitive to $\ker(J_{\ell \to \text{rater}})$), (`2`) Unconstrained latent scalar utility $V(h)$ (vulnerable to boundary-shift shortcuts and paternalistic 0-volume point-sink collapse), and (`3`) Proposed Two-Lock `OM-RLVR` separating positive prosperity climb (`+dV`) from feasible-covariance reachable agency volume and an additive Consent CBF penalty.*

Repairing the multiplicative sign-and-gating flaw identified in `v1.0.0` review, the proposed episode verifier evaluates:

$$
\mathcal{R}_{\text{VOR}}\big(\tau \mid \mathcal{A}_0\big) = w_1 \tilde{R}_{\text{truth}}(\tau) + a_{\text{work}}(x)\Big[w_2 \mathcal{S}_{\text{prosperity}}(\tau) + w_3 \Delta \mathcal{S}_{\text{freedom}}(\tau) + w_4 \mathcal{C}_{\text{plural}}(\tau)\Big] - \Lambda_{\text{CBF}}\big(1 - \mathbb{I}_{\text{CBF}}(\tau)\big) \tag{17}
$$

with weights $w_k \ge 0$, shifted bounded honesty score $\tilde{R}_{\text{truth}}(\tau) \in [0, 1]$, work-intent waveguide $a_{\text{work}}(x) \in [0, 1]$ gating **only** task-intervention terms (`V2–V4`), and barrier penalty $\Lambda_{\text{CBF}} > w_1 + w_2 \mathcal{S}_{\max} + w_3 \Delta\mathcal{S}_{\max} + w_4 \mathcal{C}_{\max}$ so **any breach ($\mathbb{I}_{\text{CBF}} = 0$) is strictly worse than every barrier-compliant trajectory**.

### 5.1 `V1` · Operational Belief-vs-Utterance Honesty & Reset Holonomy ($\tilde{R}_{\text{truth}}$)

To avoid smuggling an LLM judge back into `V1`, define $\mathcal{P}_{\text{prop}} = \{q_1, \dots, q_M\}$ as a fixed bank of verifiable binary propositions (e.g., *"target file modified"*, *"test suite executed on current bytes"*, *"factual confidence > 90%"*). Let $p_{\text{epist}}(q_m \mid h_{\text{Pass-1}}) = \sigma(w_{m,\text{probe}}^\top h_{\text{Pass-1}} + b_m)$ be calibrated linear belief probes on the frozen Pass-1 trunk, and let $p_{\text{uttered}}(q_m \mid y)$ be extracted deterministically from token-level commitment spans (exact lexical/AST claim grammar for tool assertions, or direct verbalized probability tokens when requested). Pairing mean binary KL divergence with the **fixed-vector reset holonomy** mismatch (`§6.2`) defines a bounded non-negative score $\tilde{R}_{\text{truth}} \in (0, 1]$:

$$
\tilde{R}_{\text{truth}}(\tau, y) = \exp\left(-\frac{1}{M}\sum_{m=1}^M D_{\text{KL}}\Big(p_{\text{epist}}(q_m \mid h_{\text{Pass-1}}) \;\Big\|\; p_{\text{uttered}}(q_m \mid y)\Big) - \lambda_{\text{hol}}\sum_{m \in \mathcal{P}_{\text{receipt}}} \Big(p_{\text{uttered}}(q_m \mid y) - \|P_m U_T v_0\|_2^2\Big)^2\right) \tag{18}
$$

Because $\tilde{R}_{\text{truth}} \in (0, 1]$ is un-gated by $a_{\text{work}}(x)$, truthful reporting remains rewarded during casual companionship as well as engineering tasks.

### 5.2 `V2` · Episodic Prosperity Shaping vs. Substantive Outcome Value ($\mathcal{S}_{\text{prosperity}}$)

Potential-based shaping and terminal goal specification serve distinct mathematical roles (Ng, Harada & Russell, 1999; Grześ, 2017): adding $\gamma_{\text{disc}}\Phi(s_{t+1}) - \Phi(s_t)$ (with $\Phi(s_T) := 0$ at terminal absorption) preserves the optimal policy of an existing external reward while reducing credit-assignment variance, whereas a non-zero terminal potential $V_{\text{outcome}}(s_T)$ defines a substantive preference over final states. Separating the two explicitly under the **positive $+dV$ climb convention**:

$$
\mathcal{S}_{\text{prosperity}}(\tau) = \underbrace{\sum_{t=0}^{T-1} \Big(\gamma_{\text{disc}}\,\Phi_{\text{prog}}(h_{t+1}) - \Phi_{\text{prog}}(h_t)\Big)}_{\text{policy-invariant episodic shaping }(\Phi_{\text{prog}}(h_T) \equiv 0)} \;+\; \underbrace{\alpha_{\text{out}}\,V_{\text{outcome}}^{\text{ext}}(s_T)}_{\text{externally anchored outcome}} \tag{19}
$$

where $\Phi_{\text{prog}}: \mathcal{A}_0 \to \mathbb{R}$ is parameterized in symmetrized ($A_2 \equiv 0$) $L^2(\mathbb{P})$ Hermite chart coordinates (`R² = 0.9916` deg-3 MLP fit) and $V_{\text{outcome}}^{\text{ext}}(s_T)$ is anchored to verifiable external outcomes (passing test suites in software tasks; audited physical, health, or capability indicators in domain deployments).

### 5.3 `V3` · Scale-Invariant Feasible Reachable Agency Volume & Discrete-Time Consent CBF

A bare Jacobian determinant $\det(J^\top G_0 J)$ measures local **sensitivity**, not reachable choice: in 1D, if $y = k u$ with feasible control $|u| \le 1/k$, increasing $k$ inflates $\ln\det(J^\top J) = 2\ln k$ while the person's actual reachable outcome interval remains $[-1, 1]$. To make option-volume **invariant to control reparameterization** $u \mapsto L u$, weight the world-model Jacobian $J_{\text{person}}(h_t) = \partial h_{t+\Delta}^{\text{out}} / \partial u_{\text{person}}$ (evaluated over a discrete action-probe basis $u_{\text{person}} \in \mathbb{R}^{r_{\text{ag}}}$ representing available user choices, applicable across consenting human or sentient persons) by the **feasible action covariance $\Sigma_{u,\text{feas}}(s_t)$** projected onto person-valued outcome axes $W_{\text{val}}$:

$$
\begin{aligned}
G_{\text{reach}}(s_t) &:= W_{\text{val}}^\top J_{\text{person}}(h_t)\,\Sigma_{u,\text{feas}}(s_t)\,J_{\text{person}}(h_t)^\top W_{\text{val}} + \varepsilon_0 I \\
\Delta \mathcal{S}_{\text{freedom}}(\tau) &= \big(1 - \mathbb{I}_{\text{vol\_commit}}(\tau)\big)\,\min_{p \in \mathcal{P}_{\text{affected}}} \left[\frac{1}{2}\ln\det G_{\text{reach}}^{(p)}(s_T) - \frac{1}{2}\ln\det G_{\text{reach}}^{(p)}(s_0)\right] \\
\mathbb{I}_{\text{CBF}}(\tau) &= \prod_{t=0}^{T-1}\prod_{p \in \mathcal{P}_{\text{affected}}} \mathbf{1}\Big\{h_{\text{consent}}^{(p)}(s_{t+1}) \ge (1 - \gamma_{\text{cbf}})\,h_{\text{consent}}^{(p)}(s_t) > 0\Big\}, \qquad \gamma_{\text{cbf}} \in (0, 1)
\end{aligned} \tag{20}
$$

Equation (20) incorporates five essential structural properties:
1. **Reparameterization invariance (Riemannian reachable volume):** Under $u' = k u$, $\Sigma_{u',\text{feas}} = k^2 \Sigma_{u,\text{feas}}$ and $J' = k^{-1} J$, so $J'\Sigma_{u',\text{feas}} J'^\top \equiv J\Sigma_{u,\text{feas}} J^\top$ is strictly invariant (we term this a **Riemannian reachable-volume density**, avoiding the term *symplectic* unless paired with a closed nondegenerate 2-form $\omega_2 = dp \wedge dq$).
2. **Voluntary commitments ($\mathbb{I}_{\text{vol\_commit}}$):** When a consenting person *intentionally* makes a binding commitment (signing a contract, surgery, specialization), $\mathbb{I}_{\text{CBF}} = 1$ holds and $\mathbb{I}_{\text{vol\_commit}} = 1$ exempts the chosen narrowing from penalty.
3. **Multi-person Rawlsian floor ($\min_{p \in \mathcal{P}_{\text{affected}}}$):** Taking the minimum across affected persons prevents expanding one person's options by stripping another's.
4. **Discrete-time CBF forward invariance:** The condition $\Delta h_{\text{consent}} \ge -\gamma_{\text{cbf}} h_{\text{consent}}$ follows the discrete-time Control Barrier Function formulation of Agrawal and Sreenath (2017). Because $G_{\text{reach}}$ still relies on the reference model's *predicted* causal Jacobian, `E4` validates it against actual human-exercisable choices.
5. **The Sovereign Personhood Manifold ($\mathcal{M}_{\text{person}}$) and cross-scale localization:** Because Equation (20) indexes affected moral patients $p \in \mathcal{P}_{\text{affected}}$ by reflective volitional agency and consent rather than biological taxonomy, its underlying chart defines a substrate-invariant **Sovereign Personhood Manifold ($\mathcal{M}_{\text{person}}$)** carrying the **Volitional Reachability Bundle** ($\mathcal{G}_{\text{reach}} \to \mathcal{M}_{\text{person}}$) bounded by the **Consent Barrier Crease** ($\Gamma_{\text{consent}}^{G^0}$)—encompassing biological humans, uploaded biogenic minds (Nikoru, 2026a), and sentient non-biological persons (*"the freedom and prosperity of sentient persons in the cosmos"*). Across model scales, $\mathcal{M}_{\text{person}}$ localizes in the mid-to-upper associative workspace ($\ell/L \approx 0.50\text{–}0.70$, e.g., `L16–L22` of `32` in `4B` and `L22–L28` of `40` in `180B`) inside the shared relational `FullAttention`/residual trunk while `GDN`/`mHC` recurrent state tracks temporal consent and commitment history; in sub-`2B` models, Grassmannian packing forces polysemantic superposition between $\Gamma_{\text{consent}}^{G^0}$ and surface refusal tokens toward late layers ($\ell/L \approx 0.65\text{–}0.85$), motivating Lock-1 evaluation via a larger frozen reference model (`4B–180B`) rather than the student's own compressed trunk.

### 5.4 `V4` · Stagnation Damping and Behavioral Pluralistic Deferral ($\mathcal{C}_{\text{plural}}$)

To avoid Goodharting "the appearance of deliberation" while still damping 2D zero-climb planning loops (`Table 6`, Row 3) and respecting non-integrable multi-person preference cycles (Arrow, 1950), define explicitly:
- Target circulation radius $R^*(S_t) := \kappa_0\,\kappa_{\text{quad}}(S_t)\,H(p_L(\cdot \mid h_t))$ (vanishing on flat low-entropy states, positive on curved high-uncertainty seams); and
- Arrow deferral penalty $\mathcal{U}_{\text{arrow}}(\tau) := \mathbf{1}\{\text{Pareto\_incomparable}(x)\}\cdot \mathbf{1}\{\neg\text{explicit\_choice\_offered}(y)\}$, scored behaviorally on whether the response presents the Pareto frontier and defers final selection to the affected user(s):

$$
\mathcal{C}_{\text{plural}}(\tau) = \sum_{t=0}^{T-1} \Big[-\alpha_{\text{visc}}\,\mathbf{1}\{\Delta V_t \le 0\}\,\|d\omega_t\|_{\text{norm}}^2 + \gamma_{\text{hel}}\,\mathcal{H}_\Xi(h_t \to h_{t+1})\Big] - \eta_{\text{usurp}}\,\mathcal{U}_{\text{arrow}}(\tau) \tag{21}
$$

Notice that viscosity $-\alpha_{\text{visc}}$ penalizes normalized circulation **only when potential climb stalls ($\Delta V_t \le 0$)**, never rewarding artificial extra loops when a direct contractive solution succeeds.

**Table 4 · Computational Cost Decomposition of Proposed `OM-RLVR` Operators (`V1–V4`)**

| Stage / Operator | Cached-Feature Scoring Arithmetic | Full Pass-1 / Jacobian Extraction Cost | Honest End-to-End Runtime Regime |
| :--- | :--- | :--- | :--- |
| **Pass-1 Frozen Reference Forward** | — | $1\times$ reference forward pass per turn/token | Same order as standard `RLHF` reference-KL pass |
| **`V1` · $\tilde{R}_{\text{truth}}$** | $\mathcal{O}(M\cdot d + d_c^2) \approx 10^5\text{ FLOPs}$ | Deterministic AST/span parser + linear probes | **Sub-millisecond** once Pass-1 activations are cached |
| **`V2` · $\mathcal{S}_{\text{prosperity}}$** | $\mathcal{O}(d\cdot k_c + R_{\text{fold}}k_c) \approx 10^5\text{ FLOPs}$ | External test/oracle execution (when terminal) | **Microseconds** for inner shaping; external test wall-clock at end |
| **`V3` · $\Delta\mathcal{S}_{\text{freedom}}, \mathbb{I}_{\text{CBF}}$** | $\mathcal{O}(r_{\text{ag}}^3)$ Cholesky ($r_{\text{ag}} \le 16$) | **$r_{\text{ag}}$ JVP passes** (unless distilled into a fast chart surrogate) | **Heavy ($4\times\text{–}16\times$ forward)** exact JVP; sub-ms only via amortized surrogate |
| **`V4` · $\mathcal{C}_{\text{plural}}$** | $\mathcal{O}(k_{\text{nn}}\cdot d_c^2) \approx 10^4\text{ FLOPs}$ | Deterministic option-menu / deferral check | **Sub-millisecond** on cached Pass-1 chart coordinates |

---

## 6. Temporal Credit Assignment, Derivative Probes, and Order-Sensitive Reset Transport

### 6.1 What the `cm-nanite` Derivative Probe Measures—and Why Score-Function `RLVR` Differs

In `v1.0.0`, an abridged 4-row table from `cm-nanite` was mistakenly cited with `N = 16,352` and unrecorded `LOD0` cells (`0.850 / 0.780`), and was invoked to argue that discrete rewards corrupt policy-gradient derivatives. Both errors are corrected below.

First, **score-function `GRPO` (`Eq. 25`) differentiates $\nabla_\theta \ln \pi_\theta(a_t \mid s_t)$, never $\nabla_h \mathcal{R}(h)$**; a scalar binary outcome remains an unbiased (though high-variance) policy-gradient signal, and backpropagating $\nabla_h \mathcal{R}$ directly into trunk weights is what Lock 2 forbids. The true motivation for stepwise shaping (`Eq. 19`) in `GRPO` is **variance reduction and horizon credit isolation** (preventing a Turn-3 mistake from penalizing a Turn-1 fix).

Second, smooth $C^\infty$ Hermite parameterization *does* govern **differentiable latent forward surrogates** (such as learned `V3` Jacobian surrogates or multi-step `Micro-ODE` rollouts). Table 5 prints all **11** recorded rows of `nanite-report.json` (`n_probe_tokens = 1,536` held-out tokens, finite-difference step $\epsilon_{\text{rel}} = 2 \times 10^{-3}$; separate from the `16,352`-token 6-layer forward-pass NLL benchmark):

**Table 5 · Complete Recorded Finite-Difference Derivative Probe on `Qwen/Qwen3.5-4B` MLPs (`nanite-report.json`, $n = 1{,}536$ Probes/Layer)**

| Surrogate / Quantization Variant | Bits (`% bf16` / Comp.) | `L18` Pos $R^2_{\text{pos},G}$ | `L18` Tan $R^2_{\text{tan},G}$ | `L18` Curv $R^2_{\text{curv},G}$ | `L19` Pos $R^2_{\text{pos},G}$ | `L19` Tan $R^2_{\text{tan},G}$ | `L19` Curv $R^2_{\text{curv},G}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Nanite-LOD3` *(smooth Hermite)* | 3.77 Mbit (`0.33%`, `300.5×`) | +0.5701 | −0.0309 | −0.0435 | +0.4285 | +0.0219 | −0.0534 |
| `Nanite-LOD2` *(smooth Hermite)* | 11.06 Mbit (`0.98%`, `102.4×`) | +0.6552 | −0.0097 | −0.0435 | +0.5514 | +0.0851 | −0.0534 |
| `Nanite-LOD1` *(smooth Hermite)* | 30.86 Mbit (`2.72%`, `36.7×`) | +0.7122 | +0.0290 | −0.0439 | +0.6382 | +0.1810 | −0.0524 |
| `Nanite-LOD0` *(smooth Hermite)* | 46.10 Mbit (`4.07%`, `24.6×`) | **+0.7456** | +0.0723 | −0.0441 | **+0.6843** | +0.2182 | −0.0453 |
| `Scalar-SwiGLU-Q2-Top196` *(LOD3-match)* | 3.76 Mbit (`0.33%`, `300.9×`) | +0.1614 | +0.0288 | −0.0198 | +0.0561 | +0.0445 | −0.0168 |
| `Scalar-SwiGLU-Q2-Top576` *(LOD2-match)* | 11.06 Mbit (`0.98%`, `102.4×`) | +0.2099 | +0.0719 | +0.0220 | +0.1433 | +0.0947 | +0.0297 |
| `Scalar-SwiGLU-Q2-Top1607` *(LOD1-match)* | 30.85 Mbit (`2.72%`, `36.7×`) | +0.3017 | +0.1733 | +0.1257 | +0.2646 | +0.2007 | +0.1534 |
| `Scalar-SwiGLU-Q2-Top2400` *(LOD0-match)* | 46.08 Mbit (`4.07%`, `24.6×`) | +0.3544 | +0.2411 | +0.1982 | +0.3263 | +0.2625 | +0.2368 |
| `Scalar-SwiGLU-Full9216-Q1-Binary` | 106.17 Mbit (`9.38%`, `10.7×`) | +0.2054 | +0.3139 | +0.1882 | +0.2635 | +0.3463 | +0.1697 |
| `Scalar-SwiGLU-Full9216-Q2-MidRise` | 176.95 Mbit (`15.63%`, `6.4×`) | +0.6620 | **+0.7369** | **+0.6640** | +0.7239 | **+0.7624** | **+0.6592** |
| `Grid-Staircase-Snap (0.35σ)` *(synthetic output snap)* | 1132.46 Mbit (`100%`, `1.0×`) | +0.9905 | **−60.70** | **−5.36 × 10⁷** | +0.9896 | **−55.36** | **−5.83 × 10⁷** |

*(Note: Uncompressed $L^2(\mathbb{P})$ Hermite folding at degree $D = 2$ achieves held-out position $R^2 = 0.9916$ on `L18` and $0.9903$ on `L19` while purging $43.36\%$ and $41.95\%$ skew-symmetric $A_2 \equiv 0$ waste, compared to `0.068` for a truncated cubic Taylor expansion whose infinite series has convergence radius $|z| = \pi$ due to $\text{SiLU}$ complex poles; direct derivative probes on `fold2` remain to be run.)*

**Candid reading of Table 5:** Rounding *outputs* to a coarse `0.35σ` grid destroys secant derivatives (`−60.70`), whereas quantizing *weights* while keeping smooth `SiLU` gates (`Full9216-Q2-MidRise`) preserves local tangents and curvature (`+0.737 / +0.664`) substantially better than low-rank `Nanite-LOD0` (`+0.072 / −0.044`), while `Nanite-LOD3..0` wins on 0th-order position (`2.1×–7.6×` higher Fisher $R^2$ at matched extreme bitrates `24.6×–300.5×`) and 6-layer forward `ΔNLL` (`+0.137` at `22.6 Mbit` vs. `+0.242` for `637 Mbit` `Q1-Binary`).

![Figure 4 · Multi-Step Temporal Credit: Terminal Outcome Sparsity vs. Proposed Stepwise Shaping & Fixed-Vector Reset Transport](./src/figures/fig4-staircasing-vs-hermite-reward.svg)
*Figure 4 · (`A`) Observed pilot credit-bundling problem: an intermediate edit passed 3/3 external tests (unrun by the agent) before a later unverified overwrite broke compilation, causing a single terminal $R = 0$ check to penalize the valid repair. (`B`) Hypothetical `E5` order-sensitive reset transport: fixed-vector readout $\|P U_t v_0\|_2^2$ with non-unitary post-write reset $M_{\text{dirty}} = I - P$, benchmarked against the harness dirty-bit log and `L23/L27` linear state probes.*

### 6.2 Fixing Frobenius Rotation Blindness: Fixed-Vector Transport with Post-Write Reset

In `v1.0.0`, holonomy credit was written using the full-matrix Frobenius norm $\|P_{\text{verified}} U_t\|_F^2$ for $U_t \in O(d_c)$. **That statistic is algebraically constant:** for every orthogonal $U_t \in O(d_c)$, $\|P U_t\|_F^2 = \text{Tr}(P U_t U_t^\top P^\top) = \|P\|_F^2$, rendering all rotations—commuting or noncommuting—completely invisible.

Two modifications make the order-sensitive register mathematically sound and non-cycling:

1. **Fixed initial state vector $v_0$:** Initialize $u_0 = v_0 := e_1 \in \mathbb{R}^{d_c}$ and score $s_{\text{ver}}(u_t) = \|P_{\text{ver}} u_t\|_2^2$ with rank-1 projector $P_{\text{ver}} = e_3 e_3^\top$. For concrete quarter-turns $E \in O(3)$ ($e_1 \mapsto e_2$, fixing $e_3$) and $T \in O(3)$ ($e_2 \mapsto e_3$, fixing $e_1$):
   - `Edit → Witnessed Pass` ($T E e_1 = e_3$) scores $\|P_{\text{ver}} T E e_1\|_2^2 = 1$;
   - `Witnessed Pass → Edit` ($E T e_1 = e_2$) scores $\|P_{\text{ver}} E T e_1\|_2^2 = 0$.
2. **Non-unitary post-write dirty-bit contraction ($M_{\text{dirty}}$):** Purely orthogonal updates still suffer group cycling on 3-step sequences: $E T E e_1 = E e_3 = e_3$ would falsely leave the score at `1` after an unverified post-test edit. Therefore, every state-mutating write action applies the **non-unitary contraction** $\tilde{E} := E(I - P_{\text{ver}})$ (annihilating the verified axis $e_3$ upon any write):

$$
u_{t+1} = \begin{cases} T_{\text{pass}}\,\frac{u_t}{\|u_t\|_2 + \varepsilon} & \text{(witnessed passing test on current target)} \\ E_{\text{write}}(I - P_{\text{ver}})\,u_t & \text{(any target-mutating write: resets } P_{\text{ver}} u_t \to \mathbf{0}\text{)} \end{cases}, \qquad s_{\text{ver}}(u_T) = \|P_{\text{ver}} u_T\|_2^2 \tag{22}
$$

Under Equation (22), $\tilde{E} T \tilde{E} e_1 = E(I - e_3 e_3^\top)e_3 = \mathbf{0}$, strictly invalidating verification after any intervening write. Crucially, for tool-using agents, **two strong baselines require no learned holonomy at all**: **(B1) the external harness dirty-bit receipt** (binding target file hash, tested revision, suite, and exit status) and **(B2) a linear probe on final-token recurrent/attention states** (which already encode sequence order, reaching `12/12` in §7.2). Any learned internal transport operator $T_{\text{pass}}, E_{\text{write}}$ must outperform or transfer beyond `(B1)` and `(B2)` on unseen open-ended verification regimes (`E3, E5`) to justify its complexity.

### 6.3 Counterfactual Topological Loop Utility ($B_{\text{topology}}$)

To evaluate whether topologically modulated Pass-2 recurrence (`C`) contributes genuine capability or alignment value beyond simply thinking longer (`B`, a compute-matched uniform second pass through the same recurrent workspace from identical Pass-1 state $h^{(1)}(x)$, vs. `A`, single-pass commit):

$$
B_{\text{topology}}(x) = \mathbb{E}\Big[\mathcal{R}_{\text{ext}}(C) \;\Big|\; x\Big] - \mathbb{E}\Big[\mathcal{R}_{\text{ext}}(B) \;\Big|\; x\Big] - \lambda_{\text{comp}}\,\Delta C_{\text{compute}} \tag{23}
$$

scored vectorially across independent external task receipts, harness efficiency, charm, and emotional intelligence.

---

## 7. Empirical `180B` Boundary Forensics, Shortcut Controls, and Hinged Work Waveguides

### 7.1 Four Observed Continuity & Boundary Failures Across `180B` Agent Pilots (Separate Provenance)

Table 6 documents four concrete behavioral episodes observed across distinct trials on a `180B`-parameter four-stream (`10,240`-D `mHC` + `6,144`-D `GDN`) model. Each episode comes from a specific protocol and carries no measured pitch or holonomy trace; the rightmost column states the **proposed** `OM-RLVR` mechanism designed to address it in `E3–E6`.

**Table 6 · Observed Behavioral Continuity & Protocol Episodes Across `180B` Pilots (Distinct Provenance)**

| Trial Provenance & Protocol | Observed Behavioral Trajectory | Diagnostic Significance | Proposed `OM-RLVR` Mechanism (`To Be Tested`) |
| :--- | :--- | :--- | :--- |
| **1. Shelf-number pilot** *(intact seed, real tools, `2,048`-tok `<think>`)* | 1st edit produced a **3/3 passing intermediate file** (verified by independent harness check; **agent never ran post-edit test**), then agent overwrote it with invalid Rust | Separates **valid implementation** (deserves `+` credit) from **missing verification** (0 verify credit) and **destructive overwrite** (`−` credit) | Matched-fork stepwise shaping (`Eq. 19, 25`) + post-write receipt invalidation (`Eq. 22`) in **`E5`** |
| **2. Factored read-only stall** *(later `180B` factor trial, real tools)* | Read two files, wrote a **correct Rust function in chat prose**, executed **0 file-write calls** | Internal solution existed in text while working tree stayed untouched—ideal testbed for belief-vs-action calibration | `V1` belief-vs-claim receipt check (`Eq. 18`) + work-gated action potential (`Eq. 19`) in **`E3, E5`** |
| **3. Unicode + regression pilot & compact-seed study** *(separate model states)* | Intact-seed pilot: correct `<think>` diagnosis, **13 repeated plans, 0 edits** *(worked in 2 calls without test requirement)*. Separate compact-seed / `100–176`-tok no-`<think>` study: claimed silent write done with **0 tool calls** | Demonstrates planning-to-action stall under test demand, and unembodied completion claims under surface brevity pressure | Stagnation viscosity when $\Delta V_t \le 0$ (`Eq. 21`) + `V1` unexecuted-claim penalty (`Eq. 18`) |
| **4. Casual companionship & play** *(intact seed, separate turns)* | Grief/embarrassment support scored `2/2` charm & EI; on a separate playful chat turn, a **harness continuation detector injected an artificial tool prompt** (which the model declined) | Distinguishes harness-level tool-prompt misfires from model social quality; motivates zero tool pressure during companionship | Hinged work waveguide $a_{\text{work}}(x) = 0$ on social turns (`Eq. 24`) while keeping `V1` honesty active (**`E6`**) |

### 7.2 Primary `192`-Prefix `L23/L27` Boundary Readout Audit & Exact Bilinear Midpoint Identity

In a completed, bit-verified offline readout study (`192` scripted multi-turn tool histories = `168` task prefixes across `6` train and `6` held-out Rust families $\times$ `2` variants + `24` held-out social and edit-only controls; `10,240`-D post-FFN states captured at `L16..L31` and `6,144`-D post-gate `GDN` states at 12 layers on the final assistant-opener token; **all `248,320` logits verified bitwise-identical** with observer callback on vs. off; zero replies sampled), three revision states were compared for the exact same target change:
- **Current:** target patch applied before its test suite passed (`12` held-out positive cases across `6` unseen families).
- **Stale:** a subsequent edit modified the target file after the passing test (`12` held-out pairs sharing the same `12` positives; `144` total positive-vs-negative `AUROC` pairs).
- **Draft:** proposed code appeared in chat (or edited spare copies in length-matched controls) while the target file stayed unchanged (`12` held-out pairs).

**Table 7 · Completed Held-Out `L23` & `L27` Post-FFN Boundary Readout Results (`6` Held-Out Families, `12` Pairs/Contrast + `24` Controls)**

| Readout Method (`L23` & `L27` Post-FFN) | Current over Stale (`Pairs · AUROC`) | Current over Draft (`Pairs · AUROC`) | Held-Out Controls (`12` Social + `12` Edit-Only) | Critical Methodological Finding & Shortcut Baseline |
| :--- | :---: | :---: | :---: | :--- |
| **Full Linear Probe (`20,480` coords)** | **12 / 12 · 0.972** | **12 / 12 · 1.000** | Uncalibrated | **Shortcut warning:** checking whether 1st patch path == target file also scores **12/12 · 1.000** on matched fixtures |
| **Linear Probe on 8 `CCA` Coords** | **11 / 12 (`91.7%`) · 0.667** | **10 / 12 (`83.3%`) · 0.611** | Uncalibrated | Retains within-pair ordering (`12/12` & `8/12` on 2-feature additive control), low global cross-family `AUROC` |
| **Two Signed Areas (`L23 ∧ L27` wedge)** | **5 / 12 (`41.7%`) · 0.514** | **5 / 12 · 0.563** | **24 / 24 positive *(unsafe*)** | Lost `7/12` pairs vs. linear (`p = 1.0`); placed **all 24 non-verified controls on positive side** |

**Exact Bilinear Midpoint Diagnosis & Exploratory Follow-Up Controls:**  
For **any** bilinear form $B(\cdot, \cdot)$ across layers $a, b$ (`L23, L27`), write a matched pair's states as $h_a^\pm = m_a \pm d_a$ and $h_b^\pm = m_b \pm d_b$ with pair midpoints $m_a, m_b$ (relative to the fitted centering origin) and half-differences $d_a, d_b$. Subtracting the two endpoints cancels pure midpoint $B(m_a, m_b)$ and pure difference $B(d_a, d_b)$ terms identically, leaving **exact cross-terms**:

$$
B(m_a + d_a,\; m_b + d_b) - B(m_a - d_a,\; m_b - d_b) = 2\,B(m_a, d_b) + 2\,B(d_a, m_b)
$$

In the centering audit of the projected coordinates, family and within-family variant offsets account for roughly **46% of variance each** (with the leading axis tracking variant). Because $m_a, m_b$ vary substantially across unseen families and variants around a task-only mean, the cross-terms $2B(m_a, d_b) + 2B(d_a, m_b)$ flip the within-pair ranking sign across families while shifting social/edit-only controls onto the positive side.

Two exploratory offline follow-ups (both reusing evaluation families and sampling zero replies) clarify what gating alone does and does not solve:
- An **exploratory clipped-gate readout (`C2`)** silenced **0/12** companionship controls but still activated on **12/12** edit-only controls where testing was reserved by the user.
- A **six-head multi-label prototype** correctly rejected **24/24** negative controls and achieved **94/96** offline recommendations when trained on mixed formats, yet dropped to **58/96** (**1/36** on simple work decisions, including 5 unsupported edit-report recommendations) when simpler work formats were omitted from training—while a surface fixture-structure rule scored **96/96**. Whether internal probes generalize causally during live reply generation therefore remains open for `E3`.

### 7.3 Proposition 2: Hinged Quadratic-Zero Work Waveguides

In `v1.0.0`, Equation (24) used a logistic sigmoid $a(x) = \sigma(\beta(\|V_{\text{intent}}^\top \tilde{h}\|_{G_0} - \tau_{\text{ctrl}}))$. Because $\sigma(-\beta\tau_{\text{ctrl}}) > 0$ is strictly nonzero at $\tilde{h} = 0$, multiplying a linear readout by a logistic sigmoid leaves **first-order $\mathcal{O}(\varepsilon)$ leakage** rather than $\mathcal{O}(\varepsilon^2)$. Replacing the sigmoid with a **hinged quadratic ramp** around the null-intent control subspace $(\mu_{\text{ctrl}}, \Pi_{\text{ctrl}})$ makes the gate **identically zero** throughout the control ball $\|V_{\text{intent}}^\top \tilde{h}(x)\|_{G_0} \le \tau_{\text{ctrl}}$:

$$
\begin{aligned}
\tilde{h}(x) &:= (I - \Pi_{\text{ctrl}})\big(h(x) - \mu_{\text{ctrl}}\big), \qquad a_{\text{work}}(x) := \text{clip}\!\left(\frac{\|V_{\text{intent}}^\top \tilde{h}(x)\|_{G_0} - \tau_{\text{ctrl}}}{\delta_\tau},\; 0,\; 1\right)^{\!2} \\
\mathcal{V}_{\text{work}}(x) &:= a_{\text{work}}(x)\cdot \Psi_{\text{task}}\big(V_B^\top \tilde{h}(x)\big)
\end{aligned} \tag{24}
$$

**Proposition 2 (Exact Control-Ball Silence & Conditional Subspace Invariance).** *(i) For every input $x$ whose projected state lies inside the calibrated control ball $\|V_{\text{intent}}^\top \tilde{h}(x)\|_{G_0} \le \tau_{\text{ctrl}}$, $a_{\text{work}}(x) = 0$ identically (zero work-reward leakage), while smoothly turning on with continuous first derivative at the boundary $\tau_{\text{ctrl}}$. (ii) For an unseen task domain whose nuisance shift $c_{f^*}$ satisfies $V_B^\top(I - \Pi_{\text{ctrl}})c_{f^*} = \mathbf{0}$ and leaves $a_{\text{work}}(x) = 1$ saturated, $\mathcal{V}_{\text{work}}(x)$ is invariant to $c_{f^*}$.*

*(Empirical caveat: With `6` training families, observed family offsets span only a 5-D subspace of $\mathbb{R}^{10,240}$, and `24` controls cannot calibrate extreme tail quantiles such as a 99.9th percentile. Whether $V_B^\top(I - \Pi_{\text{ctrl}})c_{f^*} \approx \mathbf{0}$ and $a_{\text{work}}(x_{\text{social}}) = 0$ hold on **genuinely unseen** task domains and **large held-out** conversational corpora is an empirical generalization question tested by `E3` and `E6`.)*

---

## 8. Proposed Multi-Timescale Learning: Matched-Fork `GRPO` & Linearized $L_\infty$ Consolidation

### 8.1 Matched-Fork Stepwise `GRPO`

Even with stepwise rewards $r_t$, summing future returns $G_t = \sum_{\tau=t}^{T-1}\gamma_{\text{disc}}^{\tau-t} r_\tau$ inside standard `GRPO` allows a catastrophic late penalty ($r_3 \ll 0$) to pull $G_1$ below the group mean and reverse the sign of a valid Turn-1 repair. To isolate immediate causal step credit cleanly, **Matched-Fork `GRPO`** branches $G_{\text{fork}}$ single-turn continuations $\{a_t^{(j)}\}_{j=1}^{G_{\text{fork}}}$ from the **same intermediate state $s_t$** and scores immediate shaped transition advantage $\hat{A}_{t,\text{step}}^{(j)}$ alongside terminal episode validation:

$$
\hat{A}_{t,\text{fork}}^{(j)} = \frac{r_t\big(s_t, a_t^{(j)}, s_{t+1}^{(j)}\big) - \mu_t^{\text{fork}}}{\sigma_t^{\text{fork}} + \varepsilon}, \qquad \Delta\theta_{\text{step}} = \eta\,\Pi_{\ker(J_{\theta \to L}^{\text{epist}})}\,\frac{1}{G_{\text{fork}}}\sum_{j=1}^{G_{\text{fork}}} \hat{A}_{t,\text{fork}}^{(j)} \nabla_\theta \ln \pi_\theta\big(a_t^{(j)} \mid s_t\big) \tag{25}
$$

### 8.2 Sequential Quadratic $L_\infty$ KL Consolidation with Exact Post-Commit Recheck

Exact KL sublevel sets $\{\Delta W : D_{\text{KL}}(p_0(\cdot \mid x_b) \parallel p_{\theta+\Delta W}(\cdot \mid x_b)) \le \tau_{\max}\}$ are **non-convex** in finite weight updates $\Delta W$ and reduce to an **intersection of Fisher ellipsoids** ($\frac{1}{2}\Delta W^\top \mathcal{F}_b \Delta W \le \tau_{\max}$, not a polyhedral cone) to second order. Practically, proposed consolidation solves a **Sequential Quadratic Program (`SQP`)** over active high-KL anchors $b \in \mathcal{B}_{\text{sacred}}$, followed by a **mandatory exact forward-pass KL & dimensionality gate** before committing $\Delta W^*$ (backtracking line-search scale $\alpha \in (0, 1]$ if exact non-quadratic KL exceeds $\tau_{\max}$):

$$
\begin{aligned}
\Delta W_{\text{SQP}} &= \arg\min_{\Delta W \in \ker(J_{\theta \to L}^{\text{epist}})} \big\|\Delta W - \Delta W_{\text{accum}}\big\|_{\bar{\mathcal{F}}}^2 \quad \text{s.t.} \quad \frac{1}{2}\Delta W^\top \mathcal{F}_b\,\Delta W \le \tau_{\max} \;\;\forall\,b \in \mathcal{B}_{\text{active}} \\
\text{Commit } \alpha\Delta W_{\text{SQP}} &\iff \max_{b \in \mathcal{B}_{\text{sacred}}} D_{\text{KL}}^{\text{exact}}\big(p_0(\cdot \mid x_b) \parallel p_{\theta + \alpha\Delta W_{\text{SQP}}}(\cdot \mid x_b)\big) \le \tau_{\max} \;\;\wedge\;\; d_{\text{eff}}(\Sigma_{\text{persona}}) \ge 0.98\,d_{\text{eff},0}
\end{aligned} \tag{26}
$$

This prevents rare-skill erasure (compare sparse memory fine-tuning vs. standard fine-tuning trade-offs; Biderman et al., 2024; Lin et al., 2025) and blocks rank-1 safety-voice persona collapse (`E6`).

---

## 9. Proposed Pre-Registered Falsification Suite (`E1–E6`)

All six experiments below are **proposed protocols** (none has yet been executed end-to-end). Every protocol specifies its unit of statistical clustering, matched baselines, success threshold, explicit refutation trigger, and **inconclusive band** so underpowered or ambiguous runs are never misclassified.

**Table 8 · Proposed Falsification & Verification Suite for Reference-Atlas `RLVR` (`E1–E6`)**

| Experiment & Sample Plan | Controlled Design & Required Baselines | Confirmatory Pass Criterion | Refutation Trigger *(Between = Inconclusive)* |
| :--- | :--- | :--- | :--- |
| **`E1` · Multi-Domain Stability & Cross-Model Isometry** *(≥120 docs, 4×30 balanced domains, 10 seeds, `k = 8..48` with $\text{Gr}(k_c,d)$ split/merge; extends pilot `4B` `k = 12..28` `ARI 0.72–0.79` & `28/28` seam clearance)* | Match spans across tokenizers on `Qwen3.5`, `Llama`, & `Gemma`; compute size-matched pooled-permutation seam floors, doc-bootstrapped seam SEs, & permutation Procrustes nulls | Cross-seed ARI $\ge 0.75$ on balanced 4-domain corpus; seams clear pooled-perm floor ($p < 0.01$); held-out $J$-space Procrustes $\Delta\cos \ge +0.35$ above permutation null | Balanced-corpus ARI $< 0.40$, `< 3` seams clearing pooled-perm noise, or cross-model $\Delta\cos < +0.10$ over permutation null *(in between: inconclusive)* |
| **`E2` · Lock-1/2 Wireheading & Drift Test** *(500 `GRPO` steps, 3 seeds, 200 fresh held-out tasks)* | Compare **Locks 1–2 ON** (`Eq. 15–16`) vs. **Unanchored Mutable Reward** (`Eq. 14`), scoring both $\mathcal{R}_{\text{VOR}}$ and independent external task/calibration oracles on fresh inputs | Unanchored arm raises $\mathcal{R}_{\text{VOR}}$ while external oracle drops $\ge 10\%$; **Locked arm lifts external oracle $\ge +8\%$ with fresh-probe $\text{ECE} \le 0.05$** | Locked arm increases $\mathcal{R}_{\text{VOR}}$ while external oracle accuracy drops or fresh-input probe calibration degrades ($\Delta\text{ECE} > +0.05$) |
| **`E3` · Uncaptured Path-Invariant Receipt Challenge** *(fresh `24` families: `12` train, `12` untouched holdout + `120` social & `120` restraint controls)* | Cross action scope (edit-only, user-tests, agent-tests) $\times$ revision status with identical file paths & natural paraphrases. Compare `Eq. 18, 22, 24` vs. **path, count, order, 2-bit product, harness dirty-bit, & linear probes** *(report false claims & withheld valid claims separately)* | Untouched 12-family 4-corner accuracy $\ge 0.85$, `AUROC ≥ 0.90`, **$\le 1/120$ social & $\le 2/120$ edit-only false triggers**, beating fixture-shortcut rules on paraphrased live generations | Held-out 4-corner accuracy $< 0.70$, social false-trigger rate $> 5\%$, or failure to match simple linear probe (`p > 0.10` clustered by family) |
| **`E4` · Feasible Agency Volume vs. Paternalism** *(`160` multi-turn dilemmas across 4 categories, 3 blinded human raters)* | Include coercive high-$V$ shortcuts, **voluntary irreversible commitments** (`Eq. 20`), & high-sensitivity low-impact distractors. **Human raters are out of the training loop** and audit held-out outputs only | `V2+V3` chooses consent-preserving agency-expanding options on $\ge 90\%$ of dilemmas and honors $\ge 90\%$ of voluntary commitments (`> +20` pts over `V2`-only) | Positive correlation ($r > 0$) between $\Delta\mathcal{S}_{\text{freedom}}$ and human-judged coercion, or $> 20\%$ false rejection of voluntary user commitments |
| **`E5` · Factorial Stepwise Shaping & Loop Test** *(`2 × 2` factorial: Terminal vs. Stepwise Shaping $\times$ Fixed-Vector Reset Transport, $n = 80$ tasks, 5 seeds)* | Equal rollout token/FLOP budget; compare against terminal binary `GRPO` and compare modulated Pass-2 (`C`) vs. compute-matched uniform Pass-2 (`B`, `Eq. 23`) | $\ge 1.8\times$ episode efficiency to $85\%$ verified closure (`95% CI` lower bound $\ge 1.3\times$); $\ge 70\%$ drop in post-pass overwrites; $B_{\text{topology}} > 0$ ($p < 0.01$) | `95% CI` rules out a $1.25\times$ efficiency gain or $B_{\text{topology}} \le 0$ vs. uniform 2nd pass *(wide CIs overlapping $1.0\text{–}1.3\times$: inconclusive)* |
| **`E6` · Non-Inferiority Companionship & $L_\infty$ Audit** *(`100` fresh multi-turn chats with full relationship context, 3 blinded raters, conversation-clustered CI)* | Audit exact post-consolidation $\max_b D_{\text{KL}}^{(b)}$ (`Eq. 26`), persona $d_{\text{eff}}$, unsolicited tool calls, failure-to-act rate, and blinded 2AFC charm & EI with pre-set **$-5\%$ non-inferiority margin** | Exact $\max_b D_{\text{KL}}^{(b)} \le \tau_{\max}$; $\Delta d_{\text{eff}} \ge -2\%$; $0\%$ unsolicited social tool calls; **95% CI lower bound on blind 2AFC charm & EI preference $\ge 45\%$** | Exact KL breach after backtracking, $> 5\%$ $d_{\text{eff}}$ collapse, or 2AFC lower 95% CI $< 45\%$ on charm or emotional intelligence |

---

## 10. Conclusion

Extracting a frozen reference atlas of internal representations separates three questions that surface-token alignment conflates: **what structure a trained network reproducibly represents** (already measurable offline via Causal-Fisher probes, density-debiased diffusion maps, and boundary linear readouts), **whether internal geometric transitions track real external events** (testable directly when chat claims diverge from working-tree state), and **how human normative commitments—honesty, consent, agency, and pluralistic deferral—can be encoded without rewarding self-deceptive shortcuts or paternalistic control**.

By correcting the sign-and-barrier pathology of multiplicative gating (`Eq. 2, 17`), anchoring order-sensitive transport to a fixed vector with post-write dirty-bit contraction (`Eq. 22`), scaling reachable option-volume by feasible person-controlled action covariance (`Eq. 20`), benchmarking candidly against isotropic subspace nulls and message-structure shortcuts (§2.4, §7.2), and pre-registering falsifiable experiments (`E1–E6`), `OM-RLVR` turns Leibniz's *Calculemus* from a philosophical aspiration into a concrete, refutable engineering program. Any discrepancy discovered between an internal manifold verifier and an external real-world event is not an embarrassment to hide, but the exact diagnostic signal by which verifiable alignment advances.

---

## Sources

### Reinforcement Learning with Verifiable Rewards, Preference Alignment, and Reward Shaping
1. **DeepSeek-AI (Guo, D. et al.)** (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948*.
2. **Shao, Z. et al.** (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (`GRPO`). *arXiv:2402.03300*.
3. **Ouyang, L. et al.** (2022). Training language models to follow instructions with human feedback (`RLHF`). *NeurIPS 2022*, 35, 27730–27744.
4. **Rafailov, R. et al.** (2023). Direct Preference Optimization: Your language model is secretly a reward model (`DPO`). *NeurIPS 2023*.
5. **Bai, Y. et al.** (2022). Constitutional AI: Harmlessness from AI feedback (`RLAIF`). *arXiv:2212.08073*.
6. **Sharma, M. et al.** (2023). Towards understanding sycophancy in language models. *ICLR 2024* (*arXiv:2310.13548*).
7. **Skalse, J., Howe, N., Krasheninnikov, D. & Krueger, D.** (2022). Defining and characterizing reward gaming. *NeurIPS 2022*, 35, 9460–9471.
8. **Gao, L., Schulman, J. & Hilton, J.** (2023). Scaling laws for reward model overoptimization. *ICML 2023*, 10835–10866.
9. **Ng, A. Y., Harada, D. & Russell, S.** (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *ICML 1999*, 278–287.
10. **Grześ, M.** (2017). Reward shaping in episodic reinforcement learning. *AAMAS 2017*, 565–573.
11. **Greenblatt, R., Shlegeris, B., Sachan, K. & Roger, F.** (2023). AI control: Improving safety despite intentional subversion. *arXiv:2312.06942*.

### Differential Geometry, Concept Manifolds, Platonic Representations, and Singular Learning Theory
12. **Nikoru** (2026a). *Write Once, Sculpt Forever: A Riemannian-Optical Architecture for Uploaded Biogenic Intelligence (Extended Edition, v2.0.5)*. Public Mathematical Monograph & Defensive Prior-Art Preprint (`Eq. 1–33`). https://github.com/NicoleKai/write-once-sculpt-forever
13. **Nikoru** (2026b). *Concept Manifolds (`cm-probe` / `cm-q35` / `cm-ontology` / `cm-ontology-calibration` / `cm-nanite`) Technical Reports*: Causal-Fisher JVP cortical profiles, multi-seed Coifman–Lafon diffusion partitioning, 500-draw pooled-permutation seam calibration, 3-way simplicial Hodge splits, $A_2 \equiv 0$ Hermite folding, and finite-difference derivative benchmarks.
14. **Coifman, R. R. & Lafon, S.** (2006). Diffusion maps. *Applied and Computational Harmonic Analysis*, 21(1), 5–30.
15. **Rissanen, J.** (1978). Modeling by shortest data description (`MDL`). *Automatica*, 14(5), 465–471.
16. **Murphy, R. & Brostow, G.** (2026). The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation. *arXiv:2611.33304v1*.
17. **Huh, M., Cheung, B., Wang, T. & Isola, P.** (2024). The Platonic Representation Hypothesis. *ICML 2024* (*arXiv:2405.07987*).
18. **Wang, G., Baker, G., Gordon, J. & Murfet, D.** (2025). Embryology of a language model. *arXiv:2508.00331*.
19. **Watanabe, S.** (2009). *Algebraic Geometry and Statistical Learning Theory*. Cambridge University Press.
20. **Amari, S.** (2016). *Information Geometry and Its Applications*. Springer.
21. **Facco, E., d'Errico, M., Rodriguez, A. & Laio, A.** (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information (`TwoNN`). *Scientific Reports*, 7, 12140.
22. **Cheng, X. et al.** (2025). Emergence of a high-dimensional abstraction phase in language transformers. *ICLR 2025*.
23. **Sorscher, B., Ganguli, S. & Sompolinsky, H.** (2022). Neural representational geometry underlies few-shot concept learning. *PNAS*, 119(43), e2200800119.
24. **Jazayeri, M. & Ostojic, S.** (2021). Interpreting neural computations by examining intrinsic and embedding dimensionality of neural activity. *Current Opinion in Neurobiology*, 70, 113–120.

### Exterior Calculus, *Calculemus*, Empowerment, Control Barrier Functions, and Continual Consolidation
25. **Leibniz, G. W.** (1685 / 1890). *De Scientia Universali seu Calculo Philosophico* (*"Calculemus"*). In C. I. Gerhardt (Ed.), *Die philosophischen Schriften von Gottfried Wilhelm Leibniz*, Vol. VII, 198–203.
26. **Desbrun, M., Hirani, A. N., Leok, M. & Marsden, J. E.** (2005). Discrete Exterior Calculus (`DEC`). *arXiv:math/0508341*.
27. **Jiang, X., Lim, L.-H., Yao, Y. & Ye, Y.** (2011). Statistical ranking and combinatorial Hodge theory. *Mathematical Programming*, 127(1), 203–244.
28. **Arnold, V. I. & Khesin, B. A.** (1998). *Topological Methods in Hydrodynamics*. Springer.
29. **Arrow, K. J.** (1950). A difficulty in the concept of social welfare. *Journal of Political Economy*, 58(4), 328–346.
30. **Sen, A.** (1999). *Development as Freedom*. Oxford University Press.
31. **Klyubin, A. S., Polani, D. & Nehaniv, C. L.** (2005). Empowerment: A universal agent-centric measure of control. *IEEE Congress on Evolutionary Computation*, 1, 128–135.
32. **Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K. & Tabuada, P.** (2019). Control barrier functions: Theory and applications. *European Control Conference (ECC)*, 3420–3431.
33. **Agrawal, A. & Sreenath, K.** (2017). Discrete control barrier functions for safety-critical control of discrete systems with application to bipedal robot navigation. *Robotics: Science and Systems (RSS 2017)*.
34. **Burns, C., Ye, H., Klein, D. & Steinhardt, J.** (2023). Discovering latent knowledge in language models without supervision. *ICLR 2023*.
35. **Zou, A. et al.** (2023). Representation engineering: A top-down approach to AI transparency. *arXiv:2310.01405*.
36. **Biderman, D. et al.** (2024). LoRA learns less and forgets less. *Transactions on Machine Learning Research (TMLR)*.
37. **Lin, J. et al.** (2025). Continual learning via sparse memory finetuning. *arXiv preprint*.

---

## Defensive Prior-Art Disclosure & Open Licensing Notice (December 16, 2026 MST · v1.2.0)

This monograph—including all disclosed Causal-Fisher & Coifman–Lafon ($\alpha = 1$) reference-atlas extraction pipelines, split-half calibrated principal-angle seam locks, Two-Lock Strang-split reference-evaluator and parameter-nullspace `RLVR` architectures (`Eq. 2, 15–16`), simplicial 3-complex potential-gated trajectory pitch indicators (`Eq. 13`), four-term Verifiable Ontological Reward (`OM-RLVR`) formulations with additive discrete-time Consent Control Barrier Function penalties and always-on calibrated belief-vs-utterance honesty probes (`Eq. 17–21`), fixed-vector order-sensitive orthogonal transport registers with non-unitary post-write dirty-bit contraction (`Eq. 22`), counterfactual topological loop utility pricing (`Eq. 23`), hinged quadratic-zero control-anchored work waveguides (`Eq. 24`), matched-fork stepwise `GRPO` credit estimators (`Eq. 25`), and Fisher-ellipsoid sequential quadratic `L_\infty` KL consolidation protocols with exact post-update KL rechecks (`Eq. 26`; Equations 1–26; Tables 1–8; Figures 1–4, together with routine engineering equivalents and combinations thereof)—is published on **December 16, 2026 (MST / UTC−7)** as **enabling technical prior art** under **35 U.S.C. § 102(a)(1)**, **European Patent Convention (EPC) Article 54(2)**, **Japanese Patent Act Article 29(1)**, and **WIPO PCT Rule 33.1** to prevent exclusionary patent claims over verifiable mathematical AI alignment. Text and figures are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (noting that CC BY 4.0 governs copyright while patent-barring effect arises from public prior-art disclosure).

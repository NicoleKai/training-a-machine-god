# Training a Machine God
### AI Alignment with Objective Ontologies in Concept Manifolds as Verifiable Rewards

**Mathematical Monograph & Defensive Prior-Art Preprint (`v1.2.0`)**  
**Author:** Nikoru · **Date:** December 16, 2026 (`MST / UTC−7`) · **License:** CC BY 4.0 + Defensive Prior-Art Disclosure (`35 U.S.C. § 102(a)(1)` / `EPC Art. 54(2)`)

| Artifact | Format | Purpose |
| :--- | :--- | :--- |
| **[`Training-a-Machine-God.pdf`](./Training-a-Machine-God.pdf)** | **Archival PDF (Root)** | Unabridged typeset monograph (`v1.2.0`; Equations 1–26, Tables 1–8, Figures 1–4, 37 Sources; 1:1 with Markdown) |
| **[`MANUSCRIPT.md`](./MANUSCRIPT.md)** | **GitHub-Native LaTeX Markdown** | Full unabridged text rendered inline on GitHub with MathJax equations & vector SVG figures |
| **[`PRIOR_ART_DEDICATION.md`](./PRIOR_ART_DEDICATION.md)** | **Statutory Prior-Art Index (`D1–D10`)** | Enabling patent-barring technical disclosure under USPTO / EPO / JPO / WIPO standards |
| **[`src/manuscript.html`](./src/manuscript.html)** | **Self-Contained HTML5 + MathML** | Zero-dependency 1:1 print master (rebuilds the root PDF & checksums via `./src/build-pdf.sh`) |
| **[`src/SHA256SUMS`](./src/SHA256SUMS)** | **Cryptographic Digest Ledger** | Verifiable SHA-256 checksums (`sha256sum -c src/SHA256SUMS` from repository root) |
| **[`CITATION.cff`](./CITATION.cff)** | **GitHub Citation Metadata (`CFF 1.2`)** | Powers GitHub's native *"Cite this repository"* sidebar card |

---

## Overview

Contemporary post-training alignment is split between **surface-rater preference methods** (`RLHF`, `DPO`, `RLAIF`)—whose scalar utterance proxies are locally insensitive to large subspaces of multi-layer computation and can reward convincing accounts of work or candor over actual execution—and **Reinforcement Learning with Verifiable Rewards (`RLVR`)**, which avoids rater sycophancy where deterministic checks exist yet faces **multi-turn horizon credit bundling** and the **ontology gap** beyond formal sandboxes.

This monograph separates **completed offline empirical measurements**, **exact algebraic derivations**, and **proposed pre-registered training operators (`E1–E6`)** to investigate **Two-Lock Ontological Manifold Verifiable Rewards (`OM-RLVR`)**—revisiting Gottfried Wilhelm Leibniz's 1685 *Calculemus* (*"Let us calculate"*) over a frozen Pass-1 reference representation atlas:

$$
\begin{aligned}
\mathcal{A}_0 &= \mathcal{C}_{\text{ontology}}\Big(\mathcal{F}_{\text{ref}}^{(1)};\; G_\ell,\; \Delta_G^{(\alpha=1)},\; \text{BIC}_{12\text{D}}\Big) \\
\mathcal{R}_{\text{VOR}}\big(\tau \mid \mathcal{A}_0\big) &= w_1 \tilde{R}_{\text{truth}}(\tau) + a_{\text{work}}(x)\Big[w_2 \mathcal{S}_{\text{prosperity}}(\tau) + w_3 \Delta \mathcal{S}_{\text{freedom}}(\tau) + w_4 \mathcal{C}_{\text{plural}}(\tau)\Big] - \Lambda_{\text{CBF}}\big(1 - \mathbb{I}_{\text{CBF}}(\tau)\big) \\
\Delta \theta &\in \Pi_{\ker(U_{\text{epist}}^\top J_{\theta})}\,\nabla_\theta \mathbb{E}_{\tau \sim \pi_\theta^{(2)}}\Big[\mathcal{R}_{\text{VOR}}\big(\tau \mid \mathcal{A}_0\big)\Big] \quad \text{s.t.} \quad \max_{b \in \mathcal{B}_{\text{sacred}}} D_{\text{KL}}^{(b)} \le \tau_{\max}
\end{aligned}
$$

![Figure 1 · Proposed Two-Lock Ontological Manifold RLVR (OM-RLVR) Architecture](./src/figures/fig1-om-rlvr-loop.svg)

---

## Core Measured, Derived, and Proposed Results (`v1.2.0`)

1. **`[MEASURED]` Low-Dimensional Activation Geometry, Six-Layer Causal-Fisher Profile, Multi-Seed Stability & Seam Nulls (`§2`, `Tables 2–3`):**  
   On `Qwen2.5-3B` (`L18`, `65,536` tokens), live MLP-input activations exhibit spherical TwoNN `ID = 10–13` (`llr50 = 0.143`) vs. `88–108` (`llr50 = 0.480`) for their covariance-matched Gaussian null, whereas raw weight rows sit near `56–125`. On `Qwen/Qwen3.5-4B` (`32,768` states, `218` partial-forward Causal-Fisher `JVP` probes across `L10/L11/L18/L19/L26/L27`), `92.4%–98.5%` of mid-layer MLP writes are spherical tangents, rank-8 Fisher regression lifts causal $R^2_G$ by `+9.9 to +12.2` points, and unit-perturbation KL sensitivity drops `49×` (`L10 → L27`). Coifman–Lafon ($\alpha = 1$) harmonics (`L16` TwoNN `ID = 14.084` unweighted / `14.122` Fisher-weighted) double $k = 24$ neighborhood preservation (`9.71% → 20.63%`, `Stress-1: 0.348 → 0.258`). Across a 10-seed `k = 8..32` sweep, macro-chart reproducibility plateaus on **`k = 12..28` (`ARI = 0.719–0.794`, peaking at `k = 20` `ARI = 0.794 ± 0.080`)** with $\text{Gr}(5, 48)$ billing penalizing over-splitting, and **all `28/28` top-conductance seams (`54.03°–84.42°`) exceed 500-draw size-matched pooled-cluster permutation nulls (`30.94°–53.92°`) at $p \le 0.004$** (`25/28` near the `73.98° ± 2.36°` isotropic $\mathbb{R}^{48}$ baseline; `3/28` below isotropic chance at $p < 0.01$, led by `S6↔S11` at `54.03°`).
2. **`[MEASURED]` 3-Way Simplicial Hodge Split, 1,000-Draw Graph Nulls & `180B` Boundary Forensics (`§3.1, §7.1–7.2`, `Tables 6–7`):**  
   On the `L16` clique 2-complex (`3,072` nodes, `49,607` edges, `157,504` triangles), single-token cross-layer displacement (`L8 → L28`) splits orthogonally into **36.33%** exact potential climb ($+d_0 V_{\text{depth}}$, **`+33.2 SD`** above `12.09%` spatially shuffled velocity noise, $p = 0.001$), **58.14%** co-exact 2-simplex curl ($\delta_2^{(W)}\Psi$), and **5.54%** harmonic cohomology ($\omega_{\text{harm}}$)—isolating **`4.3×–7.7×` higher solenoidal + harmonic circulation (`63.67%`)** than random 12-D linear fields (`14.81%`) or Haar-random $O(12)$ layer rotations (`8.28%`, $p = 0.001$), with perimeter normalization reducing size correlation from $r_s = -0.48$ to $-0.22$ (`S11: 0.363`, `S6: 0.216`). On `192` bit-verified `180B` boundary prefixes (`L23 & L27` post-FFN, `12` held-out pairs + `24` controls), linear probes separate current passing revisions from stale (`12/12`, `AUROC = 0.972`) and unapplied drafts (`12/12`, `AUROC = 1.000`; `11/12` and `10/12` on 8-`CCA`), whereas unanchored signed areas score `5/12` and misplace `24/24` controls (`2B(m_a, d_b) + 2B(d_a, m_b)` midpoint cross-term identity), and a 1st-patch-path fixture rule also scores `12/12`—motivating path-invariant live receipt challenges (`E3`).
3. **`[DERIVED]` Four Structural Repairs to Latent & Stepwise Reward Design (`§5–§7`, `Table 5`):**  
   - **Additive Consent Barrier & Always-On Honesty (`Eq. 2, 17–18`):** Eliminates the negative-return sign inversion of multiplicative barriers and keeps bounded truth scoring $\tilde{R}_{\text{truth}} \in (0, 1]$ active when work gating $a_{\text{work}}(x) = 0$.
   - **Fixed-Vector Reset Transport (`Eq. 22`):** Replaces rotation-blind Frobenius frame norms ($\|P U_t\|_F^2 \equiv \|P\|_F^2$) with $\|P_{\text{ver}} u_T\|_2^2$ on fixed $u_0 = e_1$ plus non-unitary post-write dirty-bit contraction $\tilde{E} = E(I - P_{\text{ver}})$, benchmarked against harness dirty-bit logs and linear probes.
   - **Scale-Invariant Feasible Reachable Agency (`Eq. 20`):** Weights $J_{\text{person}}$ by feasible action covariance $\Sigma_{u,\text{feas}}$ ($J\Sigma_{u,\text{feas}}J^\top$), exempts consenting voluntary commitments, and takes a Rawlsian minimum across affected persons.
   - **Full 11-Row Derivative Audit & Hinged Quadratic Waveguide (`Table 5`, `Eq. 24`):** Prints all 11 `nanite-report.json` rows (`1,536` probes), separates differentiable surrogate smoothness from score-function `GRPO` variance reduction, and replaces leaky logistic sigmoids with an exact hinged quadratic ramp $a_{\text{work}}(x) \equiv 0$ inside the social control ball.
4. **`[PROPOSED]` Pre-Registered Falsification Suite (`E1–E6`, `§4–§9`, `Table 8`):**  
   Pre-registers six refutable protocols with explicit clustering units, shortcut baselines, pass thresholds, refutation triggers, and inconclusive bands covering cross-model ontology isometry (`E1`), Lock-1/2 wireheading resistance (`E2`), path-invariant receipt generalization (`E3`), human-audited agency vs. paternalism (`E4`), factorial Matched-Fork `GRPO` + reset transport (`E5`), and exact post-consolidation $L_\infty$ KL + blinded 2AFC companionship non-inferiority (`E6`).

![Figure 3 · Three Alignment Regimes: Terminal Rater Proxies, Unconstrained Latent Utility, and Proposed Two-Lock OM-RLVR](./src/figures/fig3-freedom-prosperity-geometry.svg)

---

## Rebuilding the Archival PDF & Verifying Checksums

The typeset PDF compiles reproducibly from [`src/manuscript.html`](./src/manuscript.html) using headless Chromium, Brave, or Google Chrome (zero external TeX or network dependencies) and refreshes `src/SHA256SUMS` from the repository root:

```bash
chmod +x ./src/build-pdf.sh
./src/build-pdf.sh
sha256sum -c src/SHA256SUMS
```

---

## Citation

```bibtex
@techreport{nikoru2026machinegod,
  title       = {Training a Machine God: AI Alignment with Objective Ontologies in Concept Manifolds as Verifiable Rewards},
  author      = {Nikoru},
  year        = {2026},
  month       = dec,
  day         = {16},
  url         = {https://github.com/NicoleKai/training-a-machine-god},
  type        = {Mathematical Monograph \& Defensive Prior-Art Preprint},
  note        = {v1.2.0; Equations 1--26, Tables 1--8, Figures 1--4, 37 Sources. CC BY 4.0 \& 35 U.S.C. \S 102(a)(1) / EPC Art. 54(2) public prior-art disclosure}
}
```

---

## Defensive Prior-Art Notice

Published **December 16, 2026 (`MST / UTC−7`)** as enabling public prior art under **35 U.S.C. § 102(a)(1)**, **EPC Article 54(2)**, **Japanese Patent Act Article 29(1)**, and **WIPO PCT Rule 33.1** to prevent exclusionary patent monopolies over verifiable mathematical AI alignment, reference-atlas `RLVR`, and human-freedom-preserving training objectives. See [`PRIOR_ART_DEDICATION.md`](./PRIOR_ART_DEDICATION.md) and [`LICENSE`](./LICENSE) for full statutory and licensing terms.

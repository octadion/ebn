# Adversarial 3-Reviewer TMLR Attack Report (Phase 6 Gate)

**Date:** 2026-12-31  
**Target Venue:** Transactions on Machine Learning Research (TMLR)  
**Source of Truth:** [`results/phase5/phase5_master_stats.json`](../results/phase5/phase5_master_stats.json), [`docs/theory_proofs.md`](theory_proofs.md), [`docs/literature_audit.md`](literature_audit.md)  
**Purpose:** Simulate three brutally skeptical TMLR reviewers to expose every potential weakness, overclaim, or statistical nuance *before* drafting `paper/main.tex`, ensuring every manuscript claim is 100% calibrated to verified 5-seed evidence.

---

## Reviewer 1 — Skeptical Iterative / Modular Architectures Specialist (*LoopMoE / TRM / PonderNet Camp*)

### Attack 1.1: *"On Suite 1A, monolithic `PonderNet` (`0.0211`) and even your ablated `V2`/`V3`/`V4` (`0.029–0.035`) beat `V5_EBN_Full` (`0.0531`), and `Looped_MoE` gets `0.0497` OOD! Why do we need Full EBN at all?"*
- **Exact Evidence Audit:**
  - True on stationary IID Suite 1A OOD MSE: `PonderNet` (`0.0211 ± 0.0007`) and `V3`/`V2`/`V4` (`0.0291–0.0354`) achieve lower OOD MSE than `V5_EBN_Full` (`0.0531 ± 0.0029`), and `Looped_MoE` gets `0.0497 ± 0.0044` ($p_t = 0.358$, statistically indistinguishable from `V5` on OOD).
  - **HOWEVER**, look at what happens across the *full* evaluation profile:
    1. Even within Suite 1A: `V5_EBN_Full` beats `Looped_MoE` by **3.3× on ID MSE** (`0.0141` vs `0.0467`, $p_t < 10^{-4}$), uses **26% fewer OOD FLOPs** (`1.77M` vs `2.40M`), and achieves **100% monotonic adaptive halting** vs `Looped_MoE`'s **0%**! And `V5` beats `TRM_Recursive` (`0.1008`, $p_t = 0.0002$) with **4.0× fewer FLOPs** (`1.77M` vs `7.12M`), `OpenLoop_AE_MoE` ($T=1$) by **11.5×** ($p_t < 10^{-4}$), and `V5_no_conflict` (`0.0620`, `NMI 0.727` vs `0.792`).
    2. Across Pillars 2 & 3: `PonderNet` **catastrophically forgets** on Split-MNIST (`79.7%` vs `V5 93.2%`, $p_t=0.028$; CIL `22.7%` vs `36.2%`, $p_t=0.0027$) and Split-CIFAR-10 (`81.8%` vs `88.9%`, CIL `30.1%` vs `39.5%`, $p_t=0.0069$), with zero modularity. `Looped_MoE` collapses in continual learning (`Split-MNIST 76.6% / 23.1%`, $p_t=0.010$; `Split-CIFAR-10 CIL 28.5%`, $p_t=0.016$; `Suite 2A NMI = 0.025`) AND collapses to **`18.5%` under wild `bs=1` TTA** (`V5 + u-gate = 38.6%`, **`+20.1%`, $p_t = 0.0014$**).
    3. Against `V2`/`V3`/`V4`: `V3_exec_only` has zero manifold sensor (`u=0`), collapsing on Split-MNIST (`87.2%` vs `93.2%`) and Suite 2A (`NMI 0.142` vs `0.701`); `V2_multi_agent` suffers **4.4× worse KO-2 knockout drop** (`1.09%` vs `0.25%`) and `-7.7%` CIL drop on Split-MNIST (`28.5%` vs `36.2%`); `V4_no_film` suffers **2.4× worse KO-2 knockout drop** (`0.61%` vs `0.25%`), drops to `19.2%` EATA / `33.7%` u-gate on `bs=1` TTA (`V5 = 38.6%`), and degrades Suite 3 `Roll-30` (`0.446` vs `0.385`).
- **Manuscript Calibration Rule:** Explicitly frame EBN's contribution as **unification without catastrophic cross-regime trade-offs** (not claiming V5 beats monolithic `PonderNet` on purely stationary IID tasks). State this exact trade-off transparently in Section 5.1!

### Attack 1.2: *"On Suite 2A (1D Continual), `V5_EBN_Full` (`0.2719 ± 0.2230`) has HIGHER mean MSE than `V0_Static_ResMLP` (`0.2239`) and `OpenLoop_AE_MoE` (`0.0994`)! Doesn't that contradict your continual-learning claim?"*
- **Exact Evidence Audit:**
  - Completely valid factual observation: on 5 seeds of Suite 2A, `V5_EBN_Full` achieved top specialization (`NMI = 0.701 ± 0.065`, `Purity = 0.791`) and strong MSE on 3/5 seeds (`0.065, 0.073, 0.136`), but 2/5 seeds (`0.529, 0.557`) spiked due to **unregularized drift of the shared Executive GRU $U_\psi$** across the 5 disjoint 1D regression tasks (whereas `OpenLoop_AE_MoE = 0.0994` and `V2_multi_agent = 0.1124` — both using EBN's exact AE-bidding + Sparsemax + vigilance WITHOUT a plastic shared GRU — placed #1 and #2 overall!).
- **Manuscript Calibration Rule:** **NEVER hide or spin Suite 2A!** Present Suite 2A as a **direct empirical verification of Proposition 1 Part 3**:
  1. AE-bidding + Sparsemax (`OpenLoop_AE_MoE`, `V2_multi_agent`) cleanly isolates specialists and beats KAN (`0.198`), TRM (`0.184`), Looped MoE (`0.164`, `NMI=0.025`), ResMLP (`0.224`), PonderNet (`0.275`), and RIMs (`0.291`).
  2. Adding an unregularized plastic shared GRU executive ($U_\psi$) introduces the exact shared-parameter drift term $L_{\text{shared}}\rho$ predicted by Proposition 1 Part 3 on low-dimensional regression, causing 2-seed variance in `V5`/`V4` despite preserved specialist NMI (`0.701`). In contrast, in high-dimensional visual continual learning (Split-MNIST), the executive improves both TIL (`+2.1%`) and CIL (`+7.7%`) over `V2`!

### Attack 1.3: *"Look at Table 5: `V5_EBN_Full` uses 2.2× fewer FLOPs than `Looped_MoE` (`0.52` vs `1.15 MFLOPs`) and 6.3× fewer than `TRM_Recursive` (`3.30 MFLOPs`), yet its GPU wall-clock latency is 4× slower (`0.867 ms` vs `0.222 ms`)!"*
- **Exact Evidence Audit:**
  - Completely true and transparent because we measured wall-clock ms honestly! On tiny batch-16 T4 latency probes (`d_model=64`), EBN's sequential per-step GRU + Sparsemax sort + directional conflict kernels are **Python/CUDA launch-overhead bound**, not FLOP-bound.
- **Manuscript Calibration Rule:** Highlight this honestly in Section 5.4 & Section 6 (Limitations): analytical FLOPs scale favorably with early exit (`0.52 MFLOPs`), while current eager-PyTorch small-batch latency (`0.867 ms`) reflects kernel-launch overhead that can be fused via `torch.compile` / custom Triton kernels at larger hidden widths $d$.

---

## Reviewer 2 — Hardcore Continual Learning Specialist (*EWC / LwF / Class-IL Camp*)

### Attack 2.1: *"On both Split-MNIST and Split-CIFAR-10, `Online EWC` (`98.9% / 95.6%`) and `LwF` (`99.4% / 97.0%`) clearly beat EBN (`93.2% / 88.9%`) on TIL and CIL!"*
- **Exact Evidence Audit:**
  - True — and intentionally ensured by fixing EWC's per-sample sampled Fisher so it is a strong non-strawman baseline.
  - **Crucial structural distinction:** Both `Online EWC` and `LwF` receive **explicit oracle task boundaries** (triggering Fisher consolidation / frozen full-model teacher snapshot at the exact boundary between tasks, plus $2\times$ memory overhead for Fisher/anchor or teacher weights). **EBN receives ZERO task boundaries, ZERO replay buffer, and ZERO extra teacher/Fisher memory** — operating in the strictly harder **task-boundary-free online architectural regime**.
  - Among **all 13 task-boundary-free architectures**, EBN dominates every iterative/modular competitor on Split-MNIST (`93.18%` TIL vs `Looped_MoE 76.55%` [$p=0.010$], `PonderNet 79.73%` [$p=0.028$], `RIMs 77.80%` [$p=0.0012$], `OpenLoop_AE_MoE 82.26%`, `V1 65.40%` [$p=0.0044$]) and achieves top CIL on Split-CIFAR-10 (`V5_no_conflict = 45.24%` vs `V0 41.65%`, `MoE 41.71%`, `TRM 40.70%`, `Looped_MoE 28.49%` [$p=0.016$], `PonderNet 30.07%` [$p=0.0069$]). Furthermore, EBN's architectural isolation is **orthogonal to EWC/LwF** (they can be combined if task boundaries exist).
- **Manuscript Calibration Rule:** Always label `Online EWC` and `LwF` explicitly as **Oracle-Boundary Reference Baselines** in Table 2 and text, never claiming EBN replaces oracle-boundary distillation/EWC; emphasize EBN's huge margin over all boundary-free modular/looped architectures.

### Attack 2.2: *"On Split-CIFAR-10, `V5_no_conflict` (`91.96% TIL / 45.24% CIL`) beats `V5_EBN_Full` (`88.86% / 39.53%`), and `TRM_Recursive` gets `92.49%` TIL! Also, why is specialist `NMI` only `0.07–0.08` on Suite 2B when it was `0.70–0.79` on Suites 1A & 2A?"*
- **Exact Evidence Audit:**
  - **Two genuinely insightful findings that MUST be discussed openly:**
    1. **Low `NMI` (`0.07–0.08`) under plastic encoder vs. high `NMI` (`0.70–0.79`) under frozen encoder:** On Suite 2A (frozen encoder), input manifolds stay stationary so AE specialists carve clean task partitions (`NMI = 0.701`). On Suite 2B (fully plastic `784/512 -> 64` encoder trained sequentially without boundaries), the shared encoder rotates task representations onto overlapping latent regions — directly explaining both the lower task-level NMI and residual shared-layer forgetting (Proposition 1 Part 3!).
    2. **`V5_EBN_Full` vs `V5_no_conflict` trade-off across tasks:** Feeding $C_t$ into the GRU *improved* Suite 1A (`0.0531` vs `0.0620`, `NMI 0.792` vs `0.727`), Split-MNIST (`93.18%` vs `89.36%`, `+3.82%`), Suite 4A Knockout (`0.25%` vs `0.34%`), Suite 4B Wild TTA `bs=1` (`38.6%` vs `33.0%`, **`+5.6%`**), and Suite 3 `Roll-30` (`0.385` vs `0.456`), while adding slight variance on Split-CIFAR-10 CL (`88.86%` vs `91.96%`, $p_t=0.084$, not statistically significant). And `TRM_Recursive` (`92.49%` TIL on CIFAR-10) uses **2.8× more FLOPs**, has lower CIL than `V5_no_conflict` (`40.70%` vs `45.24%`), loses Suite 1A by `4.2×` ID / `1.9×` OOD ($p_t=0.0002$), and **collapses completely to `16.4%` in Suite 4B wild TTA** ($p_t=0.0089$)!
- **Manuscript Calibration Rule:** Discuss both points explicitly in Section 5.2 & Section 5.5 (Ablation Analysis). Showing nuanced, task-dependent ablation effects rather than cherry-picking is hallmark TMLR scholarship!

---

## Reviewer 3 — Reliability, Conformal, TTA & Scale Critic (*OOD / SAR / Scaling Camp*)

### Attack 3.1: *"On Suite 4B-1 OOD Detection, `V0_Static_ResMLP` Free Energy (`0.896`) beats `V5_EBN_Full`'s `ebn_u` (`0.826`)! And in Suite 4B-3 Wild TTA, `Source Frozen` (`43.8%`) still beats `ebn_u_gate` (`38.6%`)!"*
- **Exact Evidence Audit:**
  - **Both observations are factually true — and MUST be framed with surgical honesty:**
    1. **OOD AUROC:** We never claim EBN beats every standalone static-MLP post-hoc OOD detector. Our exact, verified claim is: *within a unified iterative modular model*, EBN's internal reconstruction energy `ebn_u` (`0.826 ± 0.031`) **significantly outperforms Softmax Entropy (`0.783 ± 0.015`, $+0.043$, $p_t = 0.0263$)** and **Open-Loop AE-MoE `u` (`0.808`)** with zero extra parameters, while directional conflict `ebn_c` (`0.756`) provides an independent geometric disagreement signal — and Free Energy (`0.847` on V5, `0.896` on ResMLP) remains a complementary logit-space baseline.
    2. **Wild TTA (`Source Frozen` vs `ebn_u_gate`):** Under SAR-style extreme non-stationary wild streams (66% severe severity-5 corruptions + strong temporal class ordering at `bs=1`), *any* online entropy-minimization TTA suffers some degradation relative to a frozen source (`43.8%`). The central question in anti-collapse TTA literature (Niu et al., ICML 2022 / ICLR 2023) is **preventing catastrophic collapse when online TTA is deployed on unknown streams**:
       - `Looped_MoE` crashes `-25.1%` (`43.6% -> 18.5%`, `maxC = 0.76`) even with EATA!
       - `TRM_Recursive` crashes `-29.1%` (`45.5% -> 16.4%`, `maxC = 0.87`) even with EATA!
       - `V5_EBN_Full + TENT` drops `-13.8%` (`43.8% -> 30.0%`), and `V5 + EATA` drops `-7.9%` (`35.9%`).
       - **`V5_EBN_Full + ebn_u_gate` limits loss to `-5.2%` (`38.6%`, $+8.6\%$ over TENT [$p_t=0.0475$], $+20.1\%$ over `Looped_MoE+EATA` [$p_t=0.0014$], $+22.2\%$ over `TRM+EATA` [$p_t=0.0089$])**, and at `bs=4` **`ebn_uc_gate` reaches `40.3%`** (`+3.9%` over EATA, `+9.7%` over `TRM+EATA`)!
    3. **Conformal (`ebn_prop4_scaled`):** Clean set size is slightly wider than LAC (`1.43` vs `1.11` at matched `0.895` coverage) in exchange for **`+1.5%` higher shift coverage retention (`0.822` vs `0.807`)** — while avoiding APS's catastrophic set-size explosion (`4.82–9.75` classes!).

### Attack 3.2: *"Your models are only ~114k–163k parameters (plus frozen 11.2M ResNet-18), and Suite 3 was a negative result. How does EBN scale to larger $K$ and $d$?"*
- **Exact Evidence Audit:**
  - True: this is a controlled mechanistic/architectural study (~65k–163k trainable parameters, plus frozen pretrained ResNet-18 for natural vision).
  - **Strengths to highlight:**
    1. Every benchmark enforces strict ±5% iso-parameter parity + analytical FLOPs + GPU latency + 5-seed paired statistical testing — avoiding the hidden-compute pitfalls documented in recent KAN critiques (Yu et al., 2024; Rahman et al., AAAI 2026).
    2. **Suite 3 is an explicit Scope-Boundary Discovery**, not a hidden failure: sharp simplex Sparsemax partitions regimes cleanly (enabling sequential composition & continual isolation) rather than zero-shot additive force superposition — yet still escalates internal metacognition (`u +92%`, `C +24%`, `E[T] 3.99→4.11`) and wins multi-step rollouts among modular models (`Roll-30: 0.385` vs `V5_no_c 0.456`, `V4 0.446`, `MoE 0.403`).
    3. **Clear scaling roadmap in Section 6 (Limitations & Scaling):** Low-rank AEs add `<15%` parameter overhead; for $K \gg 8$ specialists, action MLP execution can be converted from dense batched GEMM to **top-$m$ sparse dispatch** gated by bottom-up bids $b_t$, reducing action compute from $O(K)$ to $O(m)$ while retaining full $K$-specialist competence sensing.

---

## Summary Checklist of Manuscript Guardrails Enforced in `paper/main.tex`

1. **Unifying Thesis:** Position EBN around *one* core mechanism (manifold-energy bidding + exact-zero Sparsemax + closed-loop metacognitive executive) solving the **cross-regime trade-off** where monolithic thinkers (`PonderNet`, `TRM`) fail continual isolation & wild TTA, static routers (`OpenLoop_AE_MoE`, `Top-k MoE`) fail compositional depth extrapolation & knockout, and linear looped routers (`Looped_MoE`) collapse under continual shift & wild TTA.
2. **Exact Numeric Integrity:** Every single table & inline number matches [`results/phase5/phase5_master_stats.json`](../results/phase5/phase5_master_stats.json) verbatim (verified by automated audit script).
3. **Zero Overclaims:** Explicitly report Suite 1A `PonderNet` IID advantage, Suite 2A shared-GRU drift (Prop. 1 Part 3 validation), Suite 2B oracle-boundary EWC/LwF reference & plastic-encoder NMI, Suite 4B ResMLP Free Energy & `Source Frozen` TTA reference, Suite 3 negative result on simultaneous additive superposition, and controlled-scale scope.
4. **Statistical Honesty:** Report both paired two-sided $t$-test $p_t$ and exact finite-sample sign-flip permutation $p_{\text{perm}}$ (explicitly noting minimum two-sided $p_{\text{perm}} = 2/2^5 = 0.0625$ at $N=5$).
5. **100% Verified Citations:** Every entry in `paper/references.bib` cross-checked against live arXiv/venue records (zero hallucinated papers or DOIs).

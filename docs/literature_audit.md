# Literature Landscape & Novelty Verification Audit (Phase 1 — Checkpoint 1)

**Date:** 2026-12-30  
**Target Architecture:** Executive-Bidding Networks (EBN)  
**Verification Policy:** Every paper cited below has been verified via live web/arXiv search. Zero hallucinated references.

---

## 1. Executive Summary & Novelty Verdict

**Question:** Does any existing published or preprint paper (through December 2026) combine all four core EBN mechanisms:
1. **(a) Intrinsic Manifold Competence Sensing:** Fixed pool of $K$ specialists, each equipped with a low-rank bottleneck autoencoder ($r \ll d$) computing label-free reconstruction energy $E_k(z_t) = \frac{1}{d}\|z_t - d_k(e_k(z_t))\|_2^2$ on $\text{sg}(z_t)$ inside an iterative latent workspace, trained via stop-gradient Amortized-EM;
2. **(b) Honest Bidding + Exact-Zero Sparsemax Arbitration:** Bottom-up competence bids anchored to $-E_k(\text{sg}(z_t))/\tau_b$, arbitrated by a stateful top-down executive via exact-zero Sparsemax $w_t = \text{Sparsemax}(-\text{sg}(E(z_t))/\tau_b + \alpha W_{\text{arb}} s_t)$;
3. **(c) Closed-Loop Metacognitive Executive:** A stateful GRU executive $U_\psi$ explicitly monitoring *both* manifold OOD energy $u_t = \min_k \text{sg}(E_k(z_t))$ and inter-specialist epistemic conflict $C_t$, emitting top-down zero-initialized FiLM modulation $g_t$, step-size damping $\eta_t$, and PonderNet adaptive halting $\lambda_t$;
4. **(d) Unified Continual Learning + Conformal/TTA Guarantees:** Exact-zero gradient isolation ($w_{t,k}=0 \implies \nabla_{\theta_k}\mathcal{L}=0$) for task-boundary-free, replay-free continual learning AND a single internal metacognitive score $S(x) = u_{T^*} + \gamma C_{T^*}$ driving OOD detection, Split Conformal Prediction, and anti-collapse Test-Time Adaptation (TTA)?

**Verdict: NO near-identical paper exists.**  
However, our audit uncovered **four high-overlap recent (2025–2026) and classic papers** that cover *individual subsets* of these mechanisms. Addressing these explicitly in Related Work and experimental ablations is mandatory to survive ICLR/NeurIPS peer review:

1. **Autoencoder reconstruction error as an MoE routing signal:** *Expert Gate* (Aljundi et al., CVPR 2017), *Compression is Routing* (Tang, Dec 2025, `arXiv:2512.16963`), and *Progressive MoE with Autoencoder Routing* (Ji et al., Jan 2026, `arXiv:2601.09305`).
2. **Iterative looping combined with MoE:** *LoopMoE* (Chen et al., June 2026, `arXiv:2606.04438`) and *Mixture-of-Recursions (MoR)* (Bae et al., NeurIPS 2025, `arXiv:2507.10524`).
3. **Sparsemax/sparse probability maps in MoE & continual learning:** *How Sparse Probability Maps Shape MoE Routing* (Brogueira, Treviso & Couceiro, 2026, `arXiv:2610.06677` / `2606.01509`) and *SETA* (Siddika et al., June 2026, `arXiv:2606.07500`).
4. **Modular competition through a shared workspace:** *RIMs* (Goyal et al., ICLR 2021) and *Shared Global Workspace* (Goyal et al., ICLR 2022).

**Sharp Differentiation Thesis (Our Paper's Positioning):**
Prior works split into three disconnected silos: (i) *open-loop reconstruction routers* (Expert Gate, Compression is Routing, PMoE) that select a single static expert in one shot (and typically require task-boundary spawning); (ii) *looped/adaptive-depth models* (PonderNet, Deep Thinking, Looped Transformers, MoR, LoopFormer, LoopMoE) that iterate blindly or route via unconstrained linear classifiers prone to score co-adaptation and lacking intrinsic competence/OOD awareness; and (iii) *modular cognitive networks* (RIMs, Shared Global Workspace) that rely on key-query attention without generative competence sensors, exact-zero gradient isolation, adaptive halting, or epistemic conflict monitoring. **EBN unifies these into a single closed-loop internal-agency dynamical system** where *compression-anchored bottom-up bidding* prevents linear-router score co-adaptation (directly answering Brogueira et al., 2026) and encoder collapse (Amortized-EM), while *top-down metacognitive arbitration* over $(u_t, C_t)$ simultaneously unlocks compositional depth extrapolation, replay-free continual learning, self-healing under specialist knockout, calibrated conformal sets, and collapse-free TTA.

---

## 2. Five-Cluster Literature Audit (Verified Citations)

### Cluster 1: Adaptive / Looped Latent Reasoning
| Work | Venue / ID | Core Mechanism | Overlap & Key Gap vs. EBN |
| :--- | :--- | :--- | :--- |
| **ACT** (Graves, 2016) | `arXiv:1603.08983` | Scalar halting probability halting recurrent steps via cumulative threshold. | Single monolithic block; unstable training / hyperparameter sensitivity; no specialists or OOD/conflict sensing. |
| **PonderNet** (Banino, Balaguer & Blundell, 2021) | `arXiv:2107.05407` | Differentiable probabilistic halting with geometric prior KL regularization. | EBN directly adopts PonderNet's truncated geometric halting prior, but feeds the halting controller rich metacognitive signals $(u_t, C_t, \delta_t)$ and pairs it with competitive manifold specialists. |
| **Deep Thinking** (Schwarzschild et al., 2021) & **Recall / Extrapolation without Overthinking** (Bansal et al., 2022) | NeurIPS 2021; NeurIPS 2022 | Weight-tied recurrent nets extrapolating to harder algorithmic instances (Prefix Sum, 2D Mazes, Chess) via test-time iteration + recall skip connections / progressive loss. | Monolithic blind iteration (no specialists, no adaptive halting, requires manual iteration budgets or fixed overthinking fixes). Direct benchmark inspiration for our Suite 1B. |
| **COCONUT** (Hao et al., 2024) | `arXiv:2412.06769` | Continuous latent thoughts fed back into an LLM to simulate BFS reasoning without discrete token commitment. | Operates inside monolithic autoregressive LLM without specialist modularity, competence energy, or continual-learning isolation. |
| **Reasoning with Latent Thoughts** (Saunshi et al., 2025) | ICLR 2025 (`arXiv:2502.17416`) | Theoretical & empirical proof that looping a $k$-layer Transformer $L$ times simulates $T$ steps of CoT and isolates depth from parameter count. | Dense monolithic looped block; fixed loop count; no competitive specialist routing or epistemic conflict monitoring. |
| **Hierarchical Reasoning Model (HRM)** (Wang et al., 2025) | `arXiv:2506.21734` (June 2025) | Two interdependent recurrent modules (high-level slow planner + low-level fast execution) solving Sudoku, Mazes, and ARC-AGI with ~27M params without CoT text. | Monolithic dual-timescale recursion without modular specialist pools, manifold competence sensors $E_k$, Sparsemax continual isolation, or metacognitive OOD/TTA monitoring. |
| **Tiny Recursive Model (TRM)** (Jolicoeur-Martineau, 2025) | `arXiv:2510.04871` (Oct 2025) | Simplifies HRM to a single tiny 2-layer weight-tied network iteratively refining a latent scratchpad $z_t$ and answer state $y_t$ (~7M params, strong ARC-AGI generalization). | Direct iso-parameter baseline (`TRM_Recursive`) in our benchmarks. Strong monolithic recursive thinker, but lacks modular specialists, competence bidding, continual-learning isolation, and OOD/conflict gating. |
| **Mixture-of-Recursions (MoR)** (Bae et al., 2025) | NeurIPS 2025 (`arXiv:2507.10524`) | Lightweight routers assign dynamic per-token recursion depths over parameter-shared recursive layers. | Token-level adaptive recursion over shared layers, but lacks manifold-energy specialists, exact-zero Sparsemax isolation, FiLM modulation, and epistemic conflict signals. |
| **LoopFormer** (Jeddi, Ciccone & Taati, 2026) | ICLR 2026 (`arXiv:2602.11451`) | Elastic-depth looped Transformers conditioned on internal time & step-size via shortcut-consistency training. | Solves test-time depth elasticity for monolithic looped blocks, not modular competitive specialists, continual learning, or metacognitive OOD/TTA control. |
| **Thinking Deeper, Not Longer** (2026) & **Gated Recurrent Transformers** (Hegazy, Alanwar & Elhoushi, 2026) | `arXiv:2603.21676`; `arXiv:2608.15062` (Mar/Aug 2026) | Depth-recurrent Transformers with prelude/shared-core/coda structure and elementwise recurrent modulation gates for latent compositional reasoning. | Monolithic depth-recurrent blocks; no competing manifold-competence specialists, exact-zero continual isolation, or epistemic conflict $C_t$. |
| **LoopMoE** (Chen et al., 2026) | EMNLP 2026 (`arXiv:2606.04438`) | Combines weight-shared looped layers with Top-$k$ MoE and iteration-conditioned `Iter-AdaLN`. | **High-salience concurrent work (direct `Looped_MoE` baseline).** Differs sharply: LoopMoE uses learned linear top-$k$ routers, fixed loop counts, no autoencoder competence energy, no exact-zero Sparsemax continual isolation, no epistemic conflict $C_t$, and no adaptive halting or conformal/TTA guarantees. |

### Cluster 2: Modular / Multi-Agent / Cognitive Architectures
| Work | Venue / ID | Core Mechanism | Overlap & Key Gap vs. EBN |
| :--- | :--- | :--- | :--- |
| **RIMs** (Goyal et al., 2021) | ICLR 2021 (`arXiv:1909.10893`) | Independent recurrent mechanisms competing via input key-query attention; sparse cross-module communication. | Direct baseline in our paper. Uses learned dot-product attention (no generative manifold competence sensor $E_k$), soft/top-$k$ selection without Sparsemax simplex isolation, no top-down stateful metacognitive executive, and no adaptive halting. |
| **Shared Global Workspace** (Goyal et al., 2022) | ICLR 2022 (`arXiv:2103.01197`) | Bandwidth-limited shared workspace mediating broadcast/competition among neural modules (inspired by Global Workspace Theory). | EBN shares the GWT workspace metaphor ($z_t$), but replaces opaque attention competition with explicit compression-energy bidding $E_k(z_t)$, exact-zero Sparsemax arbitration, FiLM top-down control, and metacognitive signals $(u_t, C_t)$. |
| **Asynchronous Coagent Networks** (Kostas, Nota & Thomas, 2020) | ICML 2020 | Stochastic neural units acting as semi-autonomous RL coagents trained via policy gradients (CPGA). | RL policy-gradient credit assignment (high variance, discrete stochastic units), not differentiable end-to-end latent workspace computation with Amortized-EM manifold energy. |
| **Decentralized RL via Local Economic Transactions** (Chang et al., 2020) | ICML 2020 | Society of self-interested primitive agents bidding in a Vickrey auction to buy/sell state-transition control. | Conceptual ancestor of "internal bidding", but operates in discrete RL MDPs via auction payments rather than continuous differentiable latent workspaces with autoencoder competence sensors and top-down executive arbitration. |
| **A Path Towards Autonomous Machine Intelligence** (LeCun, 2022) | OpenReview Position Paper (2022) | Proposes modular JEPA cognitive architecture featuring a top-down **Configurator** modulating world-model subsystems. | Blueprint/position paper rather than a concrete differentiable architecture; EBN instantiates a concrete closed-loop Configurator ($g_t$ FiLM vector emitted by executive $U_\psi$) coupled with bottom-up manifold specialists. |
| **Growing Neural Cellular Automata** (Mordvintsev et al., 2020) | Distill 2020 | Local grid update rules yielding emergent self-organization and regeneration after damage. | Inspires our Suite 4A knockout self-healing test; NCA uses homogeneous identical cell weights, whereas EBN coordinates heterogeneous specialized modules via a metacognitive executive. |

### Cluster 3: Energy, Equilibrium & Biologically Motivated Models
| Work | Venue / ID | Core Mechanism | Overlap & Key Gap vs. EBN |
| :--- | :--- | :--- | :--- |
| **Deep Equilibrium Models (DEQ)** (Bai, Kolter & Koltun, 2019) | NeurIPS 2019 | Root-finding for infinite-depth fixed points $z^* = f_\theta(z^*, x)$ with implicit differentiation. | Monolithic contraction dynamics; no modular specialist competition, no explicit trajectory depth control, and no OOD/conflict signals. |
| **Energy Transformer** (Hoover et al., 2023) | NeurIPS 2023 (`arXiv:2302.07253`) | Attention & Hopfield layers explicitly performing gradient descent on a global Lyapunov energy function. | Single global associative energy landscape rather than $K$ competing specialist sub-manifold reconstruction energies arbitrated by a stateful executive. |
| **Prospective Configuration** (Song et al., 2024) | *Nature Neuroscience* 2024 | Predictive-coding-inspired relaxation of neural activity to an energy minimum *before* updating synaptic weights. | Biologically motivated local inference-before-plasticity; EBN similarly relaxes latent state $z_0 \to z_{T^*}$ over multiple steps before readout, while remaining fully compatible with standard GPU backpropagation and adding explicit specialist competition + Sparsemax gradient isolation. |

### Cluster 4: Dynamic Routing, Autoencoder Gating, Sparsemax & Fast Conditioning
| Work | Venue / ID | Core Mechanism | Overlap & Key Gap vs. EBN |
| :--- | :--- | :--- | :--- |
| **Sparsemax** (Martins & Astudillo, 2016) | ICML 2016 | Euclidean projection onto the probability simplex yielding exact zeros and closed-form subgradients. | Core mathematical primitive of EBN's arbitration layer (`src/ebn/ops.py`), leveraged specifically to prove exact-zero gradient isolation (Proposition 1). |
| **Sparsely-Gated MoE** (Shazeer et al., 2017) & **Switch Transformers** (Fedus et al., 2022) | ICLR 2017; JMLR 2022 | Open-loop linear router selecting Top-$k$ / Top-1 experts with auxiliary load-balancing loss. | Open-loop single-pass routing via discriminative linear gates (vulnerable to representation drift, router forgetting, and overconfident OOD routing). Included as a direct iso-parameter baseline. |
| **How Sparse Probability Maps Shape MoE Routing** (Brogueira, Treviso & Couceiro, 2026) | `arXiv:2610.06677` / `2606.01509` (2026) | Analyzes Sparsemax / $\alpha$-entmax / normmax in MoE LLMs; discovers **score co-adaptation** (learned linear router logits reshape their spread to neutralize or distort map sparsity). | **Critical motivation for EBN:** Because EBN anchors bottom-up logits to stop-gradient manifold reconstruction energy $-E_k(\text{sg}(z_t))/\tau_b$ rather than unconstrained linear weights, specialists cannot trivially inflate arbitrary routing scores to defeat Sparsemax! |
| **Expert Gate** (Aljundi, Chakravarty & Tuytelaars, 2017) | CVPR 2017 | Continual learning with one undercomplete autoencoder trained per task; test sample routed to expert with lowest reconstruction error. | **Closest ancestor for autoencoder routing.** Crucial differences: Expert Gate requires **explicit task boundaries** at training time, grows parameter count linearly with tasks, executes a **static 1-step hard argmin switch** (no multi-specialist composition), and has no stateful executive, FiLM, conflict signal $C_t$, or adaptive halting. |
| **Compression is Routing** (Tang, Dec 2025) | `arXiv:2512.16963` | Uses Transformer autoencoder reconstruction residual as an "Intrinsic Distribution Fingerprint" for domain routing without auxiliary classifiers. | **Close 2025 precursor for reconstruction-error routing.** However, it is a static open-loop domain scheduler (single pass, no iterative latent workspace, no stop-gradient Amortized-EM joint training of $K$ specialists, no Sparsemax arbitration, no executive / FiLM / conflict $C_t$ / halting). |
| **Progressive MoE with Autoencoder Routing** (Ji et al., Jan 2026) | `arXiv:2601.09305` | Modular autoencoder router spawning new CFD turbulence experts when a novel flow regime produces high reconstruction error. | Domain-specific progressive expansion (grows experts per regime); static routing without iterative multi-law composition, stateful executive, epistemic conflict, or adaptive depth. |
| **SETA** (Siddika et al., June 2026) | `arXiv:2606.07500` | Task-agnostic continual learning in LLMs via sparse subspace splitting into shared vs. task-unique experts with elastic anchoring. | Parameter-subspace splitting for LLM fine-tuning; lacks iterative latent reasoning, manifold reconstruction energy, epistemic conflict, and conformal/TTA unification. |
| **FiLM** (Perez et al., 2018), **HyperNetworks** (Ha et al., 2017), **Fast Weight Programmers** (Schlag et al., 2021) | AAAI 2018; ICLR 2017; ICML 2021 | Dynamic affine conditioning / runtime weight modulation by a context network. | EBN adopts lightweight zero-initialized FiLM $(\gamma_k(g_{t-1}), \beta_k(g_{t-1}))$ so the executive smoothly modulates specialist proposals without destabilizing early training or exploding parameter counts. |

### Cluster 5: Low-Compute Paradigm Critiques, Uncertainty, Conformal & Anti-Collapse TTA
| Work | Venue / ID | Core Mechanism | Relevance to EBN Design & Evaluation |
| :--- | :--- | :--- | :--- |
| **KAN** (Liu et al., 2025) | ICLR 2025 (`arXiv:2404.19756`) | Learnable B-spline edge activations; strong low-compute scientific/symbolic demo and 1D continual learning visual. | Motivates our Suite 2A 1D continual regression benchmark and clear visual diagnostics. |
| **KAN or MLP: A Fairer Comparison** (Yu, Yu & Wang, 2024) & **Catastrophic Forgetting in KANs** (Rahman et al., AAAI 2026, `arXiv:2511.12828`; Lee et al., 2024/2025) | `arXiv:2407.16674`; AAAI 2026 (`arXiv:2511.12828`) | Show that iso-parameter comparisons hide massive FLOPs/latency overhead of splines, and KANs still catastrophically forget in higher-dimensional overlapping feature spaces (e.g., class-IL vision). | **Direct guardrail for our paper:** We strictly enforce iso-parameter (±5%), report exact FLOPs/sample AND wall-clock latency (ms), and test continual learning not just on 1D toy curves (Suite 2A) but also on higher-dimensional Split-MNIST and Split-CIFAR-10 (Suite 2B)! |
| **Split Conformal Prediction** (Lei et al., 2018; Angelopoulos & Bates, 2023) | JASA 2018; *Found. Trends ML* 2023 | Distribution-free finite-sample marginal coverage $1-\alpha$ for any exchangeable nonconformity score $S(x, y)$. | Grounding for Proposition 4 and Suite 4B: testing whether EBN's internal score $S(x) = u_{T^*} + \gamma C_{T^*}$ improves OOD AUROC and conformal set efficiency over softmax entropy. |
| **CIFAR-10-C** (Hendrycks & Dietterich, 2019) | ICLR 2019 | Common corruption robustness benchmark (noise, blur, weather, digital shifts). | Used in Suite 4B (via cached frozen backbone features) to evaluate OOD AUROC, conformal shift behavior, and TTA stability. |
| **TENT** (Wang et al., 2021), **EATA** (Niu et al., 2022), **SAR** (Niu et al., 2023) | ICLR 2021; ICML 2022; ICLR 2023 | Entropy-minimization TTA (TENT) and anti-collapse defenses via output-entropy filtering + Fisher regularization (EATA) or sharpness-aware optimization (SAR). | EBN provides an orthogonal, representation-level anti-collapse gate: instead of trusting potentially overconfident softmax output entropy alone, EBN gates TTA updates using $(u_t, C_t)$ — abstaining when a sample lies far off every specialist manifold ($u_t$ high) or triggers high inter-specialist epistemic conflict ($C_t$ high). |

---

## 3. Architectural Positioning Matrix

| Architecture | Closed-Loop Iterative Depth | Adaptive Halting | Modular Specialists | Intrinsic Manifold Competence ($E_k$) | Exact-Zero Gradient Isolation | Top-Down Executive & FiLM | Inter-Expert Conflict ($C_t$) | Native OOD / Conformal / Anti-Collapse TTA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResMLP / Transformer (V0)** | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Top-$k$ / Switch MoE** | ✗ | ✗ | ✓ | ✗ | Top-$k$ mask (router leaks) | ✗ | ✗ | ✗ |
| **Blind Looped / Deep Thinking / HRM / TRM (2025)** | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ (or dual-state) | ✗ | ✗ |
| **PonderNet / MoR / LoopFormer** | ✓ | ✓ (or elastic) | ✗ | ✗ | ✗ | Partial (time/step mod) | ✗ | ✗ |
| **LoopMoE (2026)** | ✓ | ✗ | ✓ | ✗ | Top-$k$ mask | Iter-AdaLN (no exec state) | ✗ | ✗ |
| **RIMs / Shared Global Workspace** | ✓ | ✗ | ✓ | ✗ | ✗ (soft/top-$k$ attn) | Workspace only (no FiLM) | ✗ | ✗ |
| **Expert Gate (2017) / PMoE (2026)** | ✗ | ✗ | ✓ (grows w/ tasks) | ✓ (per-task AE) | Hard task switch | ✗ | ✗ | OOD detection only |
| **Compression is Routing (2025)** | ✗ | ✗ | ✓ | ✓ (compressor) | Hard schedule | ✗ | ✗ | OOD domain routing |
| **EBN (Ours — Full V5)** | **✓** | **✓** | **✓ (fixed pool)** | **✓ (Amortized-EM)** | **✓ (Sparsemax + sg)** | **✓ (GRU + FiLM)** | **✓** | **✓ ($S = u_{T^*} + \gamma C_{T^*}$)** |

---

## 4. Anticipated Reviewer Traps & Pre-Emptive Design Defenses

1. **Trap 1: "Isn't this just Expert Gate (2017) + PonderNet (2021) + FiLM (2018) bolted together?"**
   - *Defense:* Show via the **V0–V5 + no-$C_t$ ablation matrix** that the synergy is non-additive:
     - Expert Gate fails on compositional multi-step/multi-law tasks (Suites 1A, 1B, 3) because single-pass hard switching cannot compose specialists iteratively.
     - V2 (bidding without executive) fails to resolve ambiguity/conflict or halt cleanly on variable depth.
     - V3 (executive without bidding) loses exact-zero manifold isolation, suffering severe forgetting on Suites 2A/2B and poor OOD calibration on Suite 4B.
     - V4 (no FiLM) degrades multi-law / conditional compositional adaptation on Suite 3.
     - Removing $C_t$ degrades halting calibration, OOD/conformal sharpness, and TTA collapse protection on Suite 4B.
2. **Trap 2: "KAN backlash — are you hiding extra FLOPs, parameters, or wall-clock latency inside the $K$ autoencoders and GRU loop?"**
   - *Defense:* Every specialist autoencoder uses a tiny low-rank bottleneck ($r = \max(4, d//8)$ or $d//16$), all models are strictly **iso-parameter within ±5%** (verified automatically by `tests/test_parity.py`), and every main table reports **Params**, **Exact FLOPs/sample**, **Mean Steps $\mathbb{E}[T]$**, AND **Wall-Clock Latency (ms)** alongside Pareto frontier plots (Accuracy/MSE vs. FLOPs).
3. **Trap 3: "Exact-zero gradient isolation only protects specialist $k$ if the shared encoder/head don't drift!"**
   - *Defense:* Be 100% mathematically honest in Proposition 1 (`docs/theory_proofs.md`)! Exact zero-gradient isolation strictly holds for the inactive specialist parameters $(\theta_k^{\text{act}}, \theta_k^{\text{ae}})$ when $w_{t,k} = 0$, and guarantees zero forgetting *given a fixed/frozen or non-drifting encoder and readout head* (which directly holds in our cached-feature Split-CIFAR-10 setting and can be bounded cleanly via Lipschitz perturbation when the encoder is fine-tuned). Never overclaim zero forgetting for shared layers!
4. **Trap 4: "What about Brogueira et al. (2026) showing Sparsemax routers co-adapt logits, or standard MoE collapse?"**
   - *Defense:* Highlight that EBN's bottom-up bid logits $-\text{sg}(E_k(z_t))/\tau_b$ are anchored to an unsupervised reconstruction energy (not an unconstrained linear projection), preventing arbitrary score inflation; furthermore, track `usage_entropy` and specialist NMI explicitly across seeds and ablate temperature/load-balancing annealing honestly.
5. **Trap 5: "In Suite 4B TTA, comparing only against vanilla TENT (2021) is a weak strawman — what about EATA/SAR entropy-threshold filtering?"**
   - *Defense:* In Suite 4B, evaluate EBN's $(u_t, C_t)$-gated TTA against **both** ungated TENT AND an output-entropy-filtered TTA baseline (EATA-style threshold) to isolate the exact value of internal manifold/conflict gating over output-confidence gating!

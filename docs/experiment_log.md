# EBN Research Experiment Log

Every environment audit, sanity run, hyperparameter sweep, failure/collapse, fix, and final multi-seed benchmark run is recorded here transparently. No results are fabricated or cherry-picked.

---

## 2026-12-30 — Phase 0: Hardware & Software Environment Audit

### Hardware Profile
| Resource | Detected Specification | Operational Implications / Guardrails |
| :--- | :--- | :--- |
| **OS** | Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64) | Use `num_workers=0` in PyTorch DataLoaders to avoid Windows spawn/RAM overhead. |
| **CPU** | Intel64 Family 6 Model 186 Stepping 2 (`12` logical cores) | Limit PyTorch CPU threads (`torch.set_num_threads(6)` or `8`) to prevent contention when running on CPU. |
| **System RAM** | `15.71 GiB` total (`2.45 GiB` available at audit time) | Keep dataset tensors compact, cache frozen vision embeddings as `float16`/`float32` tensors on disk, and clear intermediate buffers between suites. |
| **GPU** | **NVIDIA GeForce RTX 2050** (`4096 MiB` / `4.0 GiB` VRAM, WDDM, Driver `621.47`, CUDA UMD `13.5`) | Windows WDDM reserves ~435 MiB idle VRAM; enforce strict **peak VRAM < 2.5 GiB** budget (stricter than the 6 GB protocol ceiling). |
| **Git** | `C:\Program Files\Git\cmd\git.exe` | Clean git version control available. |
| **LaTeX** | `pdflatex`: **NOT FOUND**, `latexmk`: **NOT FOUND** | Will need MiKTeX / TeXLive / `tectonic` installed before Phase 6 PDF compilation. |

### Python & Package Audit (`Python 3.12.6`)
- **Installed:** `torch 2.13.0+cpu`, `numpy 2.5.2`, `scipy 1.18.0`, `scikit-learn 1.9.0`, `matplotlib 3.11.1`, `PyYAML 6.0.3`, `pandas 3.0.6`.
- **CRITICAL ENVIRONMENT FINDING:**
  1. The global Python 3.12 installation currently has **`torch 2.13.0+cpu`** (CPU-only wheel: `torch.cuda.is_available() == False`, `torch.version.cuda == None`), despite the machine having a CUDA-capable **NVIDIA GeForce RTX 2050 (4 GiB)**.
  2. Missing packages needed for upcoming phases: `pytest` (Phase 2 unit tests), `torchvision` (Phase 5 Split-MNIST / Split-CIFAR-10 / CIFAR-10-C), `tqdm` (optional), `seaborn` (optional; `matplotlib` alone suffices for publication-grade PDFs). Note: `thop`/`fvcore` are missing, which is actually preferable — we will implement an **exact analytical FLOPs + parameter counter** in `src/ebn/utils.py` (since `thop`/`fvcore` frequently miscount custom recurrent loops, Sparsemax, and GRU cells).
  3. Recommended action before Phase 2/4: Create a dedicated project virtual environment (`.venv` via `uv` or `python -m venv`) with a **CUDA-enabled PyTorch wheel + `torchvision` + `pytest`** so Gate 1 and Phase 5 run 5–15× faster on the RTX 2050. If the user prefers staying offline/CPU-only, all code auto-detects `cuda`/`mps`/`cpu`, and compact batch sizes will keep Gate 1 and synthetic suites fast even on 12-core CPU (though frozen ResNet-18/ViT-Small feature extraction for CIFAR-10 will require `torchvision` + dataset download).

### Hardware-Tuned Default Execution Settings
- **Device selection:** Auto-detect `cuda` -> `mps` -> `cpu`.
- **DataLoader workers:** `num_workers = 0`, `pin_memory = torch.cuda.is_available()`.
- **Default batch sizes (VRAM-safe for RTX 2050 4 GiB & RAM-safe for 16 GiB host):**
  - Suite 1A (Modular Composition) & Suite 2A (1D Continual): `batch_size = 128`
  - Suite 1B (Prefix Sum): `batch_size = 64`; (2D Maze Conv-EBN): `batch_size = 32`
  - Suite 2B (Split-MNIST / Cached Split-CIFAR-10 features): `batch_size = 128` (feature extraction pass: `batch_size = 64`, `torch.no_grad()`, cached once to `results/cached_features/`)
  - Suite 3 (2D Multi-Law Particle Physics): `batch_size = 64`
  - Suite 4 (Knockout / OOD / Conformal / TTA): `batch_size = 64` (TTA online batch size = `32` and wild micro-batch stress test `batch_size = 4` / `1`)
- **Checkpointing:** Save per-seed checkpoints and raw JSON/CSV metrics after every seed so long runs are cleanly resumable.

### Compute Strategy Update (User Directive — 2026-12-30)
- **Local Machine (CPU-only PyTorch 2.13.0+cpu):** Used for repo development, unit tests (`test_math_and_grads.py`, `test_parity.py`), lightweight prototyping, and result analysis/plotting. No local CUDA PyTorch installation required.
- **Google Colab (GPU / Heavy Runs):** All GPU-intensive or multi-seed benchmark runs (Gate 1 sweeps if heavy, Phase 5 full 5-seed benchmarks, frozen backbone feature extraction for Split-CIFAR-10 / CIFAR-10-C, and 2D Maze Conv-EBN) will be structured to run cleanly on **Google Colab** (with resumable checkpoints saved to Drive/local download and zero hardcoded local Windows paths).

---

---

## 2026-12-30 — Phase 2 & Phase 3: Mathematical Verification, Core Implementation & Iso-Parameter Parity Audit

### 1. Mathematical & Theoretical Verification (Phase 2)
- Formal proofs, exact boundary conditions, and honest assumption audits written in [`docs/theory_proofs.md`](theory_proofs.md) covering:
  - **Proposition 1:** Exact Zero-Gradient Isolation under Sparsemax (`w_{t,k} = 0 => grad == 0.0` for all action & AE parameters of specialist $k$), explicit Sparsemax margin threshold $\frac{\Delta_{\text{cross}} - \epsilon_{\text{in}}}{\tau_b} \ge 1 + 2\alpha M_{\text{arb}}$, and honest Lipschitz forgetting bound under shared-layer drift + AdamW weight-decay/momentum caveat.
  - **Proposition 2:** Zero encoder collapse ($\nabla_{\theta_{\text{enc}}}\mathcal{L}_{\text{energy}} = 0$), zero task-to-AE leakage ($\nabla_{\theta_k^{\text{ae}}}(\mathcal{L}_{\text{task}}+\mathcal{L}_{\text{ponder}}+\mathcal{L}_{\text{balance}}) = 0$), and Eckart–Young–Mirsky weighted PCA subspace optimality of the Amortized-EM M-step (explaining mathematically why strict low-rank $r \ll d$ and early load-balancing warmup are necessary).
  - **Proposition 3:** Constant-parameter depth-independent realization by EBN vs. $\Omega(2^{\Omega(L/D)})$ exponential width lower bound for fixed-depth open-loop networks on iterated compositional maps (via Telgarsky, COLT 2016, `arXiv:1602.04485`).
  - **Proposition 4:** Exact finite-sample Split Conformal coverage $1-\alpha \le \mathbb{P}(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})) \le 1-\alpha+\frac{1}{n+1}$ for metacognitively difficulty-scaled nonconformity scores using $S(x) = u_{T^*}(x) + \gamma C_{T^*}(x)$ (strictly in-distribution; covariate shift caveats explicitly flagged), plus Anti-Collapse TTA gating drift & expected descent bounds for arbitrary mini-batch sizes $|\mathcal{B}_m| \ge 1$.
- **Important Pre-Code Math Catch:** Caught and fixed the sign of metacognitive conformal scaling before coding (difficulty scaling MUST divide the residual/nonconformity score by $\sigma_0 + \kappa S(x)$ so high-$S(x)$ uncertain inputs produce *wider* sets rather than empty sets) and ensured finite-batch TTA descent uses the exact variance bound $\mathbb{E}[\hat{p}_m^2] \le p_{\mathcal{A}}$ valid down to micro-batch size 1.

### 2. Core Implementation & Automated Unit Test Results (Phases 2–3)
Implemented all core EBN modules (`src/ebn/ops.py`, `src/ebn/model.py`, `src/ebn/losses.py`, `src/ebn/baselines.py`, `src/ebn/utils.py`), canonical benchmark configs (`configs/default_suites.yaml`), and unit tests (`tests/test_math_and_grads.py`, `tests/test_parity.py`).

**Test Run Log (Local CPU, `torch 2.13.0+cpu`):**
- `tests/test_math_and_grads.py`: **8/8 PASSED**
  - Exact Sparsemax simplex projection, IEEE-754 exact zeros, shift invariance, knockout masking, and float64 `autograd.gradcheck` (`eps=1e-6, atol=1e-5`).
  - Tail-lumped truncated PonderNet prior & halting distribution ($\sum p_t = 1$, $\text{KL} \ge 0$, exact `0.0` at prior match).
  - Proposition 1 exact `0.0` gradient isolation verified for BOTH natural Sparsemax zeroing AND explicit knockout masks across `ExecutiveBiddingNetwork` and 1D/2D `GridEBN`.
  - Proposition 2 exact `0.0` encoder gradient from $\mathcal{L}_{\text{energy}}$ and exact `0.0` AE gradient from $\mathcal{L}_{\text{task}}+\mathcal{L}_{\text{ponder}}+\mathcal{L}_{\text{balance}}$.
  - Zero-initialized FiLM exact identity at init; all ablations (`V2`, `V3`, `V4`, `V5`, `V5_no_conflict`); early-exit halted prediction & $S(x)$ equivalence.
- `tests/test_parity.py`: **3/3 PASSED**
  - Bug caught & fixed during first parity run: `GroupNorm` channel step size `step=8` in `build_iso_param_grid_suite` was too coarse (`7.96%` and `5.04%` error on Suite 1B 1D/2D grids). Added `_safe_num_groups(channels, max_groups=8)` allowing `step=1`, bringing ALL 7 benchmark suites well inside ±5% parity!
  - Analytical FLOPs counter verified exact against hand-derived formulas for `Linear` and `Conv2d`, monotonic in loop steps $T$, reduced under `early_exit=True`, and explicitly counting custom EBN/RIMs/KAN FLOPs (honoring Yu et al., 2024).
  - Extrapolation forward passes verified cleanly for Suite 1A ($L=3 \to 8$), Suite 1B Prefix Sum ($N=32 \to 64 \to 128$), and Suite 1B 2D Maze ($9\times 9 \to 15\times 15 \to 21\times 21$).

### 3. Measured Iso-Parameter (±5%), Exact FLOPs & CPU Latency Parity Audit
*(Measured on local Intel 12-core CPU, `torch 2.13.0+cpu`, batch size 16 for vector suites and 4 for 2D Maze, full unroll without early exit):*

#### Representative Suite 1A (Modular Composition, $L=3, T=4$, Anchor = `117,480` params)
| Model | Params | $\Delta$ vs. V5 | Exact FLOPs / sample | CPU Latency (ms/sample) |
| :--- | ---: | ---: | ---: | ---: |
| **V5_EBN_Full** | 117,480 | +0.00% | 925,972 | 0.3963 |
| V5_no_conflict | 117,480 | +0.00% | 925,972 | 0.5581 |
| V4_no_film | 117,146 | -0.28% | 921,052 | 0.6605 |
| V3_exec_only | 117,924 | +0.38% | 926,524 | 0.3080 |
| V2_multi_agent | 117,096 | -0.33% | 918,296 | 0.4437 |
| V0_Static_ResMLP | 119,470 | +1.69% | 241,970 | 0.0203 |
| V0_Static_Transformer | 115,132 | -2.00% | 920,192 | 0.0739 |
| MoE_TopK | 116,736 | -0.63% | 234,368 | 0.0735 |
| V1_Blind_Looped | 117,356 | -0.11% | 906,000 | 0.0686 |
| PonderNet | 117,421 | -0.05% | 906,516 | 0.0662 |
| RIMs | 113,116 | -3.71% | 1,539,682 | 0.1760 |

#### Representative Suite 2A (1D Continual Regression, $T=5$, Anchor = `66,165` params)
| Model | Params | $\Delta$ vs. V5 | Exact FLOPs / sample | CPU Latency (ms/sample) |
| :--- | ---: | ---: | ---: | ---: |
| **V5_EBN_Full** | 66,165 | +0.00% | 655,266 | 0.5380 |
| V0_Static_ResMLP | 67,193 | +1.55% | 134,237 | 0.0403 |
| MoE_TopK | 65,713 | -0.68% | 130,513 | 0.0799 |
| V1_Blind_Looped | 66,077 | -0.13% | 636,721 | 0.0506 |
| PonderNet | 66,126 | -0.06% | 637,206 | 0.0652 |
| RIMs | 64,145 | -3.05% | 1,081,039 | 0.2745 |
| KAN_BSpline | 65,847 | -0.48% | 170,943 | 0.0903 |

#### Representative Suite 3 (2D Physics, $T=6$) & Suite 1B (2D Maze $9\times 9, T=12$)
- **Suite 3 (Anchor = `117,800` params):** All 10 models within `[-1.98%, +2.01%]`. Low-rank specialist autoencoders account for only **`6,576 / 117,800` (5.58%)** of total parameters! Full-unroll FLOPs: V5 EBN = `1,381,902` vs. V1 Blind Looped = `1,352,328` (+2.2%) vs. RIMs = `2,265,666` (EBN uses 39% fewer FLOPs than RIMs).
- **Suite 1B 2D Maze (Anchor = `90,792` params):** All 8 grid models within `[-1.29%, +0.29%]`. Full-unroll FLOPs: V5 GridEBN = `150.49M` vs. V1 BlindLooped = `172.09M` vs. PonderNet = `172.09M` (**GridEBN uses 12.5% fewer FLOPs** than iso-param monolithic looped baselines!).

### 4. Transparent Engineering Diagnostic (Wall-Clock Latency Overhead)
- Although EBN matches iterative baselines in **exact FLOPs** (within ~2% on vector suites and -12.5% on 2D Maze), our reference `nn.ModuleList` implementation runs $K$ separate small PyTorch kernels sequentially per step, causing ~5–8× higher CPU kernel-dispatch latency (`0.40 ms` vs. `0.07 ms` for V1 on Suite 1A).
- We log this honestly right away (avoiding the KAN latency blindspot). In Phase 5 latency benchmarks on Google Colab GPU, we will profile both raw reference latency and report early-exit savings transparently — and if kernel-launch overhead becomes a bottleneck on Colab GPU, we can add a mathematically identical batched-`einsum` fast path while keeping exact Proposition 1 isolation.

---

*(Future entries: Phase 4 Gate 1 diagnostics & hyperparameter sweeps, Phase 5 multi-seed benchmark logs.)*

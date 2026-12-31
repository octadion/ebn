# Executive-Bidding Networks (EBN)

Reproducible research repository for **Executive-Bidding Networks (EBN)** — a closed-loop internal-agency neural architecture combining bottom-up competitive manifold specialists (low-rank reconstruction-energy bidding + exact-zero Sparsemax arbitration) with a stateful top-down metacognitive executive (monitoring manifold OOD energy $u_t$ and epistemic conflict $C_t$, with FiLM modulation and PonderNet adaptive halting).

## Project Status

- **Phase 0 (Repo Init & Hardware Audit):** Completed (see [`docs/experiment_log.md`](docs/experiment_log.md)).
- **Phase 1 (Literature Landscape & Novelty Verification):** Completed — **Checkpoint 1** (see [`docs/literature_audit.md`](docs/literature_audit.md)).
- **Phase 2 (Mathematical & Theoretical Verification):** Completed (see [`docs/theory_proofs.md`](docs/theory_proofs.md) and [`tests/test_math_and_grads.py`](tests/test_math_and_grads.py) — 8/8 tests passing).
- **Phase 3 (Implementation, Baselines & Parity Verification):** Completed (see [`src/ebn/`](src/ebn/), [`configs/default_suites.yaml`](configs/default_suites.yaml), and [`tests/test_parity.py`](tests/test_parity.py) — 3/3 suites passing within ±5% iso-parameter parity).
- **Phase 4 (Gate 1 — Fast Falsification & Debugging):** Completed — **Checkpoint 2 PASSED (7/7 criteria)** (see [`docs/experiment_log.md`](docs/experiment_log.md), [`results/gate1/gate1_verdict.json`](results/gate1/gate1_verdict.json)).
- **Phase 5 (Full 5-Seed TMLR Benchmarks & Artifact Generation):** Completed on Google Colab L4 & T4 GPUs (see [`results/phase5/phase5_master_stats.json`](results/phase5/phase5_master_stats.json), [`docs/experiment_log.md`](docs/experiment_log.md), and reproducible runner [`scripts/colab_ebn_runner.ipynb`](scripts/colab_ebn_runner.ipynb)).
  - **Pillar 1:** Suite 1A Modular Operator Composition (5 seeds) + honest Scope-Boundary Analysis on Suite 3 Multi-Law 2D Physics (3 seeds).
  - **Pillar 2:** Replay-Free, Task-Boundary-Free Continual Learning (5 seeds each: Suite 2A 1D vs KAN; Suite 2B Split-MNIST & Split-CIFAR-10 ResNet-18 vs Online EWC, LwF, Top-k MoE, Open-Loop AE-MoE, Looped MoE, TRM Recursive, PonderNet, RIMs).
  - **Pillar 3:** Metacognitive Reliability on Authentic RGB CIFAR-10-C Corruptions (5 seeds: Suite 4A Specialist Knockout, 4B-1 OOD AUROC, 4B-2 Split Conformal + FLOPs/Latency, 4B-3 Wild Anti-Collapse TTA vs TENT & EATA).
- **Phase 6 (Adversarial Reviewer Audit & TMLR LaTeX Manuscript):** Completed — adversarial audit in [`docs/reviewer_attack_report.md`](docs/reviewer_attack_report.md), complete standalone TMLR manuscript in [`paper/main.tex`](paper/main.tex) + 40 verified references in [`paper/references.bib`](paper/references.bib), 4 vector PDF/PNG figures in [`paper/figures/`](paper/figures/), and 5 booktabs LaTeX tables in [`paper/tables/`](paper/tables/).

## Repository Layout

```text
ebn-research/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── default_suites.yaml       # Canonical iso-parameter (±5%) TMLR suite configs
├── docs/
│   ├── literature_audit.md       # Verified related work & novelty audit
│   ├── theory_proofs.md          # Formal proofs of Propositions 1–4 + assumption audits
│   ├── experiment_log.md         # Transparent chronological log (incl. failures & negative results)
│   └── reviewer_attack_report.md # Adversarial TMLR reviewer audit & claim calibration
├── src/ebn/
│   ├── ops.py                    # Differentiable Sparsemax, truncated geometric prior
│   ├── model.py                  # Vectorized BatchedLocalSpecialists, UnifyingExecutive, EBN (V2–V5)
│   ├── baselines.py              # V0 ResMLP/Transformer, Top-k/OpenLoop/Looped MoE, TRM, V1, PonderNet, RIMs, KAN
│   ├── losses.py                 # Expected task loss, PonderNet KL, Amortized-EM energy, load balancing
│   └── utils.py                  # Deterministic seeding, exact FLOPs/param counter, latency profiler
├── src/tasks/
│   ├── modular_comp.py           # Suite 1A: Length-agnostic modular operator composition
│   ├── continual_1d.py           # Suite 2A: 1D sequential multi-peak continual regression
│   ├── continual_cls.py          # Suite 2B: Digits, Split-MNIST, Split-CIFAR-10 + CIFAR-10-C + EWC/LwF
│   ├── physics_2d.py             # Suite 3: Multi-law 2D particle physics (scope-boundary analysis)
│   └── robustness_tta.py         # Suite 4: Knockout, OOD AUROC, Split Conformal, Wild Anti-Collapse TTA
├── tests/
│   ├── test_math_and_grads.py    # 8/8 exact gradient barrier & mathematical invariant tests
│   └── test_parity.py            # 3/3 ±5% iso-parameter, analytical FLOPs & extrapolation tests
├── scripts/
│   ├── run_gate1_sanity.py       # Suites 1A & 2A runner
│   ├── run_phase5_vision.py      # Suites 2B & 4 runner (digits / split_mnist / split_cifar10)
│   ├── run_suite3_physics.py     # Suite 3 physics runner
│   ├── run_full_benchmarks.py    # Master 5-seed orchestrator + paired statistical test engine
│   ├── generate_plots_and_tables.py # Publication-quality vector PDFs & LaTeX booktabs tables
│   └── colab_ebn_runner.ipynb    # Turnkey 1-click Google Colab GPU notebook
├── results/                      # Compact JSON metrics (~8.2 MB total; raw caches pruned)
└── paper/                        # Complete TMLR LaTeX manuscript, 40 verified BibTeX refs, figures & tables
```

## Scientific Integrity Standards

1. Every experiment (including failed runs, collapses, and fixes) is logged transparently in `docs/experiment_log.md`.
2. Every citation is verified via web/arXiv search (zero hallucinated references).
3. All baselines enforce iso-parameter (±5%) parity and report exact FLOPs/sample, mean thinking steps, and wall-clock latency (ms).
4. Hardware guardrails keep peak VRAM well below the local 4.0 GiB RTX 2050 ceiling (target < 2.5 GiB).

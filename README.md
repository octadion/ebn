# Executive-Bidding Networks (EBN)

Reproducible research repository for **Executive-Bidding Networks (EBN)** — a closed-loop internal-agency neural architecture combining bottom-up competitive manifold specialists (low-rank reconstruction-energy bidding + exact-zero Sparsemax arbitration) with a stateful top-down metacognitive executive (monitoring manifold OOD energy $u_t$ and epistemic conflict $C_t$, with FiLM modulation and PonderNet adaptive halting).

## Project Status

- **Phase 0 (Repo Init & Hardware Audit):** Completed (see [`docs/experiment_log.md`](docs/experiment_log.md)).
- **Phase 1 (Literature Landscape & Novelty Verification):** Completed — **Checkpoint 1** (see [`docs/literature_audit.md`](docs/literature_audit.md)).
- **Phase 2 (Mathematical & Theoretical Verification):** Completed (see [`docs/theory_proofs.md`](docs/theory_proofs.md) and [`tests/test_math_and_grads.py`](tests/test_math_and_grads.py) — 8/8 tests passing).
- **Phase 3 (Implementation, Baselines & Parity Verification):** Completed (see [`src/ebn/`](src/ebn/), [`configs/default_suites.yaml`](configs/default_suites.yaml), and [`tests/test_parity.py`](tests/test_parity.py) — 3/3 suites passing within ±5% iso-parameter parity).
- **Phase 4 (Gate 1 — Fast Falsification & Debugging):** Completed — **Checkpoint 2 PASSED (7/7 criteria)** (see [`docs/experiment_log.md`](docs/experiment_log.md), [`results/gate1/gate1_verdict.json`](results/gate1/gate1_verdict.json), and Colab GPU runner [`scripts/colab_ebn_runner.ipynb`](scripts/colab_ebn_runner.ipynb)).
- **Phase 5 (Full 5-Seed ICLR-Grade Benchmarks & Artifact Generation):** Ready after Checkpoint 2 sign-off (Suites 1B, 2B, 3, 4A/4B + Colab GPU execution).
- **Phase 6 (Adversarial Reviewer Audit & LaTeX Paper Drafting):** Pending (strictly gated on Phases 0–5).

## Repository Layout

```text
ebn-research/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/               # YAML configs for suites, baselines, and ablations
├── docs/
│   ├── literature_audit.md
│   ├── theory_proofs.md          # Populated in Phase 2
│   ├── experiment_log.md
│   └── reviewer_attack_report.md # Populated in Phase 6
├── src/ebn/
│   ├── ops.py             # Differentiable sparsemax, truncated geometric prior
│   ├── model.py           # LocalSpecialist, UnifyingExecutive, EBN (V2–V5)
│   ├── baselines.py       # V0 ResMLP/Transformer, Top-k MoE, V1 Blind Looped, PonderNet, RIMs
│   ├── losses.py          # Expected task loss, PonderNet KL, Amortized-EM energy, load balancing
│   └── utils.py           # Deterministic seeding, exact FLOPs/param counter, latency profiler
├── src/tasks/
│   ├── modular_comp.py    # Suite 1A: Length-agnostic modular operator composition
│   ├── algorithmic.py     # Suite 1B: Prefix Sum & 2D Maze easy-to-hard extrapolation
│   ├── continual_1d.py    # Suite 2A: 1D sequential multi-peak continual regression
│   ├── continual_cls.py   # Suite 2B: Split-MNIST & cached-feature Split-CIFAR-10
│   ├── physics_2d.py      # Suite 3: Multi-law 2D particle physics world model
│   └── robustness_tta.py  # Suite 4: Knockout, OOD AUROC, Split Conformal, Anti-Collapse TTA
├── tests/
│   ├── test_math_and_grads.py
│   └── test_parity.py
├── scripts/
│   ├── run_gate1_sanity.py
│   ├── run_full_benchmarks.py
│   └── generate_plots_and_tables.py
├── results/               # Raw JSON/CSV metrics, checkpoints, cached features
└── paper/                 # LaTeX manuscript (ONLY populated in Phase 6)
    ├── figures/
    └── tables/
```

## Scientific Integrity Standards

1. Every experiment (including failed runs, collapses, and fixes) is logged transparently in `docs/experiment_log.md`.
2. Every citation is verified via web/arXiv search (zero hallucinated references).
3. All baselines enforce iso-parameter (±5%) parity and report exact FLOPs/sample, mean thinking steps, and wall-clock latency (ms).
4. Hardware guardrails keep peak VRAM well below the local 4.0 GiB RTX 2050 ceiling (target < 2.5 GiB).

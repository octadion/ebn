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

*(Future entries: Phase 2 mathematical audit results, Phase 4 Gate 1 diagnostics & hyperparameter sweeps, Phase 5 multi-seed benchmark logs.)*

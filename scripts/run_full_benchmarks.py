"""Phase 5 Full 5-Seed Benchmark Orchestrator & Paired Statistical Significance Engine.

Executes the complete TMLR 3-Pillar + Scope-Boundary experimental suite across 5 seeds
with resumable per-seed JSON saving, storage hygiene, and paired statistical testing
(paired two-sided t-test + exact paired Wilcoxon / sign-flip permutation test).

Suites managed:
  - `1a`         : Suite 1A — Compositional Modularity & Length Extrapolation (L: 1..3 -> 4..8)
  - `2a`         : Suite 2A — 1D Sequential Multi-Peak Continual Learning (Zero Replay)
  - `2b_mnist`   : Suite 2B — Split-MNIST (784D) Replay-Free Continual Classification
  - `2b_cifar10` : Suite 2B — Split-CIFAR-10 (Cached Frozen ResNet-18 512D) Replay-Free CL
  - `4_cifar10`  : Suite 4A/4B — Knockout, Authentic CIFAR-10-C OOD, Split Conformal & Wild TTA
  - `3_physics`  : Suite 3 — Honest Scope-Boundary Analysis (Multi-Law 2D Particle Physics)
  - `stats`      : Aggregate all available results into `phase5_master_stats.json` with p-values

Examples:
  # On Google Colab GPU (full 5-seed run, resumable across disconnects):
  python -u scripts/run_full_benchmarks.py --suites all --seeds 0 1 2 3 4 --device cuda --resume

  # Recompute master statistics table only (CPU, instant):
  python -u scripts/run_full_benchmarks.py --only-stats --output-dir results/phase5
"""

from __future__ import annotations

import argparse
import itertools
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ebn import load_json, save_json  # noqa: E402


# ============================================================================
# Statistical Utilities (Mean/Std/95% CI + Paired t-test & Exact Sign-Flip)
# ============================================================================


def summarize_array(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(float(v))], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "ci95": float("nan")}
    mean = float(arr.mean())
    std_pop = float(arr.std(ddof=0))
    std_sample = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
        ci95 = t_crit * std_sample / math.sqrt(n)
    else:
        ci95 = 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std_pop,
        "std_sample": std_sample,
        "median": float(np.median(arr)),
        "ci95": float(ci95),
    }


def paired_significance(
    ebn_vals: Sequence[float],
    base_vals: Sequence[float],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Compute paired two-sided t-test, Wilcoxon, and exact sign-flip permutation p-value.

    Works rigorously even at N=5 seeds (where asymptotic Wilcoxon has minimum p=0.0625,
    so exact paired permutation over all 2^N sign flips gives exact finite-sample p-values).
    """
    a = np.asarray(ebn_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return {"n": n, "diff_mean": float("nan"), "p_ttest": float("nan"), "p_wilcoxon": float("nan"), "p_perm": float("nan"), "ebn_better": None}

    diff = (a - b) if higher_is_better else (b - a)  # Positive => EBN improves over baseline
    diff_mean = float(diff.mean())
    diff_std = float(diff.std(ddof=1))

    if np.allclose(diff, 0.0):
        return {
            "n": n,
            "diff_mean": 0.0,
            "diff_std": 0.0,
            "cohen_d": 0.0,
            "p_ttest": 1.0,
            "p_wilcoxon": 1.0,
            "p_perm": 1.0,
            "ebn_better": False,
        }

    t_stat, p_ttest = sp_stats.ttest_rel(a, b)
    try:
        _, p_wilcoxon = sp_stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        p_wilcoxon = float(p_wilcoxon)
    except ValueError:
        p_wilcoxon = float("nan")

    # Exact two-sided paired sign-flip permutation test (for N <= 12)
    if n <= 12:
        obs = abs(diff_mean)
        ge_count = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(float(np.dot(diff, signs)) / n)
            if val >= obs - 1e-12:
                ge_count += 1
        p_perm = float(ge_count / total)
    else:
        p_perm = float(p_ttest)

    cohen_d = float(diff_mean / max(diff_std, 1e-12))
    return {
        "n": n,
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "cohen_d": round(cohen_d, 4),
        "t_stat": float(t_stat) if not math.isnan(float(t_stat)) else float("nan"),
        "p_ttest": float(p_ttest) if not math.isnan(float(p_ttest)) else float("nan"),
        "p_wilcoxon": p_wilcoxon,
        "p_perm": p_perm,
        "ebn_better": bool(diff_mean > 0.0),
    }


def _load_seed_runs(folder: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Load `{model_name: {seed: json_dict}}` from `<folder>/*_seed*.json`."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if not folder.exists():
        return grouped
    for fp in sorted(folder.glob("*_seed*.json")):
        data = load_json(fp)
        m = str(data.get("model", fp.stem.rsplit("_seed", 1)[0]))
        s = int(data.get("seed", int(fp.stem.rsplit("_seed", 1)[1])))
        grouped.setdefault(m, {})[s] = data
    return grouped


def _paired_extract(
    grouped: Dict[str, Dict[int, Dict[str, Any]]],
    ref_model: str,
    other_model: str,
    extractor,
) -> Tuple[List[float], List[float]]:
    ref_seeds = grouped.get(ref_model, {})
    oth_seeds = grouped.get(other_model, {})
    common = sorted(set(ref_seeds.keys()) & set(oth_seeds.keys()))
    return [extractor(ref_seeds[s]) for s in common], [extractor(oth_seeds[s]) for s in common]


# ============================================================================
# Suite Aggregators (Uniform Schema for LaTeX Tables & Figures)
# ============================================================================


def aggregate_suite_1a(folder: Path) -> Optional[Dict[str, Any]]:
    grouped = _load_seed_runs(folder)
    if not grouped:
        return None
    models_out: Dict[str, Any] = {}
    for m, sdict in grouped.items():
        runs = [sdict[s] for s in sorted(sdict)]
        e0 = runs[0]["eval"]
        lens = sorted(e0["mse_by_len"].keys(), key=int)
        entry: Dict[str, Any] = {
            "seeds": sorted(sdict.keys()),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "id_mse": summarize_array([r["eval"]["id_mse"] for r in runs]),
            "ood_mse": summarize_array([r["eval"]["ood_mse"] for r in runs]),
            "l8_mse": summarize_array([r["eval"]["mse_by_len"]["8"] for r in runs]),
            "mean_flops_ood": summarize_array([r["eval"]["mean_flops_ood"] for r in runs]),
            "latency_ms_L3": summarize_array([r["latency_ms_per_sample_L3"] for r in runs]),
            "monotonic_rate": float(np.mean([1.0 if r["eval"]["steps_strictly_monotonic"] else 0.0 for r in runs])),
            "mse_by_len": {L: summarize_array([r["eval"]["mse_by_len"][L] for r in runs]) for L in lens},
            "expected_steps_by_len": {
                L: summarize_array([r["eval"]["expected_steps_by_len"][L] for r in runs]) for L in lens
            },
        }
        if "ood_mse_halted" in e0:
            entry["ood_mse_halted"] = summarize_array([r["eval"]["ood_mse_halted"] for r in runs])
        if "ood_mse_oracle_depth" in e0:
            entry["ood_mse_oracle_depth"] = summarize_array([r["eval"]["ood_mse_oracle_depth"] for r in runs])
        specs = [r["eval"]["specialization"] for r in runs if r["eval"].get("specialization")]
        if specs:
            entry["usage_entropy"] = summarize_array([s["usage_entropy"] for s in specs])
            entry["nmi_hard"] = summarize_array([s["nmi_hard"] for s in specs])
            entry["purity_hard"] = summarize_array([s["purity_hard"] for s in specs])
            # Store seed-0 routing matrix compactly for Figure 1c heatmap
            entry["routing_matrix_seed0"] = specs[0]["routing_matrix"]
        metas = [r["eval"]["metacognitive"] for r in runs if r["eval"].get("metacognitive")]
        if metas:
            entry["eta_active"] = summarize_array([mt["eta_active_mean"] for mt in metas])
            entry["eta_eos"] = summarize_array([mt["eta_eos_mean"] for mt in metas])
        models_out[m] = entry

    tests_vs_v5: Dict[str, Any] = {}
    if "V5_EBN_Full" in grouped:
        for m in grouped:
            if m == "V5_EBN_Full":
                continue
            a_ood, b_ood = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["eval"]["ood_mse"])
            a_id, b_id = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["eval"]["id_mse"])
            tests_vs_v5[m] = {
                "ood_mse": paired_significance(a_ood, b_ood, higher_is_better=False),
                "id_mse": paired_significance(a_id, b_id, higher_is_better=False),
            }
    return {"models": models_out, "paired_tests_vs_V5": tests_vs_v5}


def aggregate_suite_2a(folder: Path) -> Optional[Dict[str, Any]]:
    grouped = _load_seed_runs(folder)
    if not grouped:
        return None
    models_out: Dict[str, Any] = {}
    for m, sdict in grouped.items():
        runs = [sdict[s] for s in sorted(sdict)]
        entry: Dict[str, Any] = {
            "seeds": sorted(sdict.keys()),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "final_avg_mse": summarize_array([r["metrics"]["final_avg_mse"] for r in runs]),
            "diag_avg_mse": summarize_array([r["metrics"]["diag_avg_mse"] for r in runs]),
            "forgetting_mse": summarize_array([r["metrics"]["forgetting_mse"] for r in runs]),
            "bwt_r2": summarize_array([r["metrics"]["bwt_r2"] for r in runs]),
            "flops_per_sample": summarize_array([r["flops_per_sample"] for r in runs]),
            "latency_ms": summarize_array([r["latency_ms_per_sample"] for r in runs]),
        }
        specs = [r["specialization"] for r in runs if r.get("specialization")]
        if specs:
            entry["usage_entropy"] = summarize_array([s["usage_entropy"] for s in specs])
            entry["nmi_hard"] = summarize_array([s["nmi_hard"] for s in specs])
            entry["purity_hard"] = summarize_array([s["purity_hard"] for s in specs])
        models_out[m] = entry

    tests_vs_v5: Dict[str, Any] = {}
    if "V5_EBN_Full" in grouped:
        for m in grouped:
            if m == "V5_EBN_Full":
                continue
            a_mse, b_mse = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["metrics"]["final_avg_mse"])
            a_bwt, b_bwt = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["metrics"]["bwt_r2"])
            tests_vs_v5[m] = {
                "final_avg_mse": paired_significance(a_mse, b_mse, higher_is_better=False),
                "bwt_r2": paired_significance(a_bwt, b_bwt, higher_is_better=True),
            }
    return {"models": models_out, "paired_tests_vs_V5": tests_vs_v5}


def aggregate_suite_2b(folder: Path) -> Optional[Dict[str, Any]]:
    grouped = _load_seed_runs(folder)
    if not grouped:
        return None
    models_out: Dict[str, Any] = {}
    for m, sdict in grouped.items():
        runs = [sdict[s] for s in sorted(sdict)]
        entry: Dict[str, Any] = {
            "seeds": sorted(sdict.keys()),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "flops_per_sample": summarize_array([r["flops_per_sample"] for r in runs]),
            "latency_ms": summarize_array([r["latency_ms_per_sample"] for r in runs]),
            "til_acc": summarize_array([r["til"]["final_avg_acc"] for r in runs]),
            "til_bwt": summarize_array([r["til"]["bwt_acc"] for r in runs]),
            "cil_acc": summarize_array([r["cil"]["final_avg_acc"] for r in runs]),
            "cil_bwt": summarize_array([r["cil"]["bwt_acc"] for r in runs]),
            "til_matrix_mean": np.mean([np.asarray(r["til_matrix"]) for r in runs], axis=0).round(4).tolist(),
        }
        specs = [r["specialization"] for r in runs if r.get("specialization")]
        if specs:
            entry["usage_entropy"] = summarize_array([s["usage_entropy"] for s in specs])
            entry["nmi_hard"] = summarize_array([s["nmi_hard"] for s in specs])
            entry["purity_hard"] = summarize_array([s["purity_hard"] for s in specs])
        models_out[m] = entry

    tests_vs_v5: Dict[str, Any] = {}
    if "V5_EBN_Full" in grouped:
        for m in grouped:
            if m == "V5_EBN_Full":
                continue
            a_til, b_til = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["til"]["final_avg_acc"])
            a_cil, b_cil = _paired_extract(grouped, "V5_EBN_Full", m, lambda r: r["cil"]["final_avg_acc"])
            tests_vs_v5[m] = {
                "til_acc": paired_significance(a_til, b_til, higher_is_better=True),
                "cil_acc": paired_significance(a_cil, b_cil, higher_is_better=True),
            }
    return {"models": models_out, "paired_tests_vs_V5": tests_vs_v5}


def aggregate_suite_3(folder: Path) -> Optional[Dict[str, Any]]:
    grouped = _load_seed_runs(folder)
    if not grouped:
        return None
    models_out: Dict[str, Any] = {}
    for m, sdict in grouped.items():
        runs = [sdict[s] for s in sorted(sdict)]
        r0 = runs[0]
        entry: Dict[str, Any] = {
            "seeds": sorted(sdict.keys()),
            "params": r0["params"],
            "param_diff_pct": r0["param_diff_pct"],
            "flops_per_sample": summarize_array([r["flops_per_sample"] for r in runs]),
            "latency_ms": summarize_array([r["latency_ms_per_sample"] for r in runs]),
            "id_1law_mse": summarize_array([r["eval_single"]["mse"] for r in runs]),
            "ood_2law_mse": summarize_array([r["eval_2law"]["mse"] for r in runs]),
            "ood_3law_mse": summarize_array([r["eval_3law"]["mse"] for r in runs]),
            "rollout_10": summarize_array([r["rollouts"]["rollout_mse_10"] for r in runs]),
            "rollout_30": summarize_array([r["rollouts"]["rollout_mse_30"] for r in runs]),
            "steps_1law": summarize_array([r["eval_single"]["expected_steps"] for r in runs]),
            "steps_3law": summarize_array([r["eval_3law"]["expected_steps"] for r in runs]),
        }
        if "u_final_mean" in r0["eval_single"]:
            entry["u_1law"] = summarize_array([r["eval_single"]["u_final_mean"] for r in runs])
            entry["u_3law"] = summarize_array([r["eval_3law"]["u_final_mean"] for r in runs])
            entry["c_1law"] = summarize_array([r["eval_single"]["c_final_mean"] for r in runs])
            entry["c_3law"] = summarize_array([r["eval_3law"]["c_final_mean"] for r in runs])
        specs = [r["specialization"] for r in runs if r.get("specialization")]
        if specs:
            entry["usage_entropy"] = summarize_array([s["usage_entropy"] for s in specs])
            entry["nmi_hard"] = summarize_array([s["nmi_hard"] for s in specs])
        models_out[m] = entry
    return {"models": models_out}


def aggregate_suite_4(folder: Path) -> Optional[Dict[str, Any]]:
    grouped = _load_seed_runs(folder)
    if not grouped:
        return None
    models_out: Dict[str, Any] = {}
    for m, sdict in grouped.items():
        runs = [sdict[s] for s in sorted(sdict)]
        r0 = runs[0]
        ko_keys = [k for k in r0["knockout"].keys() if isinstance(r0["knockout"][k], (int, float))]
        ood_keys = list(r0["ood"]["avg_auroc"].keys())
        shift_names = list(r0["ood"]["per_shift_auroc"].keys())
        cf_methods = list(r0["conformal"]["methods"].keys())
        bs_keys = list(r0["tta"]["by_batch_size"].keys())

        entry: Dict[str, Any] = {
            "seeds": sorted(sdict.keys()),
            "params": r0["params"],
            "param_diff_pct": r0["param_diff_pct"],
            "flops_per_sample": summarize_array([r["flops_per_sample"] for r in runs]),
            "latency_ms": summarize_array([r["latency_ms_per_sample"] for r in runs]),
            "knockout": {k: summarize_array([r["knockout"].get(k, float("nan")) for r in runs]) for k in ko_keys},
            "ood_avg_auroc": {k: summarize_array([r["ood"]["avg_auroc"][k] for r in runs]) for k in ood_keys},
            "ood_per_shift": {
                sh: {k: summarize_array([r["ood"]["per_shift_auroc"][sh][k] for r in runs]) for k in ood_keys}
                for sh in shift_names
            },
            "conformal": {
                cm: {
                    mk: summarize_array([r["conformal"]["methods"][cm].get(mk, float("nan")) for r in runs])
                    for mk in ("coverage", "avg_set_size", "hard_slice_coverage", "shift_coverage", "shift_avg_set_size")
                }
                for cm in cf_methods
            },
            "tta": {
                bs: {
                    tm: {
                        tk: summarize_array([r["tta"]["by_batch_size"][bs][tm][tk] for r in runs])
                        for tk in ("online_acc", "pred_class_entropy", "max_class_frac", "adapt_frac")
                    }
                    for tm in r0["tta"]["by_batch_size"][bs]
                }
                for bs in bs_keys
            },
        }
        models_out[m] = entry

    paired_tests: Dict[str, Any] = {}
    if "V5_EBN_Full" in grouped:
        v5_runs = [grouped["V5_EBN_Full"][s] for s in sorted(grouped["V5_EBN_Full"])]
        # Internal Suite 4B paired comparisons on the SAME V5_EBN_Full models
        paired_tests["V5_tta_bs1_u_vs_tent"] = paired_significance(
            [r["tta"]["by_batch_size"]["1"]["ebn_u_gate"]["online_acc"] for r in v5_runs],
            [r["tta"]["by_batch_size"]["1"]["tent_ungated"]["online_acc"] for r in v5_runs],
            higher_is_better=True,
        )
        paired_tests["V5_tta_bs1_u_vs_eata"] = paired_significance(
            [r["tta"]["by_batch_size"]["1"]["ebn_u_gate"]["online_acc"] for r in v5_runs],
            [r["tta"]["by_batch_size"]["1"]["eata_entropy_gate"]["online_acc"] for r in v5_runs],
            higher_is_better=True,
        )
        paired_tests["V5_tta_bs1_uc_vs_eata"] = paired_significance(
            [r["tta"]["by_batch_size"]["1"]["ebn_uc_gate"]["online_acc"] for r in v5_runs],
            [r["tta"]["by_batch_size"]["1"]["eata_entropy_gate"]["online_acc"] for r in v5_runs],
            higher_is_better=True,
        )
        paired_tests["V5_ood_u_vs_softmax_ent"] = paired_significance(
            [r["ood"]["avg_auroc"]["ebn_u"] for r in v5_runs],
            [r["ood"]["avg_auroc"]["softmax_entropy"] for r in v5_runs],
            higher_is_better=True,
        )
        # Cross-model knockout & wild TTA paired tests (V5 vs all key competitors & ablations)
        for comp in ("MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE", "TRM_Recursive", "V4_no_film", "V5_no_conflict"):
            if comp in grouped:
                if comp != "TRM_Recursive":
                    a_ko2, b_ko2 = _paired_extract(
                        grouped, "V5_EBN_Full", comp, lambda r: r["knockout"].get("ko2_worst_drop", float("nan"))
                    )
                    paired_tests[f"ko2_drop_V5_vs_{comp}"] = paired_significance(a_ko2, b_ko2, higher_is_better=False)
                a_tta, b_tta = _paired_extract(
                    grouped,
                    "V5_EBN_Full",
                    comp,
                    lambda r: r["tta"]["by_batch_size"]["1"].get(
                        "ebn_u_gate", r["tta"]["by_batch_size"]["1"]["eata_entropy_gate"]
                    )["online_acc"],
                )
                paired_tests[f"tta_bs1_V5u_vs_{comp}_best"] = paired_significance(a_tta, b_tta, higher_is_better=True)
                a_eata, b_eata = _paired_extract(
                    grouped,
                    "V5_EBN_Full",
                    comp,
                    lambda r: r["tta"]["by_batch_size"]["1"]["eata_entropy_gate"]["online_acc"],
                )
                paired_tests[f"tta_bs1_V5u_vs_{comp}_eata"] = paired_significance(a_tta, b_eata, higher_is_better=True)

    return {"models": models_out, "paired_tests": paired_tests}


def build_master_stats(output_dir: Path) -> Dict[str, Any]:
    """Scan output_dir (with Gate 1 fallback) and save `phase5_master_stats.json`."""
    master: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_dir": str(output_dir),
        "suites": {},
    }

    candidates = [
        ("suite_1a", output_dir / "suite_1a", aggregate_suite_1a),
        ("suite_2a", output_dir / "suite_2a", aggregate_suite_2a),
        ("suite_2b_digits", output_dir / "digits" / "suite_2b", aggregate_suite_2b),
        ("suite_2b_split_mnist", output_dir / "split_mnist" / "suite_2b", aggregate_suite_2b),
        ("suite_2b_split_cifar10", output_dir / "split_cifar10" / "suite_2b", aggregate_suite_2b),
        ("suite_3_physics", output_dir / "suite_3", aggregate_suite_3),
        ("suite_4_digits", output_dir / "digits" / "suite_4", aggregate_suite_4),
        ("suite_4_split_mnist", output_dir / "split_mnist" / "suite_4", aggregate_suite_4),
        ("suite_4_split_cifar10", output_dir / "split_cifar10" / "suite_4", aggregate_suite_4),
    ]
    for name, folder, fn in candidates:
        agg = fn(folder)
        if agg is not None:
            master["suites"][name] = agg

    # Compute storage audit (MB)
    total_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file()) if output_dir.exists() else 0
    master["storage_mb"] = round(total_bytes / (1024 * 1024), 3)

    save_json(master, output_dir / "phase5_master_stats.json")
    return master


# ============================================================================
# Subprocess Execution Helper & CLI
# ============================================================================


def _run_cmd(cmd: List[str], label: str) -> None:
    print(f"\n==================== [{label}] ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"DONE [{label}] in {elapsed / 60.0:.2f} min.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 5 Full 5-Seed TMLR Benchmark Orchestrator")
    p.add_argument(
        "--suites",
        nargs="+",
        default=["all"],
        choices=["all", "1a", "2a", "2b_mnist", "2b_cifar10", "4_cifar10", "3_physics", "stats"],
    )
    p.add_argument("--only-stats", action="store_true", help="Skip training and only compute master stats & p-values.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--physics-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "phase5"))
    p.add_argument("--cache-dir", type=str, default=str(REPO_ROOT / "results" / "cached_features"))
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument(
        "--prune-gate1",
        action="store_true",
        help="Delete superseded results/gate1 per-seed JSONs once 5-seed 1a & 2a finish (storage hygiene).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    seed_strs = [str(s) for s in args.seeds]
    phys_seed_strs = [str(s) for s in args.physics_seeds]
    resume_flag = ["--resume"] if args.resume else []

    selected = set(args.suites)
    run_all = "all" in selected

    if not args.only_stats:
        # 1. Suite 1A: Modular Operator Composition (5 seeds, ALL 12 iso-parameter models)
        if run_all or "1a" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_gate1_sanity.py",
                    "--suite", "1a",
                    "--seeds", *seed_strs,
                    "--device", args.device,
                    "--output-dir", str(out_dir),
                    *resume_flag,
                ],
                label="Pillar 1 — Suite 1A (Modular Composition, 5 seeds)",
            )

        # 2. Suite 2A: 1D Continual Learning vs KAN (5 seeds, ALL 12 iso-parameter models)
        if run_all or "2a" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_gate1_sanity.py",
                    "--suite", "2a",
                    "--seeds", *seed_strs,
                    "--device", args.device,
                    "--output-dir", str(out_dir),
                    *resume_flag,
                ],
                label="Pillar 2A — Suite 2A (1D Continual vs KAN, 5 seeds)",
            )

        # 3. Suite 2B: Split-MNIST Replay-Free Continual Vision (5 seeds, ALL 13 models incl. EWC & LwF)
        if run_all or "2b_mnist" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_phase5_vision.py",
                    "--suite", "2b",
                    "--dataset", "split_mnist",
                    "--seeds", *seed_strs,
                    "--device", args.device,
                    "--cache-dir", str(cache_dir),
                    "--output-dir", str(out_dir),
                    "--batch-size-2b", "128",
                    "--epochs-2b", "10",
                    "--maturity-scale-2b", "50.0",
                    "--ewc-lambda", "500.0",
                    *resume_flag,
                ],
                label="Pillar 2B-1 — Split-MNIST Replay-Free CL (5 seeds)",
            )

        # 4. Suite 2B: Split-CIFAR-10 Cached Frozen ResNet-18 Replay-Free CL (5 seeds, ALL 13 models)
        if run_all or "2b_cifar10" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_phase5_vision.py",
                    "--suite", "2b",
                    "--dataset", "split_cifar10",
                    "--seeds", *seed_strs,
                    "--device", args.device,
                    "--cache-dir", str(cache_dir),
                    "--output-dir", str(out_dir),
                    "--batch-size-2b", "128",
                    "--epochs-2b", "15",
                    "--maturity-scale-2b", "50.0",
                    "--ewc-lambda", "500.0",
                    *resume_flag,
                ],
                label="Pillar 2B-2 — Split-CIFAR-10 ResNet-18 Replay-Free CL (5 seeds)",
            )

        # 5. Suite 4A/4B: Knockout, Authentic CIFAR-10-C OOD, Split Conformal & Wild Anti-Collapse TTA
        if run_all or "4_cifar10" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_phase5_vision.py",
                    "--suite", "4",
                    "--dataset", "split_cifar10",
                    "--seeds", *seed_strs,
                    "--device", args.device,
                    "--cache-dir", str(cache_dir),
                    "--output-dir", str(out_dir),
                    "--batch-size-4", "128",
                    "--epochs-4", "30",
                    "--tta-lr", "0.01",
                    *resume_flag,
                ],
                label="Pillar 3 — Suite 4A/4B CIFAR-10-C Reliability & Anti-Collapse TTA (5 seeds)",
            )

        # 6. Suite 3: Scope-Boundary Negative Result & Metacognitive Shift Verification (3+ seeds)
        if run_all or "3_physics" in selected:
            _run_cmd(
                [
                    py, "-u", "scripts/run_suite3_physics.py",
                    "--seeds", *phys_seed_strs,
                    "--device", args.device,
                    "--output-dir", str(out_dir / "suite_3"),
                    *resume_flag,
                ],
                label="Scope-Boundary — Suite 3 Multi-Law 2D Physics",
            )

        # Storage hygiene: clean any leftover raw download dirs
        for raw_name in ("_raw_mnist", "_raw_cifar10"):
            raw_p = cache_dir / raw_name
            if raw_p.exists():
                shutil.rmtree(raw_p, ignore_errors=True)
                print(f"[Storage Hygiene] Removed raw dataset directory: {raw_p}")

        if args.prune_gate1:
            g1_1a = REPO_ROOT / "results" / "gate1" / "suite_1a"
            g1_2a = REPO_ROOT / "results" / "gate1" / "suite_2a"
            if (out_dir / "suite_1a").exists() and g1_1a.exists():
                shutil.rmtree(g1_1a, ignore_errors=True)
                print(f"[Storage Hygiene] Pruned superseded Gate 1 per-seed dir: {g1_1a}")
            if (out_dir / "suite_2a").exists() and g1_2a.exists():
                shutil.rmtree(g1_2a, ignore_errors=True)
                print(f"[Storage Hygiene] Pruned superseded Gate 1 per-seed dir: {g1_2a}")

    # Always aggregate master statistics & paired p-values
    master = build_master_stats(out_dir)
    print(f"\n[Master Stats] Saved {out_dir / 'phase5_master_stats.json'}")
    print(f"[Master Stats] Suites aggregated: {list(master['suites'].keys())}")
    print(f"[Storage Hygiene] Total disk usage in {out_dir}: {master['storage_mb']:.2f} MB")


if __name__ == "__main__":
    main()

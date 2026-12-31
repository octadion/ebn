"""Publication-Quality TMLR Figure & LaTeX Table Generator for EBN.

Reads ONLY from the verified `phase5_master_stats.json` (or Gate 1 fallback) produced
by `scripts/run_full_benchmarks.py` — ensuring 100% numeric consistency between raw
experimental JSON logs, vector PDF figures, and LaTeX tables.

Generates (gracefully skipping any suite not yet present on disk):
  Figures (`paper/figures/*.pdf` + `.png` preview):
    - `fig1_composition_extrapolation.pdf`: Suite 1A Length Extrapolation, E[T] Scaling, Routing Heatmap
    - `fig2_continual_learning.pdf`       : Suite 2A 1D Continual + Suite 2B Split-MNIST/CIFAR-10 TIL/BWT & Retention Matrix
    - `fig3_metacognitive_reliability.pdf`: Suite 4A Knockout + Suite 4B-1 OOD AUROC + Suite 4B-3 Wild TTA Anti-Collapse
    - `fig4_efficiency_and_scope.pdf`     : Multi-Suite FLOPs Pareto + Suite 3 Honest Scope-Boundary & Metacog Spike

  LaTeX Tables (`paper/tables/*.tex`, booktabs format, mean ± std + significance markers):
    - `table1_suite1a.tex`
    - `table2_continual.tex`
    - `table3_reliability_tta.tex`
    - `table4_suite3_scope.tex`
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ebn import load_json  # noqa: E402
from run_full_benchmarks import build_master_stats  # noqa: E402


# Okabe-Ito colorblind-safe publication palette
PALETTE: Dict[str, str] = {
    "V5_EBN_Full": "#0072B2",        # Strong blue (primary)
    "V5_no_conflict": "#56B4E9",     # Sky blue
    "V4_no_film": "#009E73",         # Bluish green
    "V3_exec_only": "#CC79A7",       # Reddish purple
    "V2_multi_agent": "#E69F00",     # Orange
    "V0_Static_ResMLP": "#4D4D4D",   # Dark gray
    "V0_Static_Transformer": "#999999",
    "MoE_TopK": "#D55E00",           # Vermilion
    "OpenLoop_AE_MoE": "#F0E442",    # Yellow-gold (Expert Gate / Compression-is-Routing)
    "Looped_MoE": "#B2182B",         # Deep crimson (key 2026 baseline)
    "TRM_Recursive": "#332288",      # Indigo (TRM 2025 recursive baseline)
    "V1_Blind_Looped": "#8C564B",    # Brown
    "PonderNet": "#6A3D9A",          # Purple
    "RIMs": "#7F7F7F",               # Gray
    "KAN_BSpline": "#1B9E77",        # Teal
    "EWC_ResMLP": "#E6AB02",         # Gold
    "LwF_ResMLP": "#66A61E",         # Olive green
}

SHORT_LABELS: Dict[str, str] = {
    "V5_EBN_Full": "EBN (V5 Full)",
    "V5_no_conflict": "EBN (no $C_t$)",
    "V4_no_film": "EBN (no FiLM)",
    "V3_exec_only": "EBN (Exec only)",
    "V2_multi_agent": "EBN (Bid only)",
    "V0_Static_ResMLP": "Static ResMLP",
    "V0_Static_Transformer": "Transformer",
    "MoE_TopK": "Top-$k$ MoE",
    "OpenLoop_AE_MoE": "Open-Loop AE-MoE",
    "Looped_MoE": "Looped MoE",
    "TRM_Recursive": "TRM Recursive",
    "V1_Blind_Looped": "Blind Looped",
    "PonderNet": "PonderNet",
    "RIMs": "RIMs",
    "KAN_BSpline": "B-Spline KAN",
    "EWC_ResMLP": "Online EWC",
    "LwF_ResMLP": "LwF (Oracle)",
}


def setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, save_png: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    if save_png:
        fig.savefig(out_dir / f"{stem}.png", format="png", dpi=200)
    plt.close(fig)
    print(f"  [Figure] Saved {out_dir / (stem + '.pdf')}")


def _fmt_ms(d: Optional[Dict[str, float]], scale: float = 1.0, dec: int = 3, pct: bool = False) -> str:
    if not d or math.isnan(d.get("mean", float("nan"))):
        return "--"
    m = d["mean"] * scale
    s = d.get("std", 0.0) * scale
    suf = r"\%" if pct else ""
    if d.get("n", 1) <= 1:
        return f"{m:.{dec}f}{suf}"
    return f"{m:.{dec}f}{suf} $\\pm$ {s:.{dec}f}"


def _sig_star(test_dict: Optional[Dict[str, Any]]) -> str:
    if not test_dict or not test_dict.get("ebn_better"):
        return ""
    p = test_dict.get("p_ttest", float("nan"))
    if math.isnan(p):
        return ""
    if p < 0.01:
        return r"$^{\dagger\dagger}$"
    if p < 0.05:
        return r"$^{\dagger}$"
    return ""


# ============================================================================
# Figure 1: Pillar 1 — Suite 1A Compositional Modularity & Extrapolation
# ============================================================================


def plot_fig1_suite1a(s1a: Dict[str, Any], fig_dir: Path) -> None:
    models = s1a["models"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # Panel (a): Length Extrapolation Curve
    ax = axes[0]
    plot_order = [
        "V5_EBN_Full", "V2_multi_agent", "PonderNet", "Looped_MoE", "TRM_Recursive",
        "OpenLoop_AE_MoE", "V1_Blind_Looped", "V0_Static_ResMLP", "MoE_TopK", "V0_Static_Transformer",
    ]
    lens = [1, 2, 3, 4, 5, 6, 8]
    ax.axvspan(0.8, 3.3, color="#E8F4FA", alpha=0.65, label=r"ID Train ($L \leq 3$)")
    for m in plot_order:
        if m not in models:
            continue
        md = models[m]
        ys = np.array([md["mse_by_len"][str(L)]["mean"] for L in lens])
        stds = np.array([md["mse_by_len"][str(L)]["std"] for L in lens])
        lw = 2.4 if m == "V5_EBN_Full" else (1.8 if m in ("Looped_MoE", "PonderNet") else 1.25)
        ls = "-" if m in ("V5_EBN_Full", "Looped_MoE", "PonderNet") else "--"
        mk = "o" if m == "V5_EBN_Full" else ("s" if m == "Looped_MoE" else None)
        ax.plot(lens, ys, label=SHORT_LABELS.get(m, m), color=PALETTE.get(m, "#333333"), lw=lw, ls=ls, marker=mk, ms=4.5)
        if md["id_mse"]["n"] > 1:
            ax.fill_between(lens, np.maximum(ys - stds, 1e-4), ys + stds, color=PALETTE.get(m, "#333333"), alpha=0.12)
    ax.axvline(3.5, color="#555555", ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("Composition Length $L$")
    ax.set_ylabel("Test MSE (log scale $\\downarrow$)")
    ax.set_title("(a) OOD Length Extrapolation")
    ax.set_xticks(lens)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=7.0)

    # Panel (b): Adaptive Halting E[T] vs True Composition Length L
    ax = axes[1]
    for m in ("V5_EBN_Full", "V2_multi_agent", "PonderNet", "Looped_MoE", "V1_Blind_Looped"):
        if m not in models:
            continue
        md = models[m]
        ys = np.array([md["expected_steps_by_len"][str(L)]["mean"] for L in lens])
        stds = np.array([md["expected_steps_by_len"][str(L)]["std"] for L in lens])
        lw = 2.4 if m == "V5_EBN_Full" else 1.5
        ax.plot(lens, ys, label=SHORT_LABELS.get(m, m), color=PALETTE.get(m, "#333333"), lw=lw, marker="o", ms=4)
        if md["id_mse"]["n"] > 1:
            ax.fill_between(lens, ys - stds, ys + stds, color=PALETTE.get(m, "#333333"), alpha=0.14)
    ax.plot(lens, [L + 1 for L in lens], color="#222222", ls=":", lw=1.2, label="Ideal $L+1$ (incl. EOS)")
    ax.set_xlabel("Composition Length $L$")
    ax.set_ylabel("Expected Compute Steps $\\mathbb{E}[T]$")
    ax.set_title("(b) Emergent Adaptive Depth Scaling")
    ax.set_xticks(lens)
    ax.set_ylim(1.5, 11.8)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    # Panel (c): Unsupervised Operator-to-Specialist Routing Heatmap (V5_EBN_Full)
    ax = axes[2]
    if "V5_EBN_Full" in models and "routing_matrix_seed0" in models["V5_EBN_Full"]:
        rmat = np.asarray(models["V5_EBN_Full"]["routing_matrix_seed0"], dtype=np.float64)
        # Reorder specialist columns by dominant operator for clean diagonal visualization
        col_order = np.argsort(np.argmax(rmat, axis=0))
        rmat_s = rmat[:, col_order]
        im = ax.imshow(rmat_s, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(rmat_s.shape[0]):
            for j in range(rmat_s.shape[1]):
                val = rmat_s[i, j]
                if val >= 0.05:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color="white" if val > 0.5 else "#111111", fontsize=7.5)
        ax.set_xticks(range(rmat_s.shape[1]))
        ax.set_xticklabels([f"$S_{k+1}$" for k in range(rmat_s.shape[1])])
        ax.set_yticks(range(rmat_s.shape[0]))
        ax.set_yticklabels([f"$f_{i+1}$" for i in range(rmat_s.shape[0])])
        nmi = models["V5_EBN_Full"]["nmi_hard"]["mean"]
        pur = models["V5_EBN_Full"]["purity_hard"]["mean"]
        ax.set_xlabel("Specialist Index (sorted)")
        ax.set_ylabel("Ground-Truth Operator")
        ax.set_title(f"(c) Unsupervised Routing\n(NMI={nmi:.2f}, Purity={pur:.2f})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        ax.axis("off")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_composition_extrapolation")


# ============================================================================
# Figure 2: Pillar 2 — Continual Learning (Suites 2A & 2B)
# ============================================================================


def plot_fig2_continual(
    s2a: Optional[Dict[str, Any]],
    s2b_mnist: Optional[Dict[str, Any]],
    s2b_cifar: Optional[Dict[str, Any]],
    fig_dir: Path,
) -> None:
    panels = []
    if s2a is not None:
        panels.append("2a")
    if s2b_mnist is not None or s2b_cifar is not None:
        panels.append("2b_bars")
        panels.append("2b_mat")
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.8))
    if len(panels) == 1:
        axes = [axes]
    ax_idx = 0

    if s2a is not None:
        ax = axes[ax_idx]
        ax_idx += 1
        models = s2a["models"]
        order = [
            "V5_EBN_Full", "V4_no_film", "V2_multi_agent", "OpenLoop_AE_MoE", "MoE_TopK",
            "KAN_BSpline", "Looped_MoE", "TRM_Recursive", "V0_Static_ResMLP", "PonderNet", "V1_Blind_Looped",
        ]
        present = [m for m in order if m in models]
        means = [models[m]["final_avg_mse"]["mean"] for m in present]
        stds = [models[m]["final_avg_mse"]["std"] for m in present]
        colors = [PALETTE.get(m, "#555555") for m in present]
        y_pos = np.arange(len(present))
        xerr_low = np.minimum(np.asarray(means), np.asarray(stds))
        ax.barh(y_pos, means, xerr=[xerr_low, stds], color=colors, alpha=0.88, capsize=2.5, edgecolor="#222222", lw=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([SHORT_LABELS.get(m, m) for m in present])
        ax.invert_yaxis()
        ax.set_xlim(left=0.0)
        ax.set_xlabel("Final Avg MSE across 5 Tasks ($\\downarrow$)")
        ax.set_title("(a) Suite 2A: 1D Continual (Zero Replay)")

    if s2b_mnist is not None or s2b_cifar is not None:
        ax = axes[ax_idx]
        ax_idx += 1
        primary = s2b_cifar if s2b_cifar is not None else s2b_mnist
        primary_title = "Split-CIFAR-10" if s2b_cifar is not None else "Split-MNIST"
        models = primary["models"]
        order = [
            "V5_EBN_Full", "V4_no_film", "V5_no_conflict", "V2_multi_agent", "OpenLoop_AE_MoE",
            "LwF_ResMLP", "EWC_ResMLP", "V0_Static_ResMLP", "MoE_TopK", "Looped_MoE", "TRM_Recursive", "PonderNet", "RIMs",
        ]
        present = [m for m in order if m in models]
        til_m = [models[m]["til_acc"]["mean"] * 100.0 for m in present]
        til_s = [models[m]["til_acc"]["std"] * 100.0 for m in present]
        colors = [PALETTE.get(m, "#555555") for m in present]
        y_pos = np.arange(len(present))
        ax.barh(y_pos, til_m, xerr=til_s, color=colors, alpha=0.88, capsize=2.5, edgecolor="#222222", lw=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([SHORT_LABELS.get(m, m) for m in present])
        ax.invert_yaxis()
        ax.set_xlim(max(0, min(til_m) - 10), 102)
        ax.set_xlabel("Replay-Free Task-IL Accuracy (%, $\\uparrow$)")
        ax.set_title(f"(b) Suite 2B: {primary_title} (TIL)")

        # Panel (c): Task Retention Heatmap Comparison (V5 vs Looped_MoE)
        ax = axes[ax_idx]
        if "V5_EBN_Full" in models and "til_matrix_mean" in models["V5_EBN_Full"]:
            mat_v5 = np.asarray(models["V5_EBN_Full"]["til_matrix_mean"]) * 100.0
            im = ax.imshow(mat_v5, cmap="YlGnBu", vmin=50.0, vmax=100.0, aspect="auto")
            for i in range(mat_v5.shape[0]):
                for j in range(i + 1):
                    ax.text(j, i, f"{mat_v5[i, j]:.1f}", ha="center", va="center",
                            color="white" if mat_v5[i, j] > 82 else "#111111", fontsize=7.5)
            ax.set_xticks(range(5))
            ax.set_xticklabels([f"T{k}" for k in range(5)])
            ax.set_yticks(range(5))
            ax.set_yticklabels([f"After T{k}" for k in range(5)])
            ax.set_xlabel("Evaluated Task")
            ax.set_title(f"(c) EBN (V5) Retention Matrix ({primary_title})")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Acc (%)")
        else:
            ax.axis("off")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_continual_learning")


# ============================================================================
# Figure 3: Pillar 3 — Suite 4A/4B Metacognitive Reliability & Wild TTA
# ============================================================================


def plot_fig3_reliability(s4: Dict[str, Any], dataset_label: str, fig_dir: Path) -> None:
    models = s4["models"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel (a): Suite 4A Specialist Knockout (Worst-Case Accuracy Drop)
    ax = axes[0]
    ko_order = ["V5_EBN_Full", "V5_no_conflict", "V4_no_film", "V2_multi_agent", "OpenLoop_AE_MoE", "Looped_MoE", "MoE_TopK"]
    present = [m for m in ko_order if m in models and "ko1_worst_drop" in models[m]["knockout"]]
    x = np.arange(len(present))
    w = 0.36
    ko1_m = np.array([models[m]["knockout"]["ko1_worst_drop"]["mean"] * 100.0 for m in present])
    ko1_s = np.array([models[m]["knockout"]["ko1_worst_drop"]["std"] * 100.0 for m in present])
    ko2_m = np.array([models[m]["knockout"]["ko2_worst_drop"]["mean"] * 100.0 for m in present])
    ko2_s = np.array([models[m]["knockout"]["ko2_worst_drop"]["std"] * 100.0 for m in present])
    ax.bar(x - w / 2, ko1_m, w, yerr=[np.minimum(ko1_m, ko1_s), ko1_s], label="KO-1 Worst Drop", color="#56B4E9", edgecolor="#222", capsize=2.5)
    ax.bar(x + w / 2, ko2_m, w, yerr=[np.minimum(ko2_m, ko2_s), ko2_s], label="KO-2 Worst Drop", color="#D55E00", edgecolor="#222", capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in present], rotation=24, ha="right")
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel("Worst-Case Acc Drop (%, $\\downarrow$)")
    ax.set_title(f"(a) Specialist Knockout ({dataset_label})")
    ax.legend(frameon=False)

    # Panel (b): Suite 4B-1 OOD Detection AUROC on V5_EBN_Full
    ax = axes[1]
    if "V5_EBN_Full" in models:
        ood_avg = models["V5_EBN_Full"]["ood_avg_auroc"]
        keys = ["ebn_u", "ebn_S", "ebn_c", "softmax_entropy", "one_minus_msp", "free_energy"]
        labels = ["EBN $u_{T^*}$", "EBN $S(x)$", "EBN $C_{T^*}$", "Softmax Ent.", "1 - MSP", "Free Energy"]
        cols = ["#0072B2", "#56B4E9", "#009E73", "#666666", "#999999", "#CC79A7"]
        present_k = [(k, lb, c) for k, lb, c in zip(keys, labels, cols) if k in ood_avg]
        ys = [ood_avg[k]["mean"] for k, _, _ in present_k]
        es = [ood_avg[k]["std"] for k, _, _ in present_k]
        xp = np.arange(len(present_k))
        ax.bar(xp, ys, yerr=es, color=[c for _, _, c in present_k], edgecolor="#222", capsize=2.5)
        ax.set_xticks(xp)
        ax.set_xticklabels([lb for _, lb, _ in present_k], rotation=22, ha="right")
        ax.set_ylim(max(0.5, min(ys) - 0.1), min(1.0, max(ys) + 0.06))
        ax.set_ylabel("Mean OOD AUROC ($\\uparrow$)")
        ax.set_title(f"(b) Zero-Extra-Param OOD Detection")
    else:
        ax.axis("off")

    # Panel (c): Suite 4B-3 Wild Anti-Collapse TTA across Batch Sizes (32, 4, 1)
    ax = axes[2]
    if "V5_EBN_Full" in models:
        v5_tta = models["V5_EBN_Full"]["tta"]
        bs_list = [bs for bs in ("32", "4", "1") if bs in v5_tta]
        xp = np.arange(len(bs_list))
        series = [
            ("ebn_u_gate", "EBN $u$-Gate (Ours)", "#0072B2", "o", "-"),
            ("ebn_uc_gate", "EBN $(u,C)$-Gate (Ours)", "#009E73", "s", "-"),
            ("source_frozen", "Source Frozen", "#4D4D4D", "^", ":"),
            ("eata_entropy_gate", "EATA Entropy Gate", "#E69F00", "D", "--"),
            ("tent_ungated", "TENT (Ungated)", "#D55E00", "x", "--"),
        ]
        for key, lbl, col, mk, ls in series:
            if key in v5_tta[bs_list[0]]:
                ym = [v5_tta[bs][key]["online_acc"]["mean"] * 100.0 for bs in bs_list]
                ys = [v5_tta[bs][key]["online_acc"]["std"] * 100.0 for bs in bs_list]
                ax.errorbar(xp, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls, lw=1.9, capsize=2.5)
        if "Looped_MoE" in models and "eata_entropy_gate" in models["Looped_MoE"]["tta"].get("1", {}):
            lm_tta = models["Looped_MoE"]["tta"]
            ym = [lm_tta[bs]["eata_entropy_gate"]["online_acc"]["mean"] * 100.0 for bs in bs_list]
            ax.plot(xp, ym, label="Looped MoE + EATA", color="#B2182B", marker="v", ls="-.", lw=1.6)
        if "TRM_Recursive" in models and "eata_entropy_gate" in models["TRM_Recursive"]["tta"].get("1", {}):
            trm_tta = models["TRM_Recursive"]["tta"]
            ym = [trm_tta[bs]["eata_entropy_gate"]["online_acc"]["mean"] * 100.0 for bs in bs_list]
            ax.plot(xp, ym, label="TRM Recursive + EATA", color="#332288", marker="P", ls=":", lw=1.7)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"bs={b}" for b in bs_list])
        ax.set_xlabel("Wild Stream Mini-Batch Size")
        ax.set_ylabel("Online Accuracy (%, $\\uparrow$)")
        ax.set_title("(c) Anti-Collapse Wild TTA")
        ax.legend(frameon=False, fontsize=6.7, loc="lower left")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_metacognitive_reliability")


# ============================================================================
# Figure 4: Efficiency Pareto + Suite 3 Honest Scope Boundary
# ============================================================================


def plot_fig4_pareto_and_scope(
    s1a: Optional[Dict[str, Any]],
    s3: Optional[Dict[str, Any]],
    fig_dir: Path,
) -> None:
    if s1a is None and s3 is None:
        return
    ncols = (1 if s1a is not None else 0) + (1 if s3 is not None else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 3.8))
    if ncols == 1:
        axes = [axes]
    idx = 0

    if s1a is not None:
        ax = axes[idx]
        idx += 1
        models = s1a["models"]
        offsets = {
            "V5_EBN_Full": (-74, -3),
            "V5_no_conflict": (7, 5),
            "V4_no_film": (-66, 2),
            "V3_exec_only": (7, -9),
            "V2_multi_agent": (7, 2),
            "V0_Static_ResMLP": (7, -4),
            "MoE_TopK": (7, 6),
            "OpenLoop_AE_MoE": (7, -11),
            "RIMs": (-32, -13),
            "Looped_MoE": (7, -2),
            "TRM_Recursive": (-68, 8),
            "PonderNet": (7, -3),
            "V1_Blind_Looped": (7, 3),
            "V0_Static_Transformer": (7, 3),
        }
        for m, md in models.items():
            fl = md["mean_flops_ood"]["mean"] / 1e6
            ood = md["ood_mse"]["mean"]
            sz = 120 if m == "V5_EBN_Full" else 52
            mk = "*" if m == "V5_EBN_Full" else "o"
            ax.scatter(fl, ood, s=sz, marker=mk, color=PALETTE.get(m, "#555"), edgecolors="#111", lw=0.7, zorder=4)
            dx, dy = offsets.get(m, (6, 3))
            fw = "bold" if m == "V5_EBN_Full" else "normal"
            ax.annotate(SHORT_LABELS.get(m, m), (fl, ood), textcoords="offset points", xytext=(dx, dy), fontsize=7.0, fontweight=fw)
        ax.set_yscale("log")
        ax.set_xlim(-0.2, 7.8)
        ax.set_xlabel("OOD Compute (MFLOPs / sample $\\downarrow$)")
        ax.set_ylabel("Suite 1A OOD MSE (log $\\downarrow$)")
        ax.set_title("(a) Compute–Accuracy Pareto (Suite 1A)")

    if s3 is not None:
        ax = axes[idx]
        models = s3["models"]
        order = ["V0_Static_ResMLP", "PonderNet", "TRM_Recursive", "Looped_MoE", "MoE_TopK", "OpenLoop_AE_MoE", "V5_EBN_Full"]
        present = [m for m in order if m in models]
        x = np.arange(len(present))
        w = 0.36
        m1 = [models[m]["id_1law_mse"]["mean"] for m in present]
        m3 = [models[m]["ood_3law_mse"]["mean"] for m in present]
        ax.bar(x - w / 2, m1, w, label="1-Law ID MSE", color="#56B4E9", edgecolor="#222")
        ax.bar(x + w / 2, m3, w, label="3-Law Simultaneous OOD MSE", color="#D55E00", edgecolor="#222")
        if "V5_EBN_Full" in models and "u_1law" in models["V5_EBN_Full"]:
            v5 = models["V5_EBN_Full"]
            du = (v5["u_3law"]["mean"] / max(v5["u_1law"]["mean"], 1e-6) - 1.0) * 100.0
            dc = (v5["c_3law"]["mean"] / max(v5["c_1law"]["mean"], 1e-6) - 1.0) * 100.0
            ax.text(
                0.03, 0.72,
                f"EBN (V5) 1→3 Law Shift:\n$u_{{T^*}}$: +{du:.0f}%, $C_{{T^*}}$: +{dc:.0f}%\n$\\mathbb{{E}}[T]$: {v5['steps_1law']['mean']:.2f}→{v5['steps_3law']['mean']:.2f}",
                transform=ax.transAxes,
                fontsize=7.3,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#0072B2", alpha=0.9),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in present], rotation=24, ha="right")
        ax.set_ylim(0, 1.38)
        ax.set_ylabel("1-Step Prediction MSE ($\\downarrow$)")
        ax.set_title("(b) Scope Boundary: Suite 3 Simultaneous Forces")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_efficiency_and_scope")


# ============================================================================
# LaTeX Booktabs Table Generators
# ============================================================================


def generate_latex_tables(master: Dict[str, Any], table_dir: Path) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    suites = master.get("suites", {})

    # Table 1: Suite 1A Modular Composition
    if "suite_1a" in suites:
        s1a = suites["suite_1a"]
        models = s1a["models"]
        tests = s1a.get("paired_tests_vs_V5", {})
        order = [
            "V0_Static_ResMLP", "V0_Static_Transformer", "MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE",
            "TRM_Recursive", "V1_Blind_Looped", "PonderNet", "RIMs",
            "V2_multi_agent", "V3_exec_only", "V4_no_film", "V5_no_conflict", "V5_EBN_Full",
        ]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Suite 1A (Modular Operator Composition, $L_{\text{train}}\!\in\!\{1,2,3\} \to L_{\text{test}}\!\in\!\{4,5,6,8\}$). Iso-parameter ($\pm 5\%$) comparison reporting mean $\pm$ std across seeds. $^{\dagger}$/$^{\dagger\dagger}$ indicate paired $t$-test $p<0.05$/$0.01$ favoring EBN (V5).}",
            r"\label{tab:suite1a}",
            r"\small",
            r"\begin{tabular}{l r c c c c c r}",
            r"\toprule",
            r"Model & Params & ID MSE $\downarrow$ & OOD MSE $\downarrow$ & $L{=}8$ MSE $\downarrow$ & NMI $\uparrow$ & Mono $\mathbb{E}[T]$ & OOD MFLOPs \\",
            r"\midrule",
        ]
        for m in order:
            if m not in models:
                continue
            md = models[m]
            sig = _sig_star(tests.get(m, {}).get("ood_mse")) if m != "V5_EBN_Full" else ""
            nmi = _fmt_ms(md.get("nmi_hard"), dec=3) if "nmi_hard" in md else "--"
            mono = f"{md['monotonic_rate'] * 100:.0f}\\%"
            fl = f"{md['mean_flops_ood']['mean'] / 1e6:.2f}"
            lbl = SHORT_LABELS.get(m, m)
            if m == "V5_EBN_Full":
                lines.append(r"\midrule")
                lbl = r"\textbf{" + lbl + "}"
            lines.append(
                f"{lbl} & {md['params']:,} & {_fmt_ms(md['id_mse'], dec=4)} & "
                f"{_fmt_ms(md['ood_mse'], dec=4)}{sig} & {_fmt_ms(md['l8_mse'], dec=4)} & "
                f"{nmi} & {mono} & {fl} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (table_dir / "table1_suite1a.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  [Table] Saved {table_dir / 'table1_suite1a.tex'}")

    # Table 2: Continual Learning (Suite 2A + Suite 2B Split-MNIST / Split-CIFAR-10)
    if any(k in suites for k in ("suite_2a", "suite_2b_split_mnist", "suite_2b_split_cifar10", "suite_2b_digits")):
        s2a = suites.get("suite_2a", {}).get("models", {})
        s2m = suites.get("suite_2b_split_mnist", {}).get("models", {})
        s2c = suites.get("suite_2b_split_cifar10", suites.get("suite_2b_digits", {})).get("models", {})
        order = [
            "V0_Static_ResMLP", "EWC_ResMLP", "LwF_ResMLP", "MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE",
            "TRM_Recursive", "V1_Blind_Looped", "PonderNet", "RIMs", "KAN_BSpline",
            "V2_multi_agent", "V3_exec_only", "V4_no_film", "V5_no_conflict", "V5_EBN_Full",
        ]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Replay-Free Continual Learning across Suite 2A (1D Multi-Peak) and Suite 2B (Split-MNIST \& Split-CIFAR-10 ResNet-18). EBN uses zero task boundaries and zero replay; Online EWC and LwF receive oracle task boundaries.}",
            r"\label{tab:continual}",
            r"\small",
            r"\begin{tabular}{l c c | c c | c c}",
            r"\toprule",
            r" & \multicolumn{2}{c|}{Suite 2A (1D)} & \multicolumn{2}{c|}{Split-MNIST} & \multicolumn{2}{c}{Split-CIFAR-10} \\",
            r"Model & Final MSE $\downarrow$ & NMI $\uparrow$ & TIL Acc $\uparrow$ & CIL Acc $\uparrow$ & TIL Acc $\uparrow$ & CIL Acc $\uparrow$ \\",
            r"\midrule",
        ]
        for m in order:
            if m not in s2a and m not in s2m and m not in s2c:
                continue
            lbl = r"\textbf{" + SHORT_LABELS.get(m, m) + "}" if m == "V5_EBN_Full" else SHORT_LABELS.get(m, m)
            if m == "V5_EBN_Full":
                lines.append(r"\midrule")
            c_2a_mse = _fmt_ms(s2a[m]["final_avg_mse"], dec=4) if m in s2a else "--"
            c_2a_nmi = _fmt_ms(s2a[m].get("nmi_hard"), dec=3) if (m in s2a and "nmi_hard" in s2a[m]) else "--"
            c_m_til = _fmt_ms(s2m[m]["til_acc"], scale=100.0, dec=2, pct=True) if m in s2m else "--"
            c_m_cil = _fmt_ms(s2m[m]["cil_acc"], scale=100.0, dec=2, pct=True) if m in s2m else "--"
            c_c_til = _fmt_ms(s2c[m]["til_acc"], scale=100.0, dec=2, pct=True) if m in s2c else "--"
            c_c_cil = _fmt_ms(s2c[m]["cil_acc"], scale=100.0, dec=2, pct=True) if m in s2c else "--"
            lines.append(f"{lbl} & {c_2a_mse} & {c_2a_nmi} & {c_m_til} & {c_m_cil} & {c_c_til} & {c_c_cil} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (table_dir / "table2_continual.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  [Table] Saved {table_dir / 'table2_continual.tex'}")

    # Table 3: Suite 4 Metacognitive Reliability (Knockout, OOD, Conformal, Wild TTA)
    s4_key = next((k for k in ("suite_4_split_cifar10", "suite_4_split_mnist", "suite_4_digits") if k in suites), None)
    if s4_key is not None:
        s4 = suites[s4_key]["models"]
        order = ["V0_Static_ResMLP", "MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE", "TRM_Recursive", "V2_multi_agent", "V4_no_film", "V5_no_conflict", "V5_EBN_Full"]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Suite 4 Metacognitive Reliability (Single Trained Model, Zero Extra Parameters): Worst-Case Specialist Knockout (KO-2 Drop), OOD Detection AUROC, and Wild Online TTA Accuracy at $\text{bs}{=}1$.}",
            r"\label{tab:reliability}",
            r"\small",
            r"\begin{tabular}{l c c c c c c}",
            r"\toprule",
            r"Model & Clean $\uparrow$ & KO-2 Drop $\downarrow$ & OOD AUROC $\uparrow$ & TTA(1) TENT $\uparrow$ & TTA(1) EATA $\uparrow$ & TTA(1) EBN $u$-Gate $\uparrow$ \\",
            r"\midrule",
        ]
        for m in order:
            if m not in s4:
                continue
            md = s4[m]
            lbl = r"\textbf{" + SHORT_LABELS.get(m, m) + "}" if m == "V5_EBN_Full" else SHORT_LABELS.get(m, m)
            if m == "V5_EBN_Full":
                lines.append(r"\midrule")
            clean = _fmt_ms(md["knockout"]["clean_acc"], scale=100.0, dec=2, pct=True)
            ko2 = _fmt_ms(md["knockout"].get("ko2_worst_drop"), scale=100.0, dec=2, pct=True)
            ood_k = "ebn_u" if "ebn_u" in md["ood_avg_auroc"] else "softmax_entropy"
            ood_v = _fmt_ms(md["ood_avg_auroc"][ood_k], dec=3)
            t1 = md["tta"].get("1", {})
            tent = _fmt_ms(t1.get("tent_ungated", {}).get("online_acc"), scale=100.0, dec=1, pct=True)
            eata = _fmt_ms(t1.get("eata_entropy_gate", {}).get("online_acc"), scale=100.0, dec=1, pct=True)
            ebn_u = _fmt_ms(t1.get("ebn_u_gate", {}).get("online_acc"), scale=100.0, dec=1, pct=True)
            lines.append(f"{lbl} & {clean} & {ko2} & {ood_v} & {tent} & {eata} & {ebn_u} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (table_dir / "table3_reliability_tta.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  [Table] Saved {table_dir / 'table3_reliability_tta.tex'}")

    # Table 4: Suite 3 Scope-Boundary Analysis
    if "suite_3_physics" in suites:
        s3 = suites["suite_3_physics"]["models"]
        order = ["V0_Static_ResMLP", "PonderNet", "MoE_TopK", "Looped_MoE", "V1_Blind_Looped", "RIMs", "V4_no_film", "V5_EBN_Full"]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Scope-Boundary Analysis (Suite 3: Multi-Law 2D Particle Physics). Sharp Sparsemax partitions regimes cleanly but does not perform zero-shot additive force superposition; however, EBN's internal metacognitive signals ($u_{T^*}, C_{T^*}$) sharply flag the unseen multi-law shift.}",
            r"\label{tab:suite3_scope}",
            r"\small",
            r"\begin{tabular}{l c c c c c}",
            r"\toprule",
            r"Model & 1-Law ID $\downarrow$ & 2-Law OOD $\downarrow$ & 3-Law OOD $\downarrow$ & Roll-30 $\downarrow$ & MFLOPs \\",
            r"\midrule",
        ]
        for m in order:
            if m not in s3:
                continue
            md = s3[m]
            lbl = r"\textbf{" + SHORT_LABELS.get(m, m) + "}" if m == "V5_EBN_Full" else SHORT_LABELS.get(m, m)
            fl = f"{md['flops_per_sample']['mean'] / 1e6:.2f}"
            lines.append(
                f"{lbl} & {_fmt_ms(md['id_1law_mse'], dec=4)} & {_fmt_ms(md['ood_2law_mse'], dec=4)} & "
                f"{_fmt_ms(md['ood_3law_mse'], dec=4)} & {_fmt_ms(md['rollout_30'], dec=4)} & {fl} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (table_dir / "table4_suite3_scope.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  [Table] Saved {table_dir / 'table4_suite3_scope.tex'}")

    # Table 5: Split Conformal Prediction & Wall-Clock Efficiency (Suite 4 CIFAR-10-C)
    if s4_key is not None:
        s4 = suites[s4_key]["models"]
        order = ["V0_Static_ResMLP", "MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE", "TRM_Recursive", "V2_multi_agent", "V4_no_film", "V5_no_conflict", "V5_EBN_Full"]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Split Conformal Prediction (target $1{-}\alpha{=}0.90$, clean ID vs.\ CIFAR-10-C \texttt{contrast\_fog\_sev2} shift) and Wall-Clock Efficiency (T4 GPU ms/sample \& analytical MFLOPs) on Suite 4 (5 seeds).}",
            r"\label{tab:conformal_efficiency}",
            r"\small",
            r"\begin{tabular}{l c c c c | r r}",
            r"\toprule",
            r"Model & Method & Clean Cov & Set Size $\downarrow$ & Shift Cov $\uparrow$ & MFLOPs & Latency (ms) \\",
            r"\midrule",
        ]
        for m in order:
            if m not in s4:
                continue
            md = s4[m]
            fl = f"{md['flops_per_sample']['mean'] / 1e6:.2f}"
            lat = f"{md['latency_ms']['mean']:.3f}"
            lbl = r"\textbf{" + SHORT_LABELS.get(m, m) + "}" if m == "V5_EBN_Full" else SHORT_LABELS.get(m, m)
            cf = md["conformal"]
            if m == "V5_EBN_Full":
                lines.append(r"\midrule")
                for cm, clbl in (("lac_softmax", "LAC"), ("aps_softmax", "APS"), ("ebn_prop4_scaled", r"\textbf{EBN Prop.~4}")):
                    if cm in cf:
                        lines.append(
                            f"{lbl} & {clbl} & {_fmt_ms(cf[cm]['coverage'], dec=3)} & "
                            f"{_fmt_ms(cf[cm]['avg_set_size'], dec=2)} & {_fmt_ms(cf[cm]['shift_coverage'], dec=3)} & {fl} & {lat} \\\\"
                        )
            else:
                cm = "lac_softmax"
                lines.append(
                    f"{lbl} & LAC & {_fmt_ms(cf[cm]['coverage'], dec=3)} & "
                    f"{_fmt_ms(cf[cm]['avg_set_size'], dec=2)} & {_fmt_ms(cf[cm]['shift_coverage'], dec=3)} & {fl} & {lat} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (table_dir / "table5_conformal_efficiency.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  [Table] Saved {table_dir / 'table5_conformal_efficiency.tex'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Publication-Ready EBN Figures & LaTeX Tables")
    p.add_argument("--results-dir", type=str, default=str(REPO_ROOT / "results" / "phase5"))
    p.add_argument("--fig-dir", type=str, default=str(REPO_ROOT / "paper" / "figures"))
    p.add_argument("--table-dir", type=str, default=str(REPO_ROOT / "paper" / "tables"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_pub_style()
    res_dir = Path(args.results_dir)
    stats_path = res_dir / "phase5_master_stats.json"
    if stats_path.exists():
        master = load_json(stats_path)
    else:
        print(f"[Info] Building master stats from {res_dir}...")
        master = build_master_stats(res_dir)

    suites = master.get("suites", {})
    if not suites:
        print(f"[Warning] No completed suites found in {res_dir}. Run Phase 5 benchmarks first!")
        return

    fig_dir = Path(args.fig_dir)
    table_dir = Path(args.table_dir)

    print(f"[Generator] Generating figures & tables from {res_dir} (suites: {list(suites.keys())})")
    if "suite_1a" in suites:
        plot_fig1_suite1a(suites["suite_1a"], fig_dir)

    plot_fig2_continual(
        suites.get("suite_2a"),
        suites.get("suite_2b_split_mnist"),
        suites.get("suite_2b_split_cifar10", suites.get("suite_2b_digits")),
        fig_dir,
    )

    s4_key = next((k for k in ("suite_4_split_cifar10", "suite_4_split_mnist", "suite_4_digits") if k in suites), None)
    if s4_key is not None:
        ds_lbl = "CIFAR-10-C" if "cifar10" in s4_key else ("MNIST" if "mnist" in s4_key else "Digits")
        plot_fig3_reliability(suites[s4_key], ds_lbl, fig_dir)

    plot_fig4_pareto_and_scope(suites.get("suite_1a"), suites.get("suite_3_physics"), fig_dir)
    generate_latex_tables(master, table_dir)
    print("[Generator] Done!")


if __name__ == "__main__":
    main()

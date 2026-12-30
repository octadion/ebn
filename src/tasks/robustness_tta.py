"""Suite 4: Robustness, Specialist Knockout Self-Healing, OOD Detection, Split Conformal & Anti-Collapse TTA.

Evaluates the internal metacognitive capabilities of a SINGLE trained EBN model
(zero retraining, zero extra parameters) across four tightly coupled axes:

- **Suite 4A (Specialist Knockout Self-Healing):**
  Force-zero 1 or 2 specialists at test time (both random and worst-case most-active
  knockout); measure accuracy drop and executive step compensation E[T] vs. TopKMoE
  and LoopedTopKMoE.
- **Suite 4B-1 (OOD / Corruption Shift Detection AUROC):**
  Evaluate clean ID vs. corrupted OOD streams (synthetic feature corruptions matching
  Gaussian noise, impulse/dropout, contrast/scale shift, and random subspace blur across
  severities 1..5 — plus real CIFAR-10-C image corruptions when torchvision is available).
  Compares EBN's u_{T*}, C_{T*}, and S(x) = u_{T*} + gamma * C_{T*} against Softmax
  Entropy, 1 - Max Softmax Prob (MSP), and Free Energy (Liu et al., NeurIPS 2020).
- **Suite 4B-2 (Split Conformal Prediction — Proposition 4):**
  Evaluates finite-sample empirical coverage (target 1 - alpha = 0.90) and average
  prediction set size |C(x)| comparing standard LAC (1 - p_y), APS (Romano et al., 2020),
  and EBN difficulty-scaled nonconformity score (1 - p_y) / (sigma_0 + kappa * S(x)).
- **Suite 4B-3 (Anti-Collapse Test-Time Adaptation under Micro-Batch & Imbalanced Shift):**
  Tests online LayerNorm adaptation across batch sizes {32, 4, 1} and class-imbalanced
  shifted streams, comparing:
    (1) Source Frozen (No-TTA),
    (2) Ungated TENT (Wang et al., ICLR 2021),
    (3) EATA-style Output-Entropy-Filtered TTA (Niu et al., ICML 2022),
    (4) EBN u-only Gated TTA,
    (5) EBN (u_t, C_t)-Gated TTA (Proposition 4, thresholds calibrated ONLY on clean val!).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import Tensor

from ebn import ExecutiveBiddingNetwork, LoopedTopKMoE, OpenLoopAEMoE, TopKMoE


# ============================================================================
# Corruption Shift Generators (Feature-Level & CIFAR-10-C Compatible)
# ============================================================================


def apply_feature_corruptions(
    x: Tensor,
    corruption: str,
    severity: int = 3,
    seed: int = 0,
) -> Tensor:
    """Apply realistic feature-space distribution shifts (severities 1..5).

    Supports both offline Digits/MNIST tests and cached frozen vision embeddings:
    - `gaussian_noise`: Additive isotropic Gaussian noise (sigma = 0.35 * sev)
    - `impulse_spike`: Heavy-tailed salt-and-pepper / outlier spikes (p = 0.05 * sev)
    - `feature_dropout`: Random sensor/patch occlusion zeroing (p = 0.12 * sev)
    - `scale_shift`: Global contrast/gain + bias shift (simulates fog/brightness/weather)
    - `subspace_mix`: Adversarial feature permutation/mixing (strong semantic OOD)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed + 100 * severity)
    xc = x.detach().cpu().clone()
    sev = max(1, min(5, int(severity)))

    if corruption == "gaussian_noise":
        noise = torch.randn(xc.shape, generator=gen) * (0.40 * sev)
        return (xc + noise).to(x.device)
    if corruption == "impulse_spike":
        mask = torch.rand(xc.shape, generator=gen) < (0.05 * sev)
        spikes = (torch.randint(0, 2, xc.shape, generator=gen).float() * 2.0 - 1.0) * (2.5 + 0.8 * sev)
        return torch.where(mask, spikes, xc).to(x.device)
    if corruption == "feature_dropout":
        keep = (torch.rand(xc.shape, generator=gen) >= (0.14 * sev)).float()
        return (xc * keep).to(x.device)
    if corruption == "scale_shift":
        gain = 1.0 + 0.25 * sev
        bias = torch.randn((1, xc.size(1)), generator=gen) * (0.35 * sev)
        return (xc * gain + bias).to(x.device)
    if corruption == "subspace_mix":
        d = xc.size(1)
        perm = torch.randperm(d, generator=gen)
        alpha = 0.18 * sev
        return ((1.0 - alpha) * xc + alpha * xc[:, perm]).to(x.device)

    raise ValueError(f"Unknown corruption: {corruption}")


CORRUPTION_TYPES: Tuple[str, ...] = (
    "gaussian_noise",
    "impulse_spike",
    "feature_dropout",
    "scale_shift",
    "subspace_mix",
)


@torch.no_grad()
def extract_model_signals(
    model: nn.Module,
    x: Tensor,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    knockout_mask: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """Run deterministic inference and collect logits, probs, OOD scores, E[T], and weights."""
    model.eval()
    dev = device or next(model.parameters()).device
    is_ebn = isinstance(model, ExecutiveBiddingNetwork)
    has_u = isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE))
    supports_ko = isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE, TopKMoE, LoopedTopKMoE))

    logits_list: List[Tensor] = []
    steps_list: List[Tensor] = []
    u_list: List[Tensor] = []
    c_list: List[Tensor] = []
    w_list: List[Tensor] = []

    for start in range(0, x.size(0), batch_size):
        xb = x[start : start + batch_size].to(dev)
        if supports_ko and knockout_mask is not None:
            out = model(xb, knockout_mask=knockout_mask)
        else:
            out = model(xb)
        logits = out.get("pred_expected", out["preds"])
        logits_list.append(logits.detach().cpu())
        steps_list.append(out["expected_steps"].detach().cpu())
        if has_u and "u_final" in out:
            u_list.append(out["u_final"].detach().cpu())
        if is_ebn and "c_final" in out:
            c_list.append(out["c_final"].detach().cpu())
        if "weights" in out and out["weights"] is not None:
            w = out["weights"].detach().cpu()
            p_h = out["p_halt"].detach().cpu()
            w_s = (p_h.unsqueeze(-1) * w).sum(dim=1) if p_h.size(1) == w.size(1) else w.mean(dim=1)
            w_list.append(w_s)

    logits_all = torch.cat(logits_list, dim=0)
    probs = F.softmax(logits_all, dim=-1)
    eps = 1e-12
    softmax_entropy = -(probs * (probs.clamp(min=eps).log())).sum(dim=-1)
    one_minus_msp = 1.0 - probs.max(dim=-1).values
    # Free Energy OOD score (Liu et al., NeurIPS 2020): -logsumexp(logits) (higher => more OOD)
    free_energy = -torch.logsumexp(logits_all, dim=-1)

    res: Dict[str, np.ndarray] = {
        "logits": logits_all.numpy(),
        "probs": probs.numpy(),
        "preds": logits_all.argmax(dim=-1).numpy(),
        "expected_steps": torch.cat(steps_list, dim=0).numpy(),
        "softmax_entropy": softmax_entropy.numpy(),
        "one_minus_msp": one_minus_msp.numpy(),
        "free_energy": free_energy.numpy(),
    }
    if u_list:
        res["u_final"] = torch.cat(u_list, dim=0).numpy()
    if c_list:
        res["c_final"] = torch.cat(c_list, dim=0).numpy()
    if w_list:
        res["weights"] = torch.cat(w_list, dim=0).numpy()
    return res


# ============================================================================
# Suite 4A: Specialist Knockout Self-Healing
# ============================================================================


def evaluate_knockout_robustness(
    model: nn.Module,
    x_test: Tensor,
    y_test: Tensor,
    device: torch.device,
    knockout_counts: Sequence[int] = (1, 2),
) -> Dict[str, Any]:
    """Evaluate accuracy retention and step compensation under random & worst-case knockout."""
    y_np = y_test.cpu().numpy()
    base = extract_model_signals(model, x_test, device=device)
    base_acc = float((base["preds"] == y_np).mean())
    base_steps = float(base["expected_steps"].mean())

    out: Dict[str, Any] = {
        "clean_acc": base_acc,
        "clean_expected_steps": base_steps,
    }
    if "weights" not in base:
        return out

    usage = base["weights"].mean(axis=0)  # (K,)
    k_num = len(usage)
    rank_desc = np.argsort(-usage).tolist()  # Most-used specialists first

    for m in knockout_counts:
        if m >= k_num:
            continue
        # 1. Worst-case knockout (remove top-m most-used specialists!)
        worst_ids = rank_desc[:m]
        sig_w = extract_model_signals(model, x_test, device=device, knockout_mask=worst_ids)
        worst_acc = float((sig_w["preds"] == y_np).mean())
        out[f"ko{m}_worst_acc"] = worst_acc
        out[f"ko{m}_worst_drop"] = base_acc - worst_acc
        out[f"ko{m}_worst_steps"] = float(sig_w["expected_steps"].mean())
        if "u_final" in sig_w:
            out[f"ko{m}_worst_u_ratio"] = float(sig_w["u_final"].mean() / max(base["u_final"].mean(), 1e-8))
        if "c_final" in sig_w:
            out[f"ko{m}_worst_c_ratio"] = float(sig_w["c_final"].mean() / max(base["c_final"].mean(), 1e-8))

        # 2. Average single/pair knockout across all singletons (or deterministic sample of pairs)
        if m == 1:
            combos = [[i] for i in range(k_num)]
        else:
            combos = [[i, j] for i in range(k_num) for j in range(i + 1, k_num)]
        accs = []
        steps = []
        for ko in combos:
            s_k = extract_model_signals(model, x_test, device=device, knockout_mask=ko)
            accs.append(float((s_k["preds"] == y_np).mean()))
            steps.append(float(s_k["expected_steps"].mean()))
        out[f"ko{m}_avg_acc"] = float(np.mean(accs))
        out[f"ko{m}_avg_drop"] = base_acc - float(np.mean(accs))
        out[f"ko{m}_avg_steps"] = float(np.mean(steps))

    return out


# ============================================================================
# Suite 4B-1: OOD & Corruption Shift Detection AUROC
# ============================================================================


def evaluate_ood_detection(
    model: nn.Module,
    x_val_clean: Tensor,
    x_test_clean: Tensor,
    ood_sets: Dict[str, Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """Compute OOD detection AUROC comparing EBN (u, C, S=u+gamma*C) vs Softmax Entropy / MSP / Free Energy.

    Note: `gamma` is calibrated strictly on CLEAN validation std(u)/std(C) — ZERO OOD peeking!
    """
    val_sig = extract_model_signals(model, x_val_clean, device=device)
    id_sig = extract_model_signals(model, x_test_clean, device=device)
    has_u = "u_final" in id_sig
    has_c = "c_final" in id_sig

    gamma = 1.0
    if has_u and has_c:
        std_u = float(np.std(val_sig["u_final"]))
        std_c = float(np.std(val_sig["c_final"]))
        gamma = std_u / max(std_c, 1e-6)

    per_shift: Dict[str, Dict[str, float]] = {}
    score_keys = ["softmax_entropy", "one_minus_msp", "free_energy"]
    if has_u:
        score_keys.append("ebn_u")
    if has_u and has_c:
        score_keys += ["ebn_c", "ebn_S"]

    for shift_name, x_ood in ood_sets.items():
        ood_sig = extract_model_signals(model, x_ood, device=device)
        y_bin = np.concatenate([np.zeros(len(x_test_clean)), np.ones(len(x_ood))])

        scores_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "softmax_entropy": (id_sig["softmax_entropy"], ood_sig["softmax_entropy"]),
            "one_minus_msp": (id_sig["one_minus_msp"], ood_sig["one_minus_msp"]),
            "free_energy": (id_sig["free_energy"], ood_sig["free_energy"]),
        }
        if has_u:
            scores_map["ebn_u"] = (id_sig["u_final"], ood_sig["u_final"])
        if has_u and has_c:
            scores_map["ebn_c"] = (id_sig["c_final"], ood_sig["c_final"])
            scores_map["ebn_S"] = (
                id_sig["u_final"] + gamma * id_sig["c_final"],
                ood_sig["u_final"] + gamma * ood_sig["c_final"],
            )

        auroc_entry: Dict[str, float] = {}
        for k, (id_s, ood_s) in scores_map.items():
            full_s = np.concatenate([id_s, ood_s])
            auroc_entry[k] = float(roc_auc_score(y_bin, full_s))
        per_shift[shift_name] = auroc_entry

    avg_auroc = {
        k: float(np.mean([per_shift[sh][k] for sh in per_shift]))
        for k in score_keys
    }
    return {
        "gamma_clean_calibrated": gamma,
        "avg_auroc": avg_auroc,
        "per_shift_auroc": per_shift,
    }


# ============================================================================
# Suite 4B-2: Split Conformal Prediction (Proposition 4 Verification)
# ============================================================================


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    return float(np.quantile(scores, level, method="higher"))


def evaluate_split_conformal(
    model: nn.Module,
    x_cal: Tensor,
    y_cal: Tensor,
    x_eval: Tensor,
    y_eval: Tensor,
    device: torch.device,
    alpha: float = 0.10,
    x_shift: Optional[Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate finite-sample Split Conformal coverage & set size (LAC, APS, and EBN Prop. 4).

    Also evaluates conditional hard-slice (top-20% highest softmax entropy) coverage and
    optional mild covariate-shift (`x_shift`) coverage retention to test adaptive set widening.
    """
    cal_sig = extract_model_signals(model, x_cal, device=device)
    ev_sig = extract_model_signals(model, x_eval, device=device)
    sh_sig = extract_model_signals(model, x_shift, device=device) if x_shift is not None else None
    yc = y_cal.cpu().numpy()
    ye = y_eval.cpu().numpy()
    n_c = len(yc)
    n_e = len(ye)

    # Top-20% hardest clean samples (ranked by softmax entropy) for conditional coverage check
    hard_thresh = float(np.quantile(ev_sig["softmax_entropy"], 0.80))
    hard_mask = ev_sig["softmax_entropy"] >= hard_thresh

    def _summarize_sets(sets_ev: np.ndarray, sets_sh: Optional[np.ndarray], q_val: float) -> Dict[str, float]:
        entry: Dict[str, float] = {
            "coverage": float(sets_ev[np.arange(n_e), ye].mean()),
            "avg_set_size": float(sets_ev.sum(axis=1).mean()),
            "hard_slice_coverage": float(sets_ev[hard_mask, ye[hard_mask]].mean()) if hard_mask.any() else float("nan"),
            "hard_slice_set_size": float(sets_ev[hard_mask].sum(axis=1).mean()) if hard_mask.any() else float("nan"),
            "quantile": q_val,
        }
        if sets_sh is not None:
            entry["shift_coverage"] = float(sets_sh[np.arange(n_e), ye].mean())
            entry["shift_avg_set_size"] = float(sets_sh.sum(axis=1).mean())
        return entry

    results: Dict[str, Dict[str, float]] = {}

    # 1. Standard LAC (Least Ambiguous Classifier): s(x, y) = 1 - pi_y(x)
    s_cal_lac = 1.0 - cal_sig["probs"][np.arange(n_c), yc]
    q_lac = _conformal_quantile(s_cal_lac, alpha)
    sets_lac = (1.0 - ev_sig["probs"]) <= q_lac
    sets_lac_sh = ((1.0 - sh_sig["probs"]) <= q_lac) if sh_sig is not None else None
    results["lac_softmax"] = _summarize_sets(sets_lac, sets_lac_sh, q_lac)

    # 2. APS (Adaptive Prediction Sets, Romano et al., NeurIPS 2020)
    def _aps_scores(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        order = np.argsort(-probs, axis=1)
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cumsum_p = np.cumsum(sorted_p, axis=1)
        inv_scores = np.empty_like(probs)
        rows = np.arange(probs.shape[0])[:, None]
        inv_scores[rows, order] = cumsum_p
        return inv_scores, cumsum_p

    aps_cal_all, _ = _aps_scores(cal_sig["probs"])
    aps_ev_all, _ = _aps_scores(ev_sig["probs"])
    q_aps = _conformal_quantile(aps_cal_all[np.arange(n_c), yc], alpha)
    sets_aps = aps_ev_all <= q_aps
    sets_aps_sh = (_aps_scores(sh_sig["probs"])[0] <= q_aps) if sh_sig is not None else None
    results["aps_softmax"] = _summarize_sets(sets_aps, sets_aps_sh, q_aps)

    # 3. EBN Difficulty-Scaled Nonconformity Score (Proposition 4):
    #    s_ebn(x, y) = (1 - pi_y(x)) / (sigma_0 + kappa * S_norm(x))
    if "u_final" in cal_sig and "c_final" in cal_sig:
        std_u = float(np.std(cal_sig["u_final"]))
        std_c = float(np.std(cal_sig["c_final"]))
        gamma = std_u / max(std_c, 1e-6)
        s_cal_raw = cal_sig["u_final"] + gamma * cal_sig["c_final"]
        s_ev_raw = ev_sig["u_final"] + gamma * ev_sig["c_final"]
        s_scale = float(np.median(s_cal_raw)) + 1e-6
        s_cal_norm = s_cal_raw / s_scale
        s_ev_norm = s_ev_raw / s_scale

        sigma_0, kappa = 0.5, 0.5
        denom_cal = sigma_0 + kappa * s_cal_norm
        denom_ev = sigma_0 + kappa * s_ev_norm

        s_cal_ebn = (1.0 - cal_sig["probs"][np.arange(n_c), yc]) / denom_cal
        q_ebn = _conformal_quantile(s_cal_ebn, alpha)
        sets_ebn = ((1.0 - ev_sig["probs"]) / denom_ev[:, None]) <= q_ebn
        if sh_sig is not None:
            s_sh_norm = (sh_sig["u_final"] + gamma * sh_sig["c_final"]) / s_scale
            denom_sh = sigma_0 + kappa * s_sh_norm
            sets_ebn_sh = ((1.0 - sh_sig["probs"]) / denom_sh[:, None]) <= q_ebn
        else:
            sets_ebn_sh = None
        results["ebn_prop4_scaled"] = _summarize_sets(sets_ebn, sets_ebn_sh, q_ebn)

    return {"target_coverage": 1.0 - alpha, "methods": results}


# ============================================================================
# Suite 4B-3: Anti-Collapse Test-Time Adaptation (TENT vs EATA vs EBN (u, C) Gate)
# ============================================================================


def _collect_norm_params(model: nn.Module) -> List[nn.Parameter]:
    """Collect LayerNorm/GroupNorm affine parameters (standard TENT/SAR adaptation surface)."""
    params: List[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
            for p in mod.parameters():
                p.requires_grad_(True)
                params.append(p)
        else:
            for p in mod.parameters(recurse=False):
                p.requires_grad_(False)
    return params


def _run_online_tta_stream(
    base_model: nn.Module,
    x_stream: Tensor,
    y_stream: Tensor,
    device: torch.device,
    method: str,
    batch_size: int = 32,
    tta_lr: float = 1e-3,
    tau_u: float = float("inf"),
    tau_c: float = float("inf"),
    eata_ent_thresh: float = 0.4 * math.log(10.0),
) -> Dict[str, float]:
    """Execute online episodic/continual TTA on a corrupted stream and measure accuracy & collapse."""
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    has_u = isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE))
    is_ebn = isinstance(model, ExecutiveBiddingNetwork)

    if method == "source_frozen":
        sig = extract_model_signals(model, x_stream, batch_size=max(batch_size, 64), device=device)
        preds = sig["preds"]
        y_np = y_stream.cpu().numpy()
        counts = np.bincount(preds, minlength=10).astype(np.float64)
        p_cls = counts / max(counts.sum(), 1.0)
        cls_ent = float(-np.sum(p_cls[p_cls > 1e-12] * np.log(p_cls[p_cls > 1e-12])) / math.log(10.0))
        return {
            "online_acc": float((preds == y_np).mean()),
            "pred_class_entropy": cls_ent,
            "max_class_frac": float(p_cls.max()),
            "adapt_frac": 0.0,
        }

    norm_params = _collect_norm_params(model)
    opt = torch.optim.Adam(norm_params, lr=tta_lr)

    all_preds: List[np.ndarray] = []
    total_samples = 0
    adapted_samples = 0

    for start in range(0, x_stream.size(0), batch_size):
        xb = x_stream[start : start + batch_size].to(device)
        b = xb.size(0)
        total_samples += b

        opt.zero_grad(set_to_none=True)
        out = model(xb)
        logits = out.get("pred_expected", out["preds"])
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)  # (B,)

        all_preds.append(logits.detach().argmax(dim=-1).cpu().numpy())

        # Determine per-sample adaptation gate
        if method == "tent_ungated":
            gate = torch.ones(b, device=device, dtype=torch.bool)
        elif method == "eata_entropy_gate":
            # EATA (Niu et al., ICML 2022): filter out high output-entropy unreliable samples
            gate = ent.detach() < eata_ent_thresh
        elif method == "ebn_u_gate":
            assert has_u
            gate = out["u_final"].detach() <= tau_u
        elif method == "ebn_uc_gate":
            assert is_ebn
            gate = (out["u_final"].detach() <= tau_u) & (out["c_final"].detach() <= tau_c)
        else:
            raise ValueError(f"Unknown TTA method: {method}")

        n_active = int(gate.sum().item())
        adapted_samples += n_active
        if n_active > 0:
            loss = ent[gate].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(norm_params, max_norm=1.0)
            opt.step()

    preds_all = np.concatenate(all_preds, axis=0)
    y_np = y_stream.cpu().numpy()
    counts = np.bincount(preds_all, minlength=10).astype(np.float64)
    p_cls = counts / max(counts.sum(), 1.0)
    cls_ent = float(-np.sum(p_cls[p_cls > 1e-12] * np.log(p_cls[p_cls > 1e-12])) / math.log(10.0))

    return {
        "online_acc": float((preds_all == y_np).mean()),
        "pred_class_entropy": cls_ent,
        "max_class_frac": float(p_cls.max()),
        "adapt_frac": float(adapted_samples / float(max(total_samples, 1))),
    }


def evaluate_anticollapse_tta(
    model: nn.Module,
    x_val_clean: Tensor,
    x_test_clean: Tensor,
    y_test_clean: Tensor,
    device: torch.device,
    batch_sizes: Sequence[int] = (32, 4, 1),
    tta_lr: float = 1e-2,
    seed: int = 0,
    max_per_segment: int = 150,
    x_mild_override: Optional[Tensor] = None,
    x_severe_override: Optional[Tensor] = None,
    x_spike_override: Optional[Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate online TTA stability under wild mixed-severity + class-imbalanced streams.

    Calibrates (tau_u, tau_c) strictly on CLEAN validation percentiles (90th pct) — ZERO OOD peeking!
    Constructs a challenging wild stream (SAR-style, Niu et al. ICLR 2023):
      - Stratified up to `max_per_segment` samples per segment (15/class -> 900 total across 6 segments)
        for consistent stream horizon across Digits, MNIST, and 10k-sample CIFAR-10,
      - Mixture of mild shifts (adaptable, sev 2) and severe OOD corruptions (sev 5),
      - Ordered in class-correlated blocks (strong temporal label shift that triggers TENT collapse).
    """
    val_sig = extract_model_signals(model, x_val_clean, device=device)
    has_u = "u_final" in val_sig
    has_c = "c_final" in val_sig
    tau_u = float(np.quantile(val_sig["u_final"], 0.90)) if has_u else float("inf")
    tau_c = float(np.quantile(val_sig["c_final"], 0.90)) if has_c else float("inf")

    # Stratified subsample (class-ordered!) so stream horizon is fixed across small & 10k datasets
    y_np_all = y_test_clean.cpu().numpy()
    per_cls = max(1, max_per_segment // 10)
    rng = np.random.default_rng(seed + 707)
    chosen_idx: List[int] = []
    for c in range(10):
        c_idx = np.where(y_np_all == c)[0]
        if len(c_idx) > per_cls:
            c_idx = rng.choice(c_idx, size=per_cls, replace=False)
        chosen_idx.extend(c_idx.tolist())
    order = np.asarray(chosen_idx, dtype=np.int64)  # Already sorted by class 0..9!

    if x_mild_override is not None and x_severe_override is not None and x_spike_override is not None:
        x_mild = x_mild_override.to(x_test_clean.device)[order]
        x_severe = x_severe_override.to(x_test_clean.device)[order]
        x_spike = x_spike_override.to(x_test_clean.device)[order]
    else:
        x_mild = apply_feature_corruptions(x_test_clean[order], "scale_shift", severity=2, seed=seed + 1)
        x_severe = apply_feature_corruptions(x_test_clean[order], "gaussian_noise", severity=5, seed=seed + 2)
        x_spike = apply_feature_corruptions(x_test_clean[order], "impulse_spike", severity=5, seed=seed + 3)
    y_ord = y_test_clean[order]

    # Long-horizon non-stationary wild stream (6 segments; reveals real TENT/EATA collapse vs EBN stability)
    x_stream = torch.cat([x_severe, x_mild, x_spike, x_mild, x_severe, x_mild], dim=0)
    y_stream = torch.cat([y_ord, y_ord, y_ord, y_ord, y_ord, y_ord], dim=0)

    methods = ["source_frozen", "tent_ungated", "eata_entropy_gate"]
    if has_u:
        methods.append("ebn_u_gate")
    if has_u and has_c:
        methods.append("ebn_uc_gate")

    out: Dict[str, Any] = {
        "tau_u_val90": tau_u if has_u else None,
        "tau_c_val90": tau_c if has_c else None,
        "by_batch_size": {},
    }
    for bs in batch_sizes:
        bs_res: Dict[str, Any] = {}
        for m in methods:
            bs_res[m] = _run_online_tta_stream(
                base_model=model,
                x_stream=x_stream,
                y_stream=y_stream,
                device=device,
                method=m,
                batch_size=int(bs),
                tta_lr=tta_lr,
                tau_u=tau_u,
                tau_c=tau_c,
            )
        out["by_batch_size"][str(bs)] = bs_res

    return out

"""Phase 5 Vision & Metacognitive Reliability Runner (Suites 2B & 4).

Executes cleanly on BOTH local CPU (offline `digits` 10-class benchmark for instant
falsification & verification) AND Google Colab GPU (`split_mnist` and cached frozen
ResNet-18 `split_cifar10` / CIFAR-10-C corruptions, 5 seeds, with auto-cleanup).

Suite 2B (Replay-Free Continual Vision, 5 binary tasks):
  Compares V5_EBN_Full, V5_no_conflict, V4_no_film, V3_exec_only, V2_multi_agent
  against iso-parameter V0_Static_ResMLP, EWC_ResMLP, LwF_ResMLP, MoE_TopK,
  Looped_MoE (LoopMoE 2026), V1_Blind_Looped, PonderNet, and RIMs on BOTH Task-IL
  and Class-IL accuracy, forgetting (BWT), NMI, FLOPs, and latency.

Suite 4 (Metacognitive Reliability on Jointly-Trained Vision Models):
  - 4A: Specialist Knockout (1 & 2 specialists, random & worst-case) vs MoE & Looped_MoE
  - 4B-1: OOD / Corruption Detection AUROC (u, C, S=u+gamma*C vs Entropy, MSP, Free Energy)
  - 4B-2: Split Conformal Prediction (LAC, APS, EBN Prop. 4 difficulty-scaled)
  - 4B-3: Anti-Collapse TTA under wild micro-batch shifts (bs=32, 4, 1) vs TENT & EATA-style filter
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ebn import (  # noqa: E402
    EBNCompositeLoss,
    EBNConfig,
    ExecutiveBiddingNetwork,
    LoopedTopKMoE,
    OpenLoopAEMoE,
    PonderNetBaseline,
    StaticResMLP,
    TopKMoE,
    amortized_em_energy_loss,
    build_iso_param_suite,
    cosine_anneal_schedule,
    count_exact_flops,
    count_parameters,
    get_device,
    linear_anneal_schedule,
    load_balancing_loss,
    load_json,
    ponder_kl_divergence,
    profile_latency_ms,
    save_json,
    set_seed,
)
from run_gate1_sanity import ZeroGradPreservingAdam, compute_specialization_metrics  # noqa: E402
from tasks.continual_cls import (  # noqa: E402
    NUM_TASKS_CLS,
    ContinualClsBundle,
    LwFRegularizer,
    OnlineEWCRegularizer,
    compute_cl_accuracy_metrics,
    load_digits_continual_bundle,
    load_split_cifar10_bundle,
    load_split_mnist_bundle,
)
from tasks.robustness_tta import (  # noqa: E402
    CORRUPTION_TYPES,
    apply_feature_corruptions,
    evaluate_anticollapse_tta,
    evaluate_knockout_robustness,
    evaluate_ood_detection,
    evaluate_split_conformal,
)


def load_vision_bundle(
    dataset: str,
    cache_dir: Path,
    seed: int,
    device: torch.device,
    cleanup_raw: bool = True,
) -> ContinualClsBundle:
    if dataset == "digits":
        return load_digits_continual_bundle(seed=seed)
    if dataset == "split_mnist":
        return load_split_mnist_bundle(data_dir=cache_dir, seed=seed, cleanup_raw=cleanup_raw)
    if dataset == "split_cifar10":
        return load_split_cifar10_bundle(
            cache_dir=cache_dir, backbone="resnet18", seed=seed, device=device, cleanup_raw=cleanup_raw
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def _masked_task_ce(logits: Tensor, targets: Tensor, classes: Tuple[int, int]) -> Tensor:
    """Per-sample cross-entropy over the active binary classes `(c0, c1)`."""
    c0, c1 = classes
    sub_logits = torch.stack([logits[:, c0], logits[:, c1]], dim=-1)
    sub_y = (targets == c1).long()
    return F.cross_entropy(sub_logits, sub_y, reduction="none")


def _compute_cls_loss(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    targets: Tensor,
    ebn_loss_fn: EBNCompositeLoss,
    beta_balance: float,
    beta_ponder: float,
    task_classes: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Unified classification loss supporting both full 10-way CE and task-masked binary CE."""
    def _ce_fn(preds: Tensor, y: Tensor) -> Tensor:
        if task_classes is not None:
            return _masked_task_ce(preds, y, task_classes)
        return F.cross_entropy(preds, y.long(), reduction="none")

    if isinstance(model, ExecutiveBiddingNetwork):
        step_preds = outputs["step_preds"]
        p_halt = outputs["p_halt"]
        sl = torch.stack([_ce_fn(step_preds[:, t], targets) for t in range(step_preds.size(1))], dim=1)
        l_task = (p_halt * sl).sum(dim=1).mean()
        l_ponder = ponder_kl_divergence(p_halt, ebn_loss_fn.lambda_prior) if (beta_ponder > 0 and p_halt.size(1) > 1) else l_task.new_zeros(())
        l_energy = amortized_em_energy_loss(outputs["energies"], outputs["weights"]) if ebn_loss_fn.beta_energy > 0 else l_task.new_zeros(())
        l_bal = load_balancing_loss(outputs["weights"], outputs.get("arb_logits")) if beta_balance > 0 else l_task.new_zeros(())
        return l_task + beta_ponder * l_ponder + ebn_loss_fn.beta_energy * l_energy + beta_balance * l_bal

    if isinstance(model, PonderNetBaseline):
        step_preds = outputs["step_preds"]
        p_halt = outputs["p_halt"]
        sl = torch.stack([_ce_fn(step_preds[:, t], targets) for t in range(step_preds.size(1))], dim=1)
        l_task = (p_halt * sl).sum(dim=1).mean()
        l_ponder = ponder_kl_divergence(p_halt, model.lambda_prior) if p_halt.size(1) > 1 else l_task.new_zeros(())
        return l_task + beta_ponder * l_ponder

    if isinstance(model, OpenLoopAEMoE):
        l_task = _ce_fn(outputs["preds"], targets).mean()
        l_e = amortized_em_energy_loss(outputs["energies"], outputs["weights"]) if ebn_loss_fn.beta_energy > 0 else l_task.new_zeros(())
        l_b = load_balancing_loss(outputs["weights"], outputs.get("arb_logits")) if beta_balance > 0 else l_task.new_zeros(())
        return l_task + ebn_loss_fn.beta_energy * l_e + beta_balance * l_b

    l_task = _ce_fn(outputs["preds"], targets).mean()
    if isinstance(model, (TopKMoE, LoopedTopKMoE)) and beta_balance > 0.0 and "aux_balance_loss" in outputs:
        return l_task + beta_balance * outputs["aux_balance_loss"]
    return l_task


# ============================================================================
# Suite 2B: Replay-Free Continual Vision Classification
# ============================================================================


def build_suite2b_models(
    input_dim: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, nn.Module], int]:
    cfg = EBNConfig(
        input_dim=input_dim,
        output_dim=10,
        d_model=args.d_model,
        num_specialists=args.num_specialists,
        bottleneck_dim=args.bottleneck_dim,
        max_steps=args.max_steps_2b,
        tau_bid=args.tau_2b,
        alpha_arb=args.alpha_arb_2b,
        lambda_prior=args.lambda_prior_2b,
        bounded_arb=True,
        vigilance_energy=args.vigilance_2b if args.vigilance_2b > 0 else None,
        maturity_scale=args.maturity_scale_2b,
    )
    models = build_iso_param_suite(cfg, include_transformer=False, include_kan=False)
    target = count_parameters(models["V5_EBN_Full"])
    # Add exact iso-parameter Online EWC and LwF baselines (cloned architecture from V0_Static_ResMLP)
    models["EWC_ResMLP"] = copy.deepcopy(models["V0_Static_ResMLP"])
    models["LwF_ResMLP"] = copy.deepcopy(models["V0_Static_ResMLP"])
    return models, target


def run_suite2b_seed(
    model_name: str,
    model: nn.Module,
    target_params: int,
    bundle: ContinualClsBundle,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()
    model = model.to(device)
    params = count_parameters(model, trainable_only=False)
    param_diff_pct = (params - target_params) / float(target_params) * 100.0
    assert abs(param_diff_pct) <= 5.0 + 1e-6, f"{model_name} violated ±5% parity: {param_diff_pct:.2f}%"

    # Optional frozen input encoder (Proposition 1 frozen-front-end regime applied identically to all models)
    if args.freeze_encoder_2b:
        for attr in ("encoder", "in_proj"):
            if hasattr(model, attr):
                for p in getattr(model, attr).parameters():
                    p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = ZeroGradPreservingAdam(trainable_params, lr=args.lr_2b)

    ebn_loss_fn = EBNCompositeLoss(
        task_type="ce",
        lambda_prior=args.lambda_prior_2b,
        beta_ponder=args.beta_ponder_2b,
        beta_energy=args.beta_energy_2b,
        beta_balance=0.0,
    )

    ewc = OnlineEWCRegularizer(lambda_ewc=args.ewc_lambda) if model_name == "EWC_ResMLP" else None
    lwf = LwFRegularizer(lambda_lwf=args.lwf_lambda, temperature=2.0) if model_name == "LwF_ResMLP" else None

    til_mat = np.zeros((NUM_TASKS_CLS, NUM_TASKS_CLS), dtype=np.float64)
    cil_mat = np.zeros((NUM_TASKS_CLS, NUM_TASKS_CLS), dtype=np.float64)

    rng = np.random.default_rng(seed + 2026)
    seen_classes: List[int] = []

    for task_idx, task in enumerate(bundle.tasks):
        x_tr = task.x_train.to(device)
        y_tr = task.y_train.to(device)
        n_tr = x_tr.size(0)
        for c in task.classes:
            if c not in seen_classes:
                seen_classes.append(c)

        for _epoch in range(args.epochs_2b):
            model.train()
            perm = torch.from_numpy(rng.permutation(n_tr)).long().to(device)
            for start in range(0, n_tr, args.batch_size_2b):
                idx = perm[start : start + args.batch_size_2b]
                xb = x_tr[idx]
                yb = y_tr[idx]

                optimizer.zero_grad(set_to_none=True)
                out = model(xb)
                loss = _compute_cls_loss(
                    model,
                    out,
                    yb,
                    ebn_loss_fn=ebn_loss_fn,
                    beta_balance=0.0,
                    beta_ponder=args.beta_ponder_2b,
                    task_classes=task.classes if args.masked_head_loss_2b else None,
                )
                if ewc is not None:
                    loss = loss + ewc.penalty(model)
                if lwf is not None:
                    logits_cur = out.get("pred_expected", out["preds"])
                    loss = loss + lwf.penalty(logits_cur, xb)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                optimizer.step()

        # Consolidate EWC / snapshot LwF at task boundary (oracle advantage for baselines)
        if ewc is not None:
            ewc.consolidate(
                model,
                task.x_train,
                task.y_train,
                device=device,
                task_classes=task.classes if args.masked_head_loss_2b else None,
            )
        if lwf is not None:
            lwf.snapshot(model, task.classes)

        # Evaluate TIL (masked 2-way) and CIL (full seen-class argmax, no task ID!)
        model.eval()
        seen_idx = torch.tensor(seen_classes, device=device, dtype=torch.long)
        with torch.no_grad():
            for seen_i in range(task_idx + 1):
                te = bundle.tasks[seen_i]
                xe = te.x_test.to(device)
                ye = te.y_test.to(device)
                out_e = model(xe)
                logits_e = out_e.get("pred_expected", out_e["preds"])

                # Task-IL (2-way over task's pair)
                c0, c1 = te.classes
                pair_logits = torch.stack([logits_e[:, c0], logits_e[:, c1]], dim=-1)
                til_pred = torch.where(pair_logits.argmax(dim=-1) == 0, c0, c1)
                til_mat[task_idx, seen_i] = float((til_pred == ye).float().mean().item())

                # Class-IL (all seen classes so far, zero task ID!)
                cil_sub = logits_e[:, seen_idx]
                cil_pred = seen_idx[cil_sub.argmax(dim=-1)]
                cil_mat[task_idx, seen_i] = float((cil_pred == ye).float().mean().item())

    # Unsupervised task-to-specialist alignment across all 5 tasks
    spec_metrics = None
    model.eval()
    with torch.no_grad():
        all_labels, all_weights = [], []
        for te in bundle.tasks:
            out_e = model(te.x_test.to(device))
            if "weights" in out_e and out_e["weights"] is not None:
                w = out_e["weights"]
                p_h = out_e["p_halt"]
                w_s = (p_h.unsqueeze(-1) * w).sum(dim=1) if p_h.size(1) == w.size(1) else w.mean(dim=1)
                all_weights.append(w_s.cpu().numpy())
                all_labels.append(np.full(te.x_test.size(0), te.task_id, dtype=np.int64))
        if all_weights:
            spec_metrics = compute_specialization_metrics(
                np.concatenate(all_labels, axis=0),
                np.concatenate(all_weights, axis=0),
                num_classes=NUM_TASKS_CLS,
            )

    sample_x = bundle.tasks[0].x_test[:16].to(device)
    fl = count_exact_flops(model, sample_x)
    lat = profile_latency_ms(model, sample_x, warmup=5, repeats=20)
    elapsed_s = time.perf_counter() - t0

    return {
        "suite": f"suite_2b_{bundle.dataset_name}",
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "freeze_encoder_2b": args.freeze_encoder_2b,
        "masked_head_loss_2b": args.masked_head_loss_2b,
        "params": params,
        "param_diff_pct": round(param_diff_pct, 4),
        "flops_per_sample": fl["flops_per_sample"],
        "latency_ms_per_sample": lat["sample_latency_ms_mean"],
        "train_wall_time_s": round(elapsed_s, 2),
        "til": compute_cl_accuracy_metrics(til_mat),
        "cil": compute_cl_accuracy_metrics(cil_mat),
        "til_matrix": np.round(til_mat, 4).tolist(),
        "cil_matrix": np.round(cil_mat, 4).tolist(),
        "specialization": spec_metrics,
    }


# ============================================================================
# Suite 4: Joint Training -> Knockout (4A) + OOD + Conformal + Anti-Collapse TTA (4B)
# ============================================================================


def build_suite4_models(input_dim: int, args: argparse.Namespace) -> Tuple[Dict[str, nn.Module], int]:
    cfg = EBNConfig(
        input_dim=input_dim,
        output_dim=10,
        d_model=args.d_model,
        num_specialists=args.num_specialists,
        bottleneck_dim=args.bottleneck_dim,
        max_steps=args.max_steps_4,
        tau_bid=args.tau_start_4,
        alpha_arb=args.alpha_arb_4,
        lambda_prior=args.lambda_prior_4,
        bid_noise_std=0.1,
        bounded_arb=True,
        vigilance_energy=args.vigilance_4 if args.vigilance_4 > 0 else None,
        maturity_scale=30.0,
    )
    models = build_iso_param_suite(cfg, include_transformer=False, include_kan=False)
    target = count_parameters(models["V5_EBN_Full"])
    return models, target


def run_suite4_seed(
    model_name: str,
    model: nn.Module,
    target_params: int,
    bundle: ContinualClsBundle,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()
    model = model.to(device)
    params = count_parameters(model)
    param_diff_pct = (params - target_params) / float(target_params) * 100.0
    assert abs(param_diff_pct) <= 5.0 + 1e-6, f"{model_name} violated ±5% parity: {param_diff_pct:.2f}%"

    # Joint 10-class training pool from all 5 tasks
    x_tr = torch.cat([t.x_train for t in bundle.tasks], dim=0).to(device)
    y_tr = torch.cat([t.y_train for t in bundle.tasks], dim=0).to(device)
    x_val = bundle.x_val_clean.to(device)
    y_val = bundle.y_val_clean.to(device)
    x_te = bundle.x_test_all.to(device)
    y_te = bundle.y_test_all.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_4, eta_min=args.lr_4 * 0.05)

    ebn_loss_fn = EBNCompositeLoss(
        task_type="ce",
        lambda_prior=args.lambda_prior_4,
        beta_ponder=args.beta_ponder_4,
        beta_energy=args.beta_energy_4,
        beta_balance=args.beta_balance_start_4,
    )

    n_tr = x_tr.size(0)
    rng = np.random.default_rng(seed + 4040)
    best_val_acc = -1.0
    best_state: Optional[Dict[str, Tensor]] = None
    best_tau = args.tau_end_4
    ckpt_start = int(args.epochs_4 * 0.70)

    for epoch in range(args.epochs_4):
        model.train()
        tau_now = cosine_anneal_schedule(epoch, args.epochs_4, args.tau_start_4, args.tau_end_4)
        noise_now = linear_anneal_schedule(epoch, max(1, args.epochs_4 // 2), 0.1, 0.0) if epoch < args.epochs_4 // 2 else 0.0
        bb_now = cosine_anneal_schedule(epoch, args.epochs_4, args.beta_balance_start_4, 0.0, warmup_frac=0.3)
        if isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE)):
            model.tau_bid = tau_now
            model.bid_noise_std = noise_now

        perm = torch.from_numpy(rng.permutation(n_tr)).long().to(device)
        for start in range(0, n_tr, args.batch_size_4):
            idx = perm[start : start + args.batch_size_4]
            optimizer.zero_grad(set_to_none=True)
            out = model(x_tr[idx])
            loss = _compute_cls_loss(
                model,
                out,
                y_tr[idx],
                ebn_loss_fn=ebn_loss_fn,
                beta_balance=bb_now,
                beta_ponder=args.beta_ponder_4,
                task_classes=None,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        if (epoch >= ckpt_start and (epoch + 1) % 2 == 0) or epoch == args.epochs_4 - 1:
            model.eval()
            with torch.no_grad():
                out_v = model(x_val)
                logits_v = out_v.get("pred_expected", out_v["preds"])
                val_acc = float((logits_v.argmax(dim=-1) == y_val).float().mean().item())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_tau = tau_now
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    if isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE)):
        model.tau_bid = best_tau
        model.bid_noise_std = 0.0

    # --- 4A: Specialist Knockout Self-Healing ---
    knockout_res = evaluate_knockout_robustness(model, x_te, y_te, device=device, knockout_counts=(1, 2))

    # --- 4B-1: OOD / Corruption Shift Detection AUROC ---
    if bundle.ood_corruptions:
        # Authentic image-level CIFAR-10-C corruptions extracted through frozen ResNet-18
        ood_sets: Dict[str, Tensor] = {
            k: v.to(device) for k, v in bundle.ood_corruptions.items() if not k.endswith("_sev2")
        }
        x_mild_img = bundle.ood_corruptions.get("contrast_fog_sev2", None)
        x_severe_img = bundle.ood_corruptions.get("gaussian_noise_sev5", None)
        x_spike_img = bundle.ood_corruptions.get("impulse_noise_sev5", None)
    else:
        ood_sets = {}
        for cname in CORRUPTION_TYPES:
            ood_sets[f"{cname}_sev3"] = apply_feature_corruptions(x_te, cname, severity=3, seed=seed)
            ood_sets[f"{cname}_sev5"] = apply_feature_corruptions(x_te, cname, severity=5, seed=seed)
        x_mild_img, x_severe_img, x_spike_img = None, None, None
    ood_res = evaluate_ood_detection(model, x_val, x_te, ood_sets, device=device)

    # --- 4B-2: Split Conformal Prediction (Proposition 4: Clean ID + Mixed-Shift Hard-Slice) ---
    x_shift_eval = x_mild_img.to(device) if x_mild_img is not None else apply_feature_corruptions(
        x_te, "scale_shift", severity=2, seed=seed + 77
    )
    conformal_res = evaluate_split_conformal(
        model, x_val, y_val, x_te, y_te, device=device, alpha=0.10, x_shift=x_shift_eval
    )

    # --- 4B-3: Anti-Collapse TTA under Wild Micro-Batch Shift (bs = 32, 4, 1) ---
    tta_res = evaluate_anticollapse_tta(
        model,
        x_val_clean=x_val,
        x_test_clean=x_te,
        y_test_clean=y_te,
        device=device,
        batch_sizes=(32, 4, 1),
        tta_lr=args.tta_lr,
        seed=seed,
        x_mild_override=x_mild_img,
        x_severe_override=x_severe_img,
        x_spike_override=x_spike_img,
    )

    sample_x = x_te[:16]
    is_adaptive = isinstance(model, (ExecutiveBiddingNetwork, PonderNetBaseline))
    fl = count_exact_flops(model, sample_x, early_exit=True) if is_adaptive else count_exact_flops(model, sample_x)
    lat = profile_latency_ms(model, sample_x, warmup=5, repeats=20)
    elapsed_s = time.perf_counter() - t0

    return {
        "suite": f"suite_4_{bundle.dataset_name}",
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "params": params,
        "param_diff_pct": round(param_diff_pct, 4),
        "flops_per_sample": fl["flops_per_sample"],
        "latency_ms_per_sample": lat["sample_latency_ms_mean"],
        "best_val_acc": best_val_acc,
        "train_wall_time_s": round(elapsed_s, 2),
        "knockout": knockout_res,
        "ood": ood_res,
        "conformal": conformal_res,
        "tta": tta_res,
    }


def _ms(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0))}


def summarize_suite2b(results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for m, runs in results.items():
        if not runs:
            continue
        sp = [r["specialization"] for r in runs if r["specialization"] is not None]
        entry: Dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "flops_per_sample": runs[0]["flops_per_sample"],
            "latency_ms": _ms([r["latency_ms_per_sample"] for r in runs]),
            "til_acc": _ms([r["til"]["final_avg_acc"] for r in runs]),
            "til_bwt": _ms([r["til"]["bwt_acc"] for r in runs]),
            "cil_acc": _ms([r["cil"]["final_avg_acc"] for r in runs]),
            "cil_bwt": _ms([r["cil"]["bwt_acc"] for r in runs]),
        }
        if sp:
            entry["usage_entropy"] = _ms([s["usage_entropy"] for s in sp])
            entry["nmi_hard"] = _ms([s["nmi_hard"] for s in sp])
            entry["purity_hard"] = _ms([s["purity_hard"] for s in sp])
        summary[m] = entry
    return summary


def print_suite2b_table(summary: Dict[str, Any], dataset: str) -> None:
    print(f"\n================ SUITE 2B SUMMARY ({dataset}, Replay-Free CL) ================")
    header = (
        f"{'Model':18s} | {'Params':>7s} | {'TIL Acc ↑':>9s} | {'TIL BWT ↑':>9s} | "
        f"{'CIL Acc ↑':>9s} | {'CIL BWT ↑':>9s} | {'Ent':>5s} | {'NMI':>5s} | {'FLOPs':>9s}"
    )
    print(header)
    print("-" * len(header))
    for m, s in summary.items():
        ent = f"{s['usage_entropy']['mean']:.3f}" if "usage_entropy" in s else "  -  "
        nmi = f"{s['nmi_hard']['mean']:.3f}" if "nmi_hard" in s else "  -  "
        print(
            f"{m:18s} | {s['params']:7,d} | {s['til_acc']['mean']*100:8.2f}% | "
            f"{s['til_bwt']['mean']*100:+8.2f}% | {s['cil_acc']['mean']*100:8.2f}% | "
            f"{s['cil_bwt']['mean']*100:+8.2f}% | {ent:>5s} | {nmi:>5s} | {s['flops_per_sample']:9,.0f}"
        )


def print_suite4_summary(results: Dict[str, List[Dict[str, Any]]], dataset: str) -> None:
    print(f"\n================ SUITE 4 SUMMARY ({dataset}: Knockout / OOD / Conformal / TTA) ================")
    for m, runs in results.items():
        clean_acc = np.mean([r["knockout"]["clean_acc"] for r in runs]) * 100
        ko1 = np.mean([r["knockout"].get("ko1_worst_drop", float("nan")) for r in runs]) * 100
        ko2 = np.mean([r["knockout"].get("ko2_worst_drop", float("nan")) for r in runs]) * 100
        au_ent = np.mean([r["ood"]["avg_auroc"]["softmax_entropy"] for r in runs])
        au_fe = np.mean([r["ood"]["avg_auroc"]["free_energy"] for r in runs])
        au_u = np.mean([r["ood"]["avg_auroc"].get("ebn_u", float("nan")) for r in runs])
        au_c = np.mean([r["ood"]["avg_auroc"].get("ebn_c", float("nan")) for r in runs])
        au_s = np.mean([r["ood"]["avg_auroc"].get("ebn_S", float("nan")) for r in runs])
        print(
            f"  [{m:16s}] Clean={clean_acc:5.2f}% | KO1_wDrop={ko1:5.2f}% KO2_wDrop={ko2:5.2f}% | "
            f"OOD AUROC: Ent={au_ent:.3f} FE={au_fe:.3f} | u={au_u:.3f} C={au_c:.3f} S={au_s:.3f}"
        )
        # Conformal
        cf = runs[0]["conformal"]["methods"]
        cf_str = " | ".join(
            f"{k}: cov={np.mean([r['conformal']['methods'][k]['coverage'] for r in runs]):.3f} "
            f"sz={np.mean([r['conformal']['methods'][k]['avg_set_size'] for r in runs]):.2f} "
            f"(shCov={np.mean([r['conformal']['methods'][k].get('shift_coverage', float('nan')) for r in runs]):.3f})"
            for k in cf
        )
        print(f"     Conformal -> {cf_str}")
        # TTA at bs=32 and bs=1
        for bs in ("32", "4", "1"):
            if bs in runs[0]["tta"]["by_batch_size"]:
                t_methods = runs[0]["tta"]["by_batch_size"][bs]
                t_str = " | ".join(
                    f"{tm}: acc={np.mean([r['tta']['by_batch_size'][bs][tm]['online_acc'] for r in runs])*100:4.1f}% "
                    f"(maxC={np.mean([r['tta']['by_batch_size'][bs][tm]['max_class_frac'] for r in runs]):.2f})"
                    for tm in t_methods
                )
                print(f"     TTA(bs={bs:>2s}) -> {t_str}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 5 Vision & Reliability Runner (Suites 2B & 4)")
    p.add_argument("--suite", choices=["all", "2b", "4"], default="all")
    p.add_argument("--dataset", choices=["digits", "split_mnist", "split_cifar10"], default="digits")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--models-2b", type=str, nargs="*", default=None)
    p.add_argument("--models-4", type=str, nargs="*", default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--cache-dir", type=str, default=str(REPO_ROOT / "results" / "cached_features"))
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "phase5"))
    p.add_argument("--resume", action="store_true")

    # Shared EBN width
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-specialists", type=int, default=6)
    p.add_argument("--bottleneck-dim", type=int, default=4)

    # Suite 2B continual settings
    p.add_argument("--freeze-encoder-2b", action="store_true", default=False)
    p.add_argument("--masked-head-loss-2b", dest="masked_head_loss_2b", action="store_true", default=True)
    p.add_argument("--full-head-loss-2b", dest="masked_head_loss_2b", action="store_false")
    p.add_argument("--max-steps-2b", type=int, default=4)
    p.add_argument("--tau-2b", type=float, default=0.05)
    p.add_argument("--alpha-arb-2b", type=float, default=0.15)
    p.add_argument("--vigilance-2b", type=float, default=0.25)
    p.add_argument("--maturity-scale-2b", type=float, default=25.0)
    p.add_argument("--lambda-prior-2b", type=float, default=0.35)
    p.add_argument("--beta-ponder-2b", type=float, default=0.01)
    p.add_argument("--beta-energy-2b", type=float, default=2.0)
    p.add_argument("--batch-size-2b", type=int, default=64)
    p.add_argument("--lr-2b", type=float, default=2.0e-3)
    p.add_argument("--epochs-2b", type=int, default=25)
    p.add_argument("--ewc-lambda", type=float, default=200.0)
    p.add_argument("--lwf-lambda", type=float, default=1.5)

    # Suite 4 settings
    p.add_argument("--max-steps-4", type=int, default=5)
    p.add_argument("--tau-start-4", type=float, default=0.8)
    p.add_argument("--tau-end-4", type=float, default=0.05)
    p.add_argument("--alpha-arb-4", type=float, default=0.5)
    p.add_argument("--vigilance-4", type=float, default=0.15)
    p.add_argument("--lambda-prior-4", type=float, default=0.35)
    p.add_argument("--beta-ponder-4", type=float, default=0.01)
    p.add_argument("--beta-energy-4", type=float, default=1.0)
    p.add_argument("--beta-balance-start-4", type=float, default=0.15)
    p.add_argument("--batch-size-4", type=int, default=64)
    p.add_argument("--lr-4", type=float, default=2.0e-3)
    p.add_argument("--epochs-4", type=int, default=35)
    p.add_argument("--tta-lr", type=float, default=1.0e-2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_root = Path(args.output_dir) / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    print(f"[Phase 5 Vision] Dataset: {args.dataset} | Device: {device} | Seeds: {args.seeds}")

    if args.suite in ("all", "2b"):
        res_2b: Dict[str, List[Dict[str, Any]]] = {}
        for seed in args.seeds:
            bundle = load_vision_bundle(args.dataset, cache_dir, seed=seed, device=device)
            set_seed(seed)
            models, target = build_suite2b_models(bundle.input_dim, args)
            selected = args.models_2b if args.models_2b else list(models.keys())
            for m_name in selected:
                save_path = out_root / "suite_2b" / f"{m_name}_seed{seed}.json"
                if args.resume and save_path.exists():
                    print(f"  [2B] Loading cached {save_path.name}")
                    r = load_json(save_path)
                else:
                    print(f"  [2B] Training {m_name} (seed={seed})...", flush=True)
                    r = run_suite2b_seed(m_name, models[m_name], target, bundle, seed, args, device)
                    save_json(r, save_path)
                    print(
                        f"       done in {r['train_wall_time_s']:.1f}s | "
                        f"TIL={r['til']['final_avg_acc']*100:.2f}% (BWT={r['til']['bwt_acc']*100:+.2f}%) | "
                        f"CIL={r['cil']['final_avg_acc']*100:.2f}%",
                        flush=True,
                    )
                res_2b.setdefault(m_name, []).append(r)

        summary_2b = summarize_suite2b(res_2b)
        save_json({"args": vars(args), "summary": summary_2b}, out_root / "suite_2b_summary.json")
        print_suite2b_table(summary_2b, args.dataset)

    if args.suite in ("all", "4"):
        res_4: Dict[str, List[Dict[str, Any]]] = {}
        for seed in args.seeds:
            bundle = load_vision_bundle(args.dataset, cache_dir, seed=seed, device=device)
            set_seed(seed)
            models, target = build_suite4_models(bundle.input_dim, args)
            default_4 = [
                "V5_EBN_Full", "V5_no_conflict", "V4_no_film", "V2_multi_agent",
                "V0_Static_ResMLP", "MoE_TopK", "OpenLoop_AE_MoE", "Looped_MoE", "TRM_Recursive",
            ]
            selected = args.models_4 if args.models_4 else default_4
            for m_name in selected:
                save_path = out_root / "suite_4" / f"{m_name}_seed{seed}.json"
                if args.resume and save_path.exists():
                    print(f"  [4] Loading cached {save_path.name}")
                    r = load_json(save_path)
                else:
                    print(f"  [4] Training & evaluating {m_name} (seed={seed})...", flush=True)
                    r = run_suite4_seed(m_name, models[m_name], target, bundle, seed, args, device)
                    save_json(r, save_path)
                    print(
                        f"      done in {r['train_wall_time_s']:.1f}s | "
                        f"Clean={r['knockout']['clean_acc']*100:.2f}% | "
                        f"OOD_S={r['ood']['avg_auroc'].get('ebn_S', r['ood']['avg_auroc']['softmax_entropy']):.3f}",
                        flush=True,
                    )
                res_4.setdefault(m_name, []).append(r)

        save_json({"args": vars(args), "results_summary": {m: len(v) for m, v in res_4.items()}}, out_root / "suite_4_index.json")
        print_suite4_summary(res_4, args.dataset)


if __name__ == "__main__":
    main()

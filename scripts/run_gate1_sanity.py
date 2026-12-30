"""Phase 4 (Gate 1) Fast Falsification & Diagnostics Runner.

Evaluates Executive-Bidding Networks (V5) alongside iso-parameter (±5%) ablations
and baselines on:
  - Suite 1A: Sequence-Length-Agnostic Modular Operator Composition
              (L_train in {1, 2, 3} -> L_test in {4, 5, 6, 8})
  - Suite 2A: 1D Sequential Multi-Peak Continual Regression (5 tasks, zero replay)

Designed for seamless execution on both local CPU (fast diagnostic iteration) and
Google Colab GPU (multi-seed sweeps) with resumable per-seed JSON saving.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import normalized_mutual_info_score
from torch import Tensor

# Ensure `src/` is importable regardless of working directory (local Windows or Colab Linux)
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ebn import (  # noqa: E402
    EBNCompositeLoss,
    EBNConfig,
    ExecutiveBiddingNetwork,
    LoopedTopKMoE,
    PonderNetBaseline,
    TopKMoE,
    build_iso_param_suite,
    cosine_anneal_schedule,
    count_exact_flops,
    count_parameters,
    get_device,
    linear_anneal_schedule,
    load_json,
    normalized_usage_entropy,
    ponder_kl_divergence,
    profile_latency_ms,
    save_json,
    set_seed,
)
from tasks import (  # noqa: E402
    NUM_OPERATORS,
    NUM_TASKS_1D,
    STATE_DIM,
    STEP_INPUT_DIM,
    build_continual_1d_datasets,
    build_modular_comp_datasets,
    compute_continual_metrics,
    iter_length_grouped_batches,
    rbf_grid_encode_1d,
)


# ============================================================================
# Task-Boundary-Free Exact-Zero-Grad-Preserving Adam Optimizer (Prop. 1 Safe)
# ============================================================================


class ZeroGradPreservingAdam(torch.optim.Optimizer):
    """Adam optimizer that leaves parameter coordinates with exact `grad == 0` untouched.

    Preserves Proposition 1 exact zero-gradient isolation to machine precision without
    requiring any task-boundary oracle (applied identically to EBN and ALL baselines:
    MLP, MoE, BlindLooped, PonderNet, RIMs, and B-Spline KAN).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                nonzero = grad != 0
                if not bool(nonzero.any()):
                    # Exact zero gradient on entire tensor -> zero state or param update!
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros_like(p, dtype=torch.int64)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                step_t = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                if bool(nonzero.all()):
                    step_t.add_(1)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_t.to(p.dtype)
                    bc2 = 1.0 - beta2 ** step_t.to(p.dtype)
                    denom = (exp_avg_sq.sqrt() / bc2.sqrt()).add_(eps)
                    p.addcdiv_(exp_avg / bc1, denom, value=-lr)
                else:
                    # Elementwise lazy update: zero-grad coordinates are bit-for-bit frozen
                    g_nz = grad[nonzero]
                    s_nz = step_t[nonzero] + 1
                    m_nz = exp_avg[nonzero] * beta1 + g_nz * (1.0 - beta1)
                    v_nz = exp_avg_sq[nonzero] * beta2 + g_nz * g_nz * (1.0 - beta2)
                    step_t[nonzero] = s_nz
                    exp_avg[nonzero] = m_nz
                    exp_avg_sq[nonzero] = v_nz
                    s_f = s_nz.to(p.dtype)
                    bc1 = 1.0 - beta1 ** s_f
                    bc2 = 1.0 - beta2 ** s_f
                    step_val = (m_nz / bc1) / ((v_nz.sqrt() / bc2.sqrt()) + eps)
                    p[nonzero] -= lr * step_val

        return loss


# ============================================================================
# Unsupervised Specialization Metrics (NMI, Soft-NMI, Purity, Routing Matrix)
# ============================================================================


def compute_specialization_metrics(
    labels: np.ndarray,
    weights: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    """Compute unsupervised alignment between ground-truth labels (ops/regions) and specialists.

    Args:
        labels: 1D integer array of shape (N,) with values in 0..num_classes-1.
        weights: 2D float array of shape (N, K) summing to 1 along axis 1.
        num_classes: Number of ground-truth operators or task regions.
    """
    n, k_num = weights.shape
    winners = np.argmax(weights, axis=1)

    nmi_hard = float(normalized_mutual_info_score(labels, winners, average_method="arithmetic"))

    # Routing matrix: row c = mean specialist weight vector given ground-truth label c
    routing_mat = np.zeros((num_classes, k_num), dtype=np.float64)
    joint = np.zeros((num_classes, k_num), dtype=np.float64)
    for c in range(num_classes):
        mask = labels == c
        if np.any(mask):
            routing_mat[c] = weights[mask].mean(axis=0)
            joint[c] = weights[mask].sum(axis=0) / float(max(n, 1))

    # Soft NMI from joint probability table P(label=c, specialist=k)
    p_c = joint.sum(axis=1, keepdims=True)
    p_k = joint.sum(axis=0, keepdims=True)
    eps = 1e-12
    mi = 0.0
    for c in range(num_classes):
        for k in range(k_num):
            if joint[c, k] > eps:
                mi += joint[c, k] * math.log(joint[c, k] / (p_c[c, 0] * p_k[0, k] + eps))
    h_c = float(-np.sum(p_c[p_c > eps] * np.log(p_c[p_c > eps])))
    h_k = float(-np.sum(p_k[p_k > eps] * np.log(p_k[p_k > eps])))
    nmi_soft = float(2.0 * mi / max(h_c + h_k, eps))

    # Purity: fraction of routing mass aligned with each specialist's dominant ground-truth class
    purity_soft = float(joint.max(axis=0).sum())
    # Hard purity
    hard_joint = np.zeros((num_classes, k_num), dtype=np.float64)
    for c, w_idx in zip(labels, winners):
        hard_joint[int(c), int(w_idx)] += 1.0
    purity_hard = float(hard_joint.max(axis=0).sum() / float(max(n, 1)))

    # Active specialist count (specialists carrying >= 2% mean usage)
    mean_usage = weights.mean(axis=0)
    active_specialists = int(np.sum(mean_usage >= 0.02))
    usage_p = mean_usage / max(float(mean_usage.sum()), eps)
    usage_ent = float(-np.sum(usage_p[usage_p > eps] * np.log(usage_p[usage_p > eps])) / math.log(max(k_num, 2)))

    return {
        "nmi_hard": nmi_hard,
        "nmi_soft": nmi_soft,
        "purity_hard": purity_hard,
        "purity_soft": purity_soft,
        "active_specialists": active_specialists,
        "usage_entropy": usage_ent,
        "mean_usage": [float(v) for v in mean_usage],
        "routing_matrix": [[float(v) for v in row] for row in routing_mat],
    }


def _compute_batch_loss(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    targets: Tensor,
    ebn_loss_fn: EBNCompositeLoss,
    beta_balance: float,
    beta_ponder: float,
) -> Tensor:
    """Unified loss wrapper for EBN, PonderNet, TopKMoE, and standard baselines."""
    if isinstance(model, ExecutiveBiddingNetwork):
        res = ebn_loss_fn(
            outputs,
            targets,
            beta_balance_override=beta_balance,
            beta_ponder_override=beta_ponder,
        )
        return res["loss"]

    if isinstance(model, PonderNetBaseline):
        step_preds = outputs["step_preds"]
        p_halt = outputs["p_halt"]
        step_losses = torch.stack(
            [F.mse_loss(step_preds[:, t], targets, reduction="none").flatten(1).mean(dim=-1) for t in range(step_preds.size(1))],
            dim=1,
        )
        l_task = (p_halt * step_losses).sum(dim=1).mean()
        l_ponder = ponder_kl_divergence(p_halt, model.lambda_prior) if p_halt.size(1) > 1 else l_task.new_zeros(())
        return l_task + beta_ponder * l_ponder

    l_task = F.mse_loss(outputs["preds"], targets)
    if isinstance(model, (TopKMoE, LoopedTopKMoE)) and beta_balance > 0.0 and "aux_balance_loss" in outputs:
        return l_task + beta_balance * outputs["aux_balance_loss"]
    return l_task


# ============================================================================
# Suite 1A: Length-Agnostic Modular Operator Composition
# ============================================================================


def build_suite_1a_config(args: argparse.Namespace) -> EBNConfig:
    return EBNConfig(
        input_dim=STATE_DIM,
        output_dim=STATE_DIM,
        step_input_dim=STEP_INPUT_DIM,
        d_model=args.d_model_1a,
        num_specialists=args.num_specialists_1a,
        bottleneck_dim=args.bottleneck_dim_1a,
        max_steps=args.max_steps_1a,
        tau_bid=args.tau_start,
        alpha_arb=args.alpha_arb,
        lambda_prior=args.lambda_prior_1a,
        bid_noise_std=args.bid_noise_start,
        ae_dropout=args.ae_dropout,
        bounded_arb=True,
        exec_state_dropout=args.exec_state_dropout_1a,
        vigilance_energy=args.vigilance_1a if args.vigilance_1a > 0 else None,
        maturity_scale=args.maturity_scale_1a,
    )


def evaluate_suite_1a_model(
    model: nn.Module,
    test_splits: Dict[int, Any],
    device: torch.device,
    max_steps_eval: int,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Evaluate a trained model on Suite 1A across all ID & OOD lengths."""
    model.eval()
    is_ebn = isinstance(model, ExecutiveBiddingNetwork)
    is_adaptive = is_ebn or isinstance(model, PonderNetBaseline)
    is_fixed_loop = hasattr(model, "max_steps") and not is_adaptive

    mse_by_len: Dict[str, float] = {}
    mse_halted_by_len: Dict[str, float] = {}
    mse_oracle_depth_by_len: Dict[str, float] = {}
    expected_steps_by_len: Dict[str, float] = {}
    halted_steps_by_len: Dict[str, float] = {}
    flops_by_len: Dict[str, float] = {}

    all_op_labels: List[np.ndarray] = []
    all_op_weights: List[np.ndarray] = []
    all_weights_full: List[Tensor] = []
    all_u_vals: List[float] = []
    all_c_vals: List[float] = []
    all_eta_active: List[float] = []
    all_eta_eos: List[float] = []

    with torch.no_grad():
        for L, split in sorted(test_splits.items()):
            x_all = split.x.to(device)
            s_all = split.step_inputs.to(device)
            y_all = split.y.to(device)
            ops_all = split.op_ids.cpu().numpy()

            n = x_all.size(0)
            sq_err_exp = 0.0
            sq_err_halt = 0.0
            sq_err_oracle = 0.0
            sum_exp_steps = 0.0
            sum_halt_steps = 0.0

            for start in range(0, n, batch_size):
                xb = x_all[start : start + batch_size]
                sb = s_all[start : start + batch_size]
                yb = y_all[start : start + batch_size]
                ops_b = ops_all[start : start + batch_size]
                bs = xb.size(0)

                if is_adaptive:
                    out = model(xb, step_inputs=sb, max_steps=max_steps_eval, early_exit=False)
                    sq_err_exp += float(((out["pred_expected"] - yb) ** 2).mean(dim=-1).sum().item())
                    sq_err_halt += float(((out["pred_halted"] - yb) ** 2).mean(dim=-1).sum().item())
                    sum_exp_steps += float(out["expected_steps"].sum().item())
                    sum_halt_steps += float(out["halted_step"].float().sum().item())
                elif is_fixed_loop:
                    # Measure BOTH fixed generous budget (zero oracle) AND oracle depth (L+1)
                    out = model(xb, step_inputs=sb, max_steps=max_steps_eval)
                    sq_err_exp += float(((out["preds"] - yb) ** 2).mean(dim=-1).sum().item())
                    sum_exp_steps += float(out["expected_steps"].sum().item())
                    out_oracle = model(xb, step_inputs=sb, max_steps=L + 1)
                    sq_err_oracle += float(((out_oracle["preds"] - yb) ** 2).mean(dim=-1).sum().item())
                else:
                    out = model(xb, step_inputs=sb)
                    sq_err_exp += float(((out["preds"] - yb) ** 2).mean(dim=-1).sum().item())
                    sum_exp_steps += float(out["expected_steps"].sum().item())

                # Collect routing & metacognitive telemetry on active operator steps t < L
                if "weights" in out and out["weights"] is not None:
                    w = out["weights"]  # (B, T, K)
                    all_weights_full.append(w[:, :L].detach().cpu())
                    if w.size(1) >= L:
                        w_active = w[:, :L, :].detach().cpu().numpy().reshape(-1, w.size(-1))
                        all_op_labels.append(ops_b.reshape(-1))
                        all_op_weights.append(w_active)

                if is_ebn:
                    all_u_vals.append(float(out["u_final"].mean().item()))
                    all_c_vals.append(float(out["c_final"].mean().item()))
                    eta_t = out["eta"]  # (B, T)
                    all_eta_active.append(float(eta_t[:, :L].mean().item()))
                    if eta_t.size(1) > L:
                        all_eta_eos.append(float(eta_t[:, L:].mean().item()))

            mse_by_len[str(L)] = sq_err_exp / float(n)
            expected_steps_by_len[str(L)] = sum_exp_steps / float(n)
            if is_adaptive:
                mse_halted_by_len[str(L)] = sq_err_halt / float(n)
                halted_steps_by_len[str(L)] = sum_halt_steps / float(n)
            if is_fixed_loop:
                mse_oracle_depth_by_len[str(L)] = sq_err_oracle / float(n)

            # Analytical FLOPs per sample at length L (using early_exit for adaptive models)
            sample_x = x_all[:16]
            sample_s = s_all[:16]
            if is_adaptive:
                fl = count_exact_flops(model, sample_x, step_inputs=sample_s, max_steps=max_steps_eval, early_exit=True)
            elif is_fixed_loop:
                fl = count_exact_flops(model, sample_x, step_inputs=sample_s, max_steps=max_steps_eval)
            else:
                fl = count_exact_flops(model, sample_x, step_inputs=sample_s)
            flops_by_len[str(L)] = fl["flops_per_sample"]

    id_lens = [L for L in sorted(test_splits.keys()) if L <= 3]
    ood_lens = [L for L in sorted(test_splits.keys()) if L > 3]
    id_mse = float(np.mean([mse_by_len[str(L)] for L in id_lens]))
    ood_mse = float(np.mean([mse_by_len[str(L)] for L in ood_lens]))

    exp_seq = [expected_steps_by_len[str(L)] for L in sorted(test_splits.keys())]
    steps_monotonic = all(exp_seq[i + 1] > exp_seq[i] for i in range(len(exp_seq) - 1))

    result: Dict[str, Any] = {
        "mse_by_len": mse_by_len,
        "id_mse": id_mse,
        "ood_mse": ood_mse,
        "expected_steps_by_len": expected_steps_by_len,
        "steps_strictly_monotonic": steps_monotonic,
        "flops_by_len": flops_by_len,
        "mean_flops_ood": float(np.mean([flops_by_len[str(L)] for L in ood_lens])),
    }
    if is_adaptive:
        result["mse_halted_by_len"] = mse_halted_by_len
        result["id_mse_halted"] = float(np.mean([mse_halted_by_len[str(L)] for L in id_lens]))
        result["ood_mse_halted"] = float(np.mean([mse_halted_by_len[str(L)] for L in ood_lens]))
        result["halted_steps_by_len"] = halted_steps_by_len
    if is_fixed_loop:
        result["mse_oracle_depth_by_len"] = mse_oracle_depth_by_len
        result["ood_mse_oracle_depth"] = float(np.mean([mse_oracle_depth_by_len[str(L)] for L in ood_lens]))

    if all_op_labels and all_op_weights:
        labels_cat = np.concatenate(all_op_labels, axis=0)
        weights_cat = np.concatenate(all_op_weights, axis=0)
        spec = compute_specialization_metrics(labels_cat, weights_cat, num_classes=NUM_OPERATORS)
        result["specialization"] = spec
    else:
        result["specialization"] = None

    if is_ebn:
        result["metacognitive"] = {
            "u_final_mean": float(np.mean(all_u_vals)),
            "c_final_mean": float(np.mean(all_c_vals)),
            "eta_active_mean": float(np.mean(all_eta_active)),
            "eta_eos_mean": float(np.mean(all_eta_eos)) if all_eta_eos else 0.0,
        }

    return result


def run_suite_1a_seed(
    model_name: str,
    model: nn.Module,
    target_params: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    datasets = build_modular_comp_datasets(
        train_lengths=(1, 2, 3),
        test_lengths=(1, 2, 3, 4, 5, 6, 8),
        n_train_per_len=args.n_train_1a,
        n_val_per_len=args.n_val_1a,
        n_test_per_len=args.n_test_1a,
        seed=seed,
    )

    model = model.to(device)
    params = count_parameters(model)
    param_diff_pct = (params - target_params) / float(target_params) * 100.0
    assert abs(param_diff_pct) <= 5.0 + 1e-6, f"{model_name} violated ±5% parity: {param_diff_pct:.2f}%"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_1a, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_1a, eta_min=args.lr_1a * 0.05)

    ebn_loss_fn = EBNCompositeLoss(
        task_type="mse",
        lambda_prior=args.lambda_prior_1a,
        beta_ponder=args.beta_ponder,
        beta_energy=args.beta_energy,
        beta_balance=args.beta_balance_start,
    )

    rng = np.random.default_rng(seed + 999)
    best_val_mse = float("inf")
    best_state: Optional[Dict[str, Tensor]] = None
    best_tau_bid = args.tau_end
    history: List[Dict[str, float]] = []
    ckpt_start_epoch = int(args.epochs_1a * 0.75)

    for epoch in range(args.epochs_1a):
        model.train()
        # Anneal tau_bid, bid_noise_std, and beta_balance smoothly
        tau_now = cosine_anneal_schedule(epoch, args.epochs_1a, args.tau_start, args.tau_end)
        noise_now = linear_anneal_schedule(epoch, max(1, int(args.epochs_1a * 0.5)), args.bid_noise_start, 0.0)
        if epoch >= int(args.epochs_1a * 0.5):
            noise_now = 0.0
        beta_bal_now = cosine_anneal_schedule(
            epoch,
            args.epochs_1a,
            args.beta_balance_start,
            0.0,
            warmup_frac=args.beta_balance_warmup_frac,
        )

        if isinstance(model, ExecutiveBiddingNetwork):
            model.tau_bid = tau_now
            model.bid_noise_std = noise_now

        batches = iter_length_grouped_batches(datasets["train"], batch_size=args.batch_size_1a, shuffle=True, rng=rng)
        ep_loss = 0.0
        ep_ent = 0.0
        n_batches = 0

        for _L, xb, sb, yb, _ops in batches:
            xb = xb.to(device)
            sb = sb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb, step_inputs=sb)
            loss = _compute_batch_loss(
                model,
                out,
                yb,
                ebn_loss_fn=ebn_loss_fn,
                beta_balance=beta_bal_now,
                beta_ponder=args.beta_ponder,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            if "usage_entropy" in out:
                ep_ent += float(out["usage_entropy"].item())
            n_batches += 1

        scheduler.step()

        # Validation every 5 epochs (and every 2 epochs in final phase) + final epoch
        should_val = (
            (epoch + 1) % 5 == 0
            or (epoch >= ckpt_start_epoch and (epoch + 1) % 2 == 0)
            or epoch == args.epochs_1a - 1
        )
        if should_val:
            model.eval()
            val_sq = 0.0
            val_n = 0
            with torch.no_grad():
                for _L, xb, sb, yb, _ops in iter_length_grouped_batches(
                    datasets["val"], batch_size=256, shuffle=False
                ):
                    xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
                    out_v = model(xb, step_inputs=sb)
                    pred_v = out_v.get("pred_expected", out_v["preds"])
                    val_sq += float(((pred_v - yb) ** 2).mean(dim=-1).sum().item())
                    val_n += xb.size(0)
            val_mse = val_sq / float(max(val_n, 1))
            history.append(
                {
                    "epoch": float(epoch + 1),
                    "train_loss": ep_loss / float(max(n_batches, 1)),
                    "val_mse": val_mse,
                    "usage_entropy": ep_ent / float(max(n_batches, 1)),
                    "tau_bid": tau_now,
                    "beta_balance": beta_bal_now,
                }
            )
            if epoch >= ckpt_start_epoch and val_mse < best_val_mse:
                best_val_mse = val_mse
                best_tau_bid = tau_now
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    if isinstance(model, ExecutiveBiddingNetwork):
        model.tau_bid = best_tau_bid
        model.bid_noise_std = 0.0

    # Profile latency on L=3 batch of 16
    sample_L3 = datasets["test"][3]
    lat = profile_latency_ms(
        model,
        sample_L3.x[:16].to(device),
        step_inputs=sample_L3.step_inputs[:16].to(device),
        warmup=5,
        repeats=20,
    )
    eval_res = evaluate_suite_1a_model(
        model,
        datasets["test"],
        device=device,
        max_steps_eval=args.max_steps_eval_1a,
    )
    elapsed_s = time.perf_counter() - t0

    return {
        "suite": "suite_1a_modular_comp",
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "params": params,
        "param_diff_pct": param_diff_pct,
        "best_val_mse": best_val_mse,
        "latency_ms_per_sample_L3": lat["sample_latency_ms_mean"],
        "train_wall_time_s": elapsed_s,
        "eval": eval_res,
        "history": history,
    }


# ============================================================================
# Suite 2A: 1D Sequential Multi-Peak Continual Regression (Zero Replay)
# ============================================================================


def build_suite_2a_config(args: argparse.Namespace) -> EBNConfig:
    in_dim = args.rbf_centers_2a if args.feature_mode_2a == "rbf16" else 1
    return EBNConfig(
        input_dim=in_dim,
        output_dim=1,
        d_model=args.d_model_2a,
        num_specialists=args.num_specialists_2a,
        bottleneck_dim=args.bottleneck_dim_2a,
        max_steps=args.max_steps_2a,
        tau_bid=args.tau_2a,
        alpha_arb=args.alpha_arb_2a,
        lambda_prior=args.lambda_prior_2a,
        bid_noise_std=0.0,
        ae_dropout=args.ae_dropout,
        bounded_arb=True,
        vigilance_energy=args.vigilance_2a if args.vigilance_2a > 0 else None,
        maturity_scale=args.maturity_scale_2a,
    )


def _encode_2a_inputs(x: Tensor, args: argparse.Namespace) -> Tensor:
    if args.feature_mode_2a == "rbf16":
        return rbf_grid_encode_1d(x, num_centers=args.rbf_centers_2a, sigma=args.rbf_sigma_2a)
    return x


def _apply_prop1_frozen_io(model: nn.Module) -> None:
    """Freeze input encoder & linear readout identically across models (Proposition 1 regime).

    Leaves all hidden computation (MLP residual blocks, MoE experts, Looped block,
    PonderNet block, RIMs GRUs, EBN specialists & executive) 100% plastic.
    KAN_BSpline is left fully plastic so its localized B-spline layers are never handicapped.
    """
    from ebn import SplineKANBaseline

    if isinstance(model, SplineKANBaseline):
        return
    for attr in ("encoder", "in_proj"):
        if hasattr(model, attr):
            for p in getattr(model, attr).parameters():
                p.requires_grad_(False)
    if hasattr(model, "readout"):
        for p in model.readout.parameters():
            p.requires_grad_(False)


def run_suite_2a_seed(
    model_name: str,
    model: nn.Module,
    target_params: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    bundle = build_continual_1d_datasets(
        n_train_per_task=args.n_train_2a,
        n_test_per_task=args.n_test_2a,
        seed=seed,
    )
    tasks = bundle["tasks"]
    grid_x_raw = bundle["grid_x"].to(device)
    grid_x_in = _encode_2a_inputs(grid_x_raw, args)
    grid_y = bundle["grid_y"]

    model = model.to(device)
    params = count_parameters(model, trainable_only=False)
    param_diff_pct = (params - target_params) / float(target_params) * 100.0
    assert abs(param_diff_pct) <= 5.0 + 1e-6, f"{model_name} violated ±5% parity: {param_diff_pct:.2f}%"

    if args.freeze_io_2a:
        _apply_prop1_frozen_io(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Use task-boundary-free ZeroGradPreservingAdam identically across ALL models
    optimizer = ZeroGradPreservingAdam(trainable_params, lr=args.lr_2a)

    ebn_loss_fn = EBNCompositeLoss(
        task_type="mse",
        lambda_prior=args.lambda_prior_2a,
        beta_ponder=args.beta_ponder_2a,
        beta_energy=args.beta_energy_2a,
        beta_balance=0.0,  # Zero load balancing during sequential continual tasks (Prop. 1)
    )

    mse_mat = np.zeros((NUM_TASKS_1D, NUM_TASKS_1D), dtype=np.float64)
    r2_mat = np.zeros((NUM_TASKS_1D, NUM_TASKS_1D), dtype=np.float64)
    curve_snapshots: List[List[float]] = []

    rng = np.random.default_rng(seed + 1234)
    for task_idx, task in enumerate(tasks):
        x_tr = _encode_2a_inputs(task.x_train.to(device), args)
        y_tr = task.y_train.to(device)
        n_tr = x_tr.size(0)

        for _epoch in range(args.epochs_2a):
            model.train()
            perm = torch.from_numpy(rng.permutation(n_tr)).long()
            for start in range(0, n_tr, args.batch_size_2a):
                idx = perm[start : start + args.batch_size_2a]
                xb = x_tr[idx]
                yb = y_tr[idx]

                optimizer.zero_grad(set_to_none=True)
                out = model(xb)
                loss = _compute_batch_loss(
                    model,
                    out,
                    yb,
                    ebn_loss_fn=ebn_loss_fn,
                    beta_balance=0.0,
                    beta_ponder=args.beta_ponder_2a,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                optimizer.step()

        # Evaluate on all seen tasks 0 .. task_idx
        model.eval()
        with torch.no_grad():
            for seen_i in range(task_idx + 1):
                t_eval = tasks[seen_i]
                out_e = model(_encode_2a_inputs(t_eval.x_test.to(device), args))
                pred_e = out_e.get("pred_expected", out_e["preds"])
                mse_val = float(F.mse_loss(pred_e, t_eval.y_test.to(device)).item())
                r2_val = 1.0 - mse_val / t_eval.y_test_var
                mse_mat[task_idx, seen_i] = mse_val
                r2_mat[task_idx, seen_i] = r2_val

            grid_pred = model(grid_x_in)
            gp = grid_pred.get("pred_expected", grid_pred["preds"]).squeeze(-1).cpu().numpy()
            curve_snapshots.append([float(v) for v in gp])

    # Measure final specialist-to-region alignment across all 5 tasks
    spec_metrics = None
    expected_steps_mean = 1.0
    model.eval()
    with torch.no_grad():
        all_labels = []
        all_weights = []
        all_steps = []
        for t_eval in tasks:
            out_e = model(_encode_2a_inputs(t_eval.x_test.to(device), args))
            all_steps.append(float(out_e["expected_steps"].mean().item()))
            if "weights" in out_e and out_e["weights"] is not None:
                # Average routing weight across steps weighted by p_halt (or uniform if T=1)
                w = out_e["weights"]  # (B, T, K)
                p_h = out_e["p_halt"]  # (B, T)
                if p_h.size(1) == w.size(1):
                    w_sample = (p_h.unsqueeze(-1) * w).sum(dim=1)
                else:
                    w_sample = w.mean(dim=1)
                all_weights.append(w_sample.cpu().numpy())
                all_labels.append(np.full(t_eval.x_test.size(0), t_eval.task_id, dtype=np.int64))
        expected_steps_mean = float(np.mean(all_steps))
        if all_weights:
            spec_metrics = compute_specialization_metrics(
                np.concatenate(all_labels, axis=0),
                np.concatenate(all_weights, axis=0),
                num_classes=NUM_TASKS_1D,
            )

    sample_x = _encode_2a_inputs(tasks[0].x_test[:16].to(device), args)
    fl = count_exact_flops(model, sample_x)
    lat = profile_latency_ms(model, sample_x, warmup=5, repeats=20)
    cl_metrics = compute_continual_metrics(mse_mat, r2_mat)
    elapsed_s = time.perf_counter() - t0

    return {
        "suite": "suite_2a_continual_1d",
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "feature_mode": args.feature_mode_2a,
        "freeze_io_2a": args.freeze_io_2a,
        "params": params,
        "param_diff_pct": param_diff_pct,
        "flops_per_sample": fl["flops_per_sample"],
        "latency_ms_per_sample": lat["sample_latency_ms_mean"],
        "expected_steps_mean": expected_steps_mean,
        "train_wall_time_s": elapsed_s,
        "metrics": cl_metrics,
        "mse_matrix": mse_mat.tolist(),
        "r2_matrix": r2_mat.tolist(),
        "specialization": spec_metrics,
        "grid_x": [float(v) for v in bundle["grid_x"].squeeze(-1).numpy()],
        "grid_y_true": [float(v) for v in grid_y.squeeze(-1).numpy()],
        "curve_snapshots": curve_snapshots,
    }


# ============================================================================
# Aggregation & Gate 1 Verdict Reporting
# ============================================================================


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def summarize_suite_1a(results_by_model: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for m_name, runs in results_by_model.items():
        if not runs:
            continue
        lens = sorted(runs[0]["eval"]["mse_by_len"].keys(), key=int)
        mse_len = {L: _mean_std([r["eval"]["mse_by_len"][L] for r in runs]) for L in lens}
        steps_len = {L: _mean_std([r["eval"]["expected_steps_by_len"][L] for r in runs]) for L in lens}
        spec_runs = [r["eval"]["specialization"] for r in runs if r["eval"]["specialization"] is not None]

        entry: Dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "id_mse": _mean_std([r["eval"]["id_mse"] for r in runs]),
            "ood_mse": _mean_std([r["eval"]["ood_mse"] for r in runs]),
            "mse_by_len": mse_len,
            "expected_steps_by_len": steps_len,
            "steps_monotonic_rate": float(np.mean([float(r["eval"]["steps_strictly_monotonic"]) for r in runs])),
            "mean_flops_ood": _mean_std([r["eval"]["mean_flops_ood"] for r in runs]),
            "latency_ms_L3": _mean_std([r["latency_ms_per_sample_L3"] for r in runs]),
        }
        if "ood_mse_halted" in runs[0]["eval"]:
            entry["ood_mse_halted"] = _mean_std([r["eval"]["ood_mse_halted"] for r in runs])
        if "ood_mse_oracle_depth" in runs[0]["eval"]:
            entry["ood_mse_oracle_depth"] = _mean_std([r["eval"]["ood_mse_oracle_depth"] for r in runs])
        if spec_runs:
            entry["usage_entropy"] = _mean_std([s["usage_entropy"] for s in spec_runs])
            entry["nmi_hard"] = _mean_std([s["nmi_hard"] for s in spec_runs])
            entry["nmi_soft"] = _mean_std([s["nmi_soft"] for s in spec_runs])
            entry["purity_hard"] = _mean_std([s["purity_hard"] for s in spec_runs])
            entry["active_specialists"] = _mean_std([float(s["active_specialists"]) for s in spec_runs])
        if "metacognitive" in runs[0]["eval"]:
            entry["eta_active_mean"] = _mean_std([r["eval"]["metacognitive"]["eta_active_mean"] for r in runs])
            entry["eta_eos_mean"] = _mean_std([r["eval"]["metacognitive"]["eta_eos_mean"] for r in runs])
        summary[m_name] = entry
    return summary


def summarize_suite_2a(results_by_model: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for m_name, runs in results_by_model.items():
        if not runs:
            continue
        spec_runs = [r["specialization"] for r in runs if r["specialization"] is not None]
        entry: Dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "flops_per_sample": runs[0]["flops_per_sample"],
            "latency_ms": _mean_std([r["latency_ms_per_sample"] for r in runs]),
            "final_avg_mse": _mean_std([r["metrics"]["final_avg_mse"] for r in runs]),
            "diag_avg_mse": _mean_std([r["metrics"]["diag_avg_mse"] for r in runs]),
            "forgetting_mse": _mean_std([r["metrics"]["forgetting_mse"] for r in runs]),
            "final_avg_r2": _mean_std([r["metrics"]["final_avg_r2"] for r in runs]),
            "final_avg_r2_clipped": _mean_std([r["metrics"]["final_avg_r2_clipped"] for r in runs]),
            "bwt_r2": _mean_std([r["metrics"]["bwt_r2"] for r in runs]),
            "bwt_r2_clipped": _mean_std([r["metrics"]["bwt_r2_clipped"] for r in runs]),
        }
        if spec_runs:
            entry["usage_entropy"] = _mean_std([s["usage_entropy"] for s in spec_runs])
            entry["nmi_hard"] = _mean_std([s["nmi_hard"] for s in spec_runs])
            entry["nmi_soft"] = _mean_std([s["nmi_soft"] for s in spec_runs])
            entry["purity_hard"] = _mean_std([s["purity_hard"] for s in spec_runs])
            entry["active_specialists"] = _mean_std([float(s["active_specialists"]) for s in spec_runs])
        summary[m_name] = entry
    return summary


def print_suite_1a_table(summary: Dict[str, Any]) -> None:
    print("\n================ SUITE 1A SUMMARY (Modular Composition) ================")
    header = (
        f"{'Model':22s} | {'Params':>7s} | {'ID MSE':>10s} | {'OOD MSE':>10s} | "
        f"{'L=8 MSE':>10s} | {'Ent':>6s} | {'NMI_h':>6s} | {'Mono':>4s} | {'OOD FLOPs':>10s}"
    )
    print(header)
    print("-" * len(header))
    for m, s in summary.items():
        ent = f"{s['usage_entropy']['mean']:.3f}" if "usage_entropy" in s else "  -   "
        nmi = f"{s['nmi_hard']['mean']:.3f}" if "nmi_hard" in s else "  -   "
        l8 = s["mse_by_len"].get("8", {"mean": float("nan")})["mean"]
        mono = f"{s['steps_monotonic_rate']*100:3.0f}%"
        print(
            f"{m:22s} | {s['params']:7,d} | {s['id_mse']['mean']:10.5f} | "
            f"{s['ood_mse']['mean']:10.5f} | {l8:10.5f} | {ent:>6s} | {nmi:>6s} | "
            f"{mono:>4s} | {s['mean_flops_ood']['mean']:10,.0f}"
        )
        if "V5_EBN_Full" == m:
            steps_str = ", ".join(
                f"L{L}:{s['expected_steps_by_len'][L]['mean']:.2f}"
                for L in sorted(s["expected_steps_by_len"].keys(), key=int)
            )
            print(f"   -> V5 E[T] by L: {steps_str}")
            if "eta_active_mean" in s:
                print(
                    f"   -> V5 eta_active={s['eta_active_mean']['mean']:.3f}, "
                    f"eta_eos={s['eta_eos_mean']['mean']:.3f}, "
                    f"ood_mse_halted={s['ood_mse_halted']['mean']:.5f}"
                )
        elif "ood_mse_oracle_depth" in s:
            print(f"   -> {m} oracle-depth (T=L+1) OOD MSE: {s['ood_mse_oracle_depth']['mean']:.5f}")


def print_suite_2a_table(summary: Dict[str, Any]) -> None:
    print("\n================ SUITE 2A SUMMARY (1D Continual, Zero Replay) ================")
    header = (
        f"{'Model':22s} | {'Params':>7s} | {'Final MSE':>10s} | {'Diag MSE':>10s} | "
        f"{'ForgetMSE':>10s} | {'BWT_R2':>8s} | {'Ent':>6s} | {'NMI_h':>6s}"
    )
    print(header)
    print("-" * len(header))
    for m, s in summary.items():
        ent = f"{s['usage_entropy']['mean']:.3f}" if "usage_entropy" in s else "  -   "
        nmi = f"{s['nmi_hard']['mean']:.3f}" if "nmi_hard" in s else "  -   "
        print(
            f"{m:22s} | {s['params']:7,d} | {s['final_avg_mse']['mean']:10.5f} | "
            f"{s['diag_avg_mse']['mean']:10.5f} | {s['forgetting_mse']['mean']:10.5f} | "
            f"{s['bwt_r2']['mean']:+8.3f} | {ent:>6s} | {nmi:>6s}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 1 (Phase 4) Fast Falsification & Diagnostics")
    p.add_argument("--suite", choices=["all", "1a", "2a"], default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--models", type=str, nargs="*", default=None, help="Optional subset of model names")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "gate1"))
    p.add_argument("--resume", action="store_true", help="Skip model/seed runs already saved on disk")

    # Shared EBN hyperparameters (calibrated to 1/d energy scale per Prop. 1 & 2)
    p.add_argument("--tau-start", type=float, default=0.8)
    p.add_argument("--tau-end", type=float, default=0.05)
    p.add_argument("--bid-noise-start", type=float, default=0.1)
    p.add_argument("--alpha-arb", type=float, default=0.5)
    p.add_argument("--beta-ponder", type=float, default=0.02)
    p.add_argument("--beta-energy", type=float, default=1.0)
    p.add_argument("--beta-balance-start", type=float, default=0.2)
    p.add_argument("--beta-balance-warmup-frac", type=float, default=0.3)
    p.add_argument("--ae-dropout", type=float, default=0.0)

    # Suite 1A settings
    p.add_argument("--d-model-1a", type=int, default=64)
    p.add_argument("--num-specialists-1a", type=int, default=6)
    p.add_argument("--bottleneck-dim-1a", type=int, default=4)
    p.add_argument("--max-steps-1a", type=int, default=5)
    p.add_argument("--max-steps-eval-1a", type=int, default=11)
    p.add_argument("--lambda-prior-1a", type=float, default=0.33)
    p.add_argument("--exec-state-dropout-1a", type=float, default=0.25)
    p.add_argument("--vigilance-1a", type=float, default=0.15)
    p.add_argument("--maturity-scale-1a", type=float, default=30.0)
    p.add_argument("--batch-size-1a", type=int, default=128)
    p.add_argument("--lr-1a", type=float, default=2.0e-3)
    p.add_argument("--epochs-1a", type=int, default=40)
    p.add_argument("--n-train-1a", type=int, default=2000)
    p.add_argument("--n-val-1a", type=int, default=400)
    p.add_argument("--n-test-1a", type=int, default=400)

    # Suite 2A settings
    p.add_argument("--feature-mode-2a", choices=["rbf16", "raw1d"], default="rbf16")
    p.add_argument("--rbf-centers-2a", type=int, default=16)
    p.add_argument("--rbf-sigma-2a", type=float, default=0.14)
    p.add_argument("--freeze-io-2a", dest="freeze_io_2a", action="store_true", default=True)
    p.add_argument("--no-freeze-io-2a", dest="freeze_io_2a", action="store_false")
    p.add_argument("--d-model-2a", type=int, default=48)
    p.add_argument("--num-specialists-2a", type=int, default=6)
    p.add_argument("--bottleneck-dim-2a", type=int, default=4)
    p.add_argument("--max-steps-2a", type=int, default=3)
    p.add_argument("--tau-2a", type=float, default=0.04)
    p.add_argument("--alpha-arb-2a", type=float, default=0.15)
    p.add_argument("--vigilance-2a", type=float, default=0.20)
    p.add_argument("--maturity-scale-2a", type=float, default=30.0)
    p.add_argument("--lambda-prior-2a", type=float, default=0.50)
    p.add_argument("--beta-ponder-2a", type=float, default=0.01)
    p.add_argument("--beta-energy-2a", type=float, default=2.0)
    p.add_argument("--batch-size-2a", type=int, default=64)
    p.add_argument("--lr-2a", type=float, default=2.0e-3)
    p.add_argument("--epochs-2a", type=int, default=40)
    p.add_argument("--n-train-2a", type=int, default=400)
    p.add_argument("--n-test-2a", type=int, default=200)

    return p.parse_args()


def evaluate_gate1_verdict(
    summary_1a: Optional[Dict[str, Any]],
    summary_2a: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Programmatically verify all 4 Gate 1 pass criteria from the execution protocol."""
    checks: Dict[str, Any] = {}

    if summary_1a and "V5_EBN_Full" in summary_1a:
        v5 = summary_1a["V5_EBN_Full"]
        ent = v5.get("usage_entropy", {}).get("mean", 0.0)
        nmi = v5.get("nmi_hard", {}).get("mean", 0.0)
        mono = v5.get("steps_monotonic_rate", 0.0)
        ood = v5["ood_mse"]["mean"]
        checks["1a_usage_entropy_in_range"] = {
            "pass": bool(0.55 <= ent <= 0.98),
            "value": ent,
            "target": "[0.55, 0.98]",
        }
        checks["1a_unsupervised_specialization"] = {
            "pass": bool(nmi >= 0.45),
            "value_nmi_hard": nmi,
            "value_purity_hard": v5.get("purity_hard", {}).get("mean", 0.0),
        }
        checks["1a_monotonic_expected_steps"] = {
            "pass": bool(mono >= 1.0 - 1e-6),
            "rate": mono,
        }
        if "V0_Static_ResMLP" in summary_1a and "V1_Blind_Looped" in summary_1a:
            v0_ood = summary_1a["V0_Static_ResMLP"]["ood_mse"]["mean"]
            v1_ood = summary_1a["V1_Blind_Looped"]["ood_mse"]["mean"]
            checks["1a_ebn_beats_v0_and_v1_ood"] = {
                "pass": bool(ood < v0_ood and ood < v1_ood),
                "v5_ood_mse": ood,
                "v0_ood_mse": v0_ood,
                "v1_ood_mse": v1_ood,
            }

    if summary_2a and "V5_EBN_Full" in summary_2a:
        v5 = summary_2a["V5_EBN_Full"]
        ent = v5.get("usage_entropy", {}).get("mean", 0.0)
        nmi = v5.get("nmi_hard", {}).get("mean", 0.0)
        bwt = v5["bwt_r2"]["mean"]
        fmse = v5["final_avg_mse"]["mean"]
        checks["2a_usage_entropy_in_range"] = {
            "pass": bool(0.55 <= ent <= 0.98),
            "value": ent,
            "target": "[0.55, 0.98]",
        }
        checks["2a_unsupervised_region_specialization"] = {
            "pass": bool(nmi >= 0.45),
            "value_nmi_hard": nmi,
            "value_purity_hard": v5.get("purity_hard", {}).get("mean", 0.0),
        }
        if "V0_Static_ResMLP" in summary_2a and "V1_Blind_Looped" in summary_2a:
            v0_bwt = summary_2a["V0_Static_ResMLP"]["bwt_r2"]["mean"]
            v1_bwt = summary_2a["V1_Blind_Looped"]["bwt_r2"]["mean"]
            v0_mse = summary_2a["V0_Static_ResMLP"]["final_avg_mse"]["mean"]
            v1_mse = summary_2a["V1_Blind_Looped"]["final_avg_mse"]["mean"]
            checks["2a_ebn_lower_forgetting_than_mlp_and_v1"] = {
                "pass": bool(bwt > v0_bwt and bwt > v1_bwt and fmse < v0_mse and fmse < v1_mse),
                "v5_bwt_r2": bwt,
                "v0_bwt_r2": v0_bwt,
                "v1_bwt_r2": v1_bwt,
                "v5_final_mse": fmse,
                "v0_final_mse": v0_mse,
                "v1_final_mse": v1_mse,
            }

    all_passed = bool(checks) and all(c["pass"] for c in checks.values())
    return {"gate1_passed": all_passed, "checks": checks}


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[Gate 1] Device: {device} | Seeds: {args.seeds} | Output: {out_root}")

    summary_1a: Optional[Dict[str, Any]] = None
    summary_2a: Optional[Dict[str, Any]] = None

    if args.suite in ("all", "1a"):
        cfg_1a = build_suite_1a_config(args)
        results_1a: Dict[str, List[Dict[str, Any]]] = {}
        for seed in args.seeds:
            set_seed(seed)
            suite_models = build_iso_param_suite(cfg_1a, include_transformer=True, include_kan=False)
            target_params = count_parameters(suite_models["V5_EBN_Full"])
            selected = args.models if args.models else list(suite_models.keys())

            for m_name in selected:
                if m_name not in suite_models:
                    raise ValueError(f"Unknown Suite 1A model '{m_name}'. Available: {list(suite_models.keys())}")
                save_path = out_root / "suite_1a" / f"{m_name}_seed{seed}.json"
                if args.resume and save_path.exists():
                    print(f"  [1A] Loading cached {save_path.name}")
                    res = load_json(save_path)
                else:
                    print(f"  [1A] Training {m_name} (seed={seed})...", flush=True)
                    res = run_suite_1a_seed(m_name, suite_models[m_name], target_params, seed, args, device)
                    save_json(res, save_path)
                    print(
                        f"       done in {res['train_wall_time_s']:.1f}s | "
                        f"ID={res['eval']['id_mse']:.5f} OOD={res['eval']['ood_mse']:.5f}",
                        flush=True,
                    )
                results_1a.setdefault(m_name, []).append(res)

        summary_1a = summarize_suite_1a(results_1a)
        save_json({"args": vars(args), "summary": summary_1a}, out_root / "suite_1a_summary.json")
        print_suite_1a_table(summary_1a)

    if args.suite in ("all", "2a"):
        cfg_2a = build_suite_2a_config(args)
        results_2a: Dict[str, List[Dict[str, Any]]] = {}
        for seed in args.seeds:
            set_seed(seed)
            suite_models = build_iso_param_suite(cfg_2a, include_transformer=False, include_kan=True)
            target_params = count_parameters(suite_models["V5_EBN_Full"])
            selected = args.models if args.models else list(suite_models.keys())

            for m_name in selected:
                if m_name not in suite_models:
                    raise ValueError(f"Unknown Suite 2A model '{m_name}'. Available: {list(suite_models.keys())}")
                save_path = out_root / "suite_2a" / f"{m_name}_seed{seed}.json"
                if args.resume and save_path.exists():
                    print(f"  [2A] Loading cached {save_path.name}")
                    res = load_json(save_path)
                else:
                    print(f"  [2A] Training {m_name} (seed={seed})...", flush=True)
                    res = run_suite_2a_seed(m_name, suite_models[m_name], target_params, seed, args, device)
                    save_json(res, save_path)
                    print(
                        f"       done in {res['train_wall_time_s']:.1f}s | "
                        f"FinalMSE={res['metrics']['final_avg_mse']:.5f} "
                        f"BWT_R2={res['metrics']['bwt_r2']:+.3f}",
                        flush=True,
                    )
                results_2a.setdefault(m_name, []).append(res)

        summary_2a = summarize_suite_2a(results_2a)
        save_json({"args": vars(args), "summary": summary_2a}, out_root / "suite_2a_summary.json")
        print_suite_2a_table(summary_2a)

    verdict = evaluate_gate1_verdict(summary_1a, summary_2a)
    save_json(verdict, out_root / "gate1_verdict.json")
    print("\n================ GATE 1 VERDICT ================")
    for k, v in verdict["checks"].items():
        status = "PASS" if v["pass"] else "FAIL"
        print(f"  [{status}] {k}: {v}")
    print(f"  >>> OVERALL GATE 1 PASSED: {verdict['gate1_passed']} <<<")


if __name__ == "__main__":
    main()

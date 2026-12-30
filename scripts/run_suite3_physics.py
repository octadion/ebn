"""Suite 3 Runner: Compositional Multi-Law 2D Particle Physics World Model.

Trains STRICTLY on single-law 2D particle physics states (Wall, Hooke Spring,
Vortex/Lorentz, Gravity+Drag) and evaluates zero-shot compositional generalization
on unseen 2-law and 3-law states (1-step MSE + 10/20/30-step autoregressive rollouts),
unsupervised specialist-to-physical-law alignment (NMI/Purity), and metacognitive
escalation of (u_t, C_t, E[T]) from 1-law -> 2-law -> 3-law regimes.

Includes FULL V0-V5 + V5-no-Ct ablations plus LoopedTopKMoE (LoopMoE 2026),
TopKMoE, V1 Blind Looped, PonderNet, and RIMs under strict +-5% iso-parameter parity.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
from run_gate1_sanity import compute_specialization_metrics  # noqa: E402
from tasks.physics_2d import (  # noqa: E402
    LAW_NAMES,
    NUM_PHYSICS_LAWS,
    PHYSICS_DT,
    PHYSICS_STATE_DIM,
    PhysicsDatasetSplit,
    build_physics_2d_datasets,
)


def _compute_loss(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    targets: Tensor,
    ebn_loss_fn: EBNCompositeLoss,
    beta_balance: float,
    beta_ponder: float,
) -> Tensor:
    if isinstance(model, ExecutiveBiddingNetwork):
        return ebn_loss_fn(
            outputs,
            targets,
            beta_balance_override=beta_balance,
            beta_ponder_override=beta_ponder,
        )["loss"]
    if isinstance(model, PonderNetBaseline):
        step_preds = outputs["step_preds"]
        p_halt = outputs["p_halt"]
        sl = torch.stack(
            [F.mse_loss(step_preds[:, t], targets, reduction="none").mean(dim=-1) for t in range(step_preds.size(1))],
            dim=1,
        )
        l_task = (p_halt * sl).sum(dim=1).mean()
        l_ponder = ponder_kl_divergence(p_halt, model.lambda_prior) if p_halt.size(1) > 1 else l_task.new_zeros(())
        return l_task + beta_ponder * l_ponder
    if isinstance(model, OpenLoopAEMoE):
        l_task = F.mse_loss(outputs["preds"], targets)
        l_e = amortized_em_energy_loss(outputs["energies"], outputs["weights"]) if ebn_loss_fn.beta_energy > 0 else l_task.new_zeros(())
        l_b = load_balancing_loss(outputs["weights"], outputs.get("arb_logits")) if beta_balance > 0 else l_task.new_zeros(())
        return l_task + ebn_loss_fn.beta_energy * l_e + beta_balance * l_b
    l_task = F.mse_loss(outputs["preds"], targets)
    if isinstance(model, (TopKMoE, LoopedTopKMoE)) and beta_balance > 0.0 and "aux_balance_loss" in outputs:
        return l_task + beta_balance * outputs["aux_balance_loss"]
    return l_task


@torch.no_grad()
def _eval_split(
    model: nn.Module,
    split: PhysicsDatasetSplit,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Any]:
    model.eval()
    is_ebn = isinstance(model, ExecutiveBiddingNetwork)
    n = split.x.size(0)
    sq_err = 0.0
    sum_steps = 0.0
    u_vals: List[float] = []
    c_vals: List[float] = []
    active_k_vals: List[float] = []
    all_w: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        xb = split.x[start : start + batch_size].to(device)
        yb = split.y[start : start + batch_size].to(device)
        out = model(xb)
        pred = out.get("pred_expected", out["preds"])
        sq_err += float(((pred - yb) ** 2).mean(dim=-1).sum().item())
        sum_steps += float(out["expected_steps"].sum().item())

        if "weights" in out and out["weights"] is not None:
            w = out["weights"]  # (B, T, K)
            p_h = out["p_halt"]
            if p_h.size(1) == w.size(1):
                w_s = (p_h.unsqueeze(-1) * w).sum(dim=1)
            else:
                w_s = w.mean(dim=1)
            all_w.append(w_s.cpu().numpy())
            # Number of specialists with weight > 1e-3 per sample
            active_k_vals.append(float((w > 1e-3).float().sum(dim=-1).mean().item()))

        if is_ebn:
            u_vals.append(float(out["u_final"].mean().item()))
            c_vals.append(float(out["c_final"].mean().item()))

    res: Dict[str, Any] = {
        "mse": sq_err / float(max(n, 1)),
        "expected_steps": sum_steps / float(max(n, 1)),
    }
    if active_k_vals:
        res["active_k_per_sample"] = float(np.mean(active_k_vals))
    if is_ebn:
        res["u_final_mean"] = float(np.mean(u_vals))
        res["c_final_mean"] = float(np.mean(c_vals))
    if all_w:
        res["_weights"] = np.concatenate(all_w, axis=0)
    return res


@torch.no_grad()
def _eval_rollouts(
    model: nn.Module,
    rollout_gt: Tensor,
    device: torch.device,
    horizons: Sequence[int] = (10, 20, 30),
) -> Dict[str, float]:
    """Autoregressive multi-law rollout MSE over 10, 20, 30 steps."""
    model.eval()
    max_h = min(max(horizons), rollout_gt.size(1) - 1)
    s = rollout_gt[:, 0].to(device)
    step_mses: List[float] = []
    for t in range(1, max_h + 1):
        out = model(s)
        delta_pred = out.get("pred_expected", out["preds"])
        s = (s + PHYSICS_DT * delta_pred).clamp(-2.5, 2.5)
        gt_t = rollout_gt[:, t].to(device)
        step_mses.append(float(((s - gt_t) ** 2).mean().item()))

    res: Dict[str, float] = {}
    for h in horizons:
        if h <= len(step_mses):
            res[f"rollout_mse_{h}"] = float(np.mean(step_mses[:h]))
    return res


def build_suite3_config(args: argparse.Namespace) -> EBNConfig:
    return EBNConfig(
        input_dim=PHYSICS_STATE_DIM,
        output_dim=PHYSICS_STATE_DIM,
        d_model=args.d_model,
        num_specialists=args.num_specialists,
        bottleneck_dim=args.bottleneck_dim,
        max_steps=args.max_steps,
        tau_bid=args.tau_start,
        alpha_arb=args.alpha_arb,
        lambda_prior=args.lambda_prior,
        bid_noise_std=args.bid_noise_start,
        ae_dropout=args.ae_dropout,
        use_input_recall=True,
        bounded_arb=True,
        exec_state_dropout=args.exec_state_dropout,
        vigilance_energy=args.vigilance if args.vigilance > 0 else None,
        maturity_scale=args.maturity_scale,
    )


def run_suite3_seed(
    model_name: str,
    model: nn.Module,
    target_params: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    ds = build_physics_2d_datasets(
        n_train_per_law=args.n_train_per_law,
        n_val_per_law=args.n_val_per_law,
        n_test_single_per_law=args.n_test_single,
        n_test_2law=args.n_test_multi,
        n_test_3law=args.n_test_multi,
        n_rollout_episodes=args.n_rollouts,
        rollout_horizon=30,
        seed=seed,
    )
    train_sp: PhysicsDatasetSplit = ds["train"]
    val_sp: PhysicsDatasetSplit = ds["val"]

    model = model.to(device)
    params = count_parameters(model)
    param_diff_pct = (params - target_params) / float(target_params) * 100.0
    assert abs(param_diff_pct) <= 5.0 + 1e-6, f"{model_name} violated ±5% parity: {param_diff_pct:.2f}%"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    ebn_loss_fn = EBNCompositeLoss(
        task_type="mse",
        lambda_prior=args.lambda_prior,
        beta_ponder=args.beta_ponder,
        beta_energy=args.beta_energy,
        beta_balance=args.beta_balance_start,
    )

    x_tr_all = train_sp.x.to(device)
    y_tr_all = train_sp.y.to(device)
    n_tr = x_tr_all.size(0)
    rng = np.random.default_rng(seed + 777)

    best_val_mse = float("inf")
    best_state: Optional[Dict[str, Tensor]] = None
    best_tau_bid = args.tau_end
    ckpt_start = int(args.epochs * 0.70)

    for epoch in range(args.epochs):
        model.train()
        tau_now = cosine_anneal_schedule(epoch, args.epochs, args.tau_start, args.tau_end)
        noise_now = (
            linear_anneal_schedule(epoch, max(1, args.epochs // 2), args.bid_noise_start, 0.0)
            if epoch < args.epochs // 2
            else 0.0
        )
        beta_bal_now = cosine_anneal_schedule(
            epoch, args.epochs, args.beta_balance_start, 0.0, warmup_frac=0.3
        )
        if isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE)):
            model.tau_bid = tau_now
            model.bid_noise_std = noise_now

        perm = torch.from_numpy(rng.permutation(n_tr)).long().to(device)
        for start in range(0, n_tr, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = x_tr_all[idx]
            yb = y_tr_all[idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = _compute_loss(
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

        scheduler.step()

        should_val = (epoch >= ckpt_start and (epoch + 1) % 2 == 0) or epoch == args.epochs - 1
        if should_val:
            val_res = _eval_split(model, val_sp, device)
            if val_res["mse"] < best_val_mse:
                best_val_mse = val_res["mse"]
                best_tau_bid = tau_now
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    if isinstance(model, (ExecutiveBiddingNetwork, OpenLoopAEMoE)):
        model.tau_bid = best_tau_bid
        model.bid_noise_std = 0.0

    # Evaluate on Single-Law ID, 2-Law OOD, 3-Law OOD, and 10/20/30-step rollouts
    ev_1 = _eval_split(model, ds["test_single"], device)
    ev_2 = _eval_split(model, ds["test_2law"], device)
    ev_3 = _eval_split(model, ds["test_3law"], device)
    roll = _eval_rollouts(model, ds["rollout_gt"], device, horizons=(10, 20, 30))

    spec = None
    if "_weights" in ev_1:
        spec = compute_specialization_metrics(
            ds["test_single"].law_ids.numpy(),
            ev_1.pop("_weights"),
            num_classes=NUM_PHYSICS_LAWS,
        )
    ev_2.pop("_weights", None)
    ev_3.pop("_weights", None)

    sample_x = ds["test_3law"].x[:16].to(device)
    is_adaptive = isinstance(model, (ExecutiveBiddingNetwork, PonderNetBaseline))
    fl = (
        count_exact_flops(model, sample_x, early_exit=True)
        if is_adaptive
        else count_exact_flops(model, sample_x)
    )
    lat = profile_latency_ms(model, sample_x, warmup=5, repeats=20)
    elapsed_s = time.perf_counter() - t0

    return {
        "suite": "suite_3_physics_2d",
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "params": params,
        "param_diff_pct": round(param_diff_pct, 4),
        "flops_per_sample": fl["flops_per_sample"],
        "latency_ms_per_sample": lat["sample_latency_ms_mean"],
        "best_val_mse": best_val_mse,
        "train_wall_time_s": round(elapsed_s, 2),
        "eval_single": ev_1,
        "eval_2law": ev_2,
        "eval_3law": ev_3,
        "rollouts": roll,
        "specialization": spec,
    }


def _ms(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0))}


def summarize_suite3(results_by_model: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for m_name, runs in results_by_model.items():
        if not runs:
            continue
        spec_runs = [r["specialization"] for r in runs if r["specialization"] is not None]
        entry: Dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "param_diff_pct": runs[0]["param_diff_pct"],
            "flops_per_sample": _ms([r["flops_per_sample"] for r in runs]),
            "latency_ms": _ms([r["latency_ms_per_sample"] for r in runs]),
            "single_mse": _ms([r["eval_single"]["mse"] for r in runs]),
            "ood_2law_mse": _ms([r["eval_2law"]["mse"] for r in runs]),
            "ood_3law_mse": _ms([r["eval_3law"]["mse"] for r in runs]),
            "rollout_10": _ms([r["rollouts"]["rollout_mse_10"] for r in runs]),
            "rollout_20": _ms([r["rollouts"]["rollout_mse_20"] for r in runs]),
            "rollout_30": _ms([r["rollouts"]["rollout_mse_30"] for r in runs]),
            "steps_1law": _ms([r["eval_single"]["expected_steps"] for r in runs]),
            "steps_3law": _ms([r["eval_3law"]["expected_steps"] for r in runs]),
        }
        if "u_final_mean" in runs[0]["eval_single"]:
            entry["u_1law"] = _ms([r["eval_single"]["u_final_mean"] for r in runs])
            entry["u_3law"] = _ms([r["eval_3law"]["u_final_mean"] for r in runs])
            entry["c_1law"] = _ms([r["eval_single"]["c_final_mean"] for r in runs])
            entry["c_3law"] = _ms([r["eval_3law"]["c_final_mean"] for r in runs])
        if spec_runs:
            entry["usage_entropy"] = _ms([s["usage_entropy"] for s in spec_runs])
            entry["nmi_hard"] = _ms([s["nmi_hard"] for s in spec_runs])
            entry["purity_hard"] = _ms([s["purity_hard"] for s in spec_runs])
        summary[m_name] = entry
    return summary


def print_suite3_table(summary: Dict[str, Any]) -> None:
    print("\n================ SUITE 3 SUMMARY (2D Multi-Law Particle Physics) ================")
    header = (
        f"{'Model':18s} | {'Params':>7s} | {'1-Law ID':>9s} | {'2-Law OOD':>9s} | "
        f"{'3-Law OOD':>9s} | {'Roll-10':>8s} | {'Roll-30':>8s} | {'Ent':>5s} | {'NMI':>5s} | {'FLOPs':>9s}"
    )
    print(header)
    print("-" * len(header))
    for m, s in summary.items():
        ent = f"{s['usage_entropy']['mean']:.3f}" if "usage_entropy" in s else "  -  "
        nmi = f"{s['nmi_hard']['mean']:.3f}" if "nmi_hard" in s else "  -  "
        print(
            f"{m:18s} | {s['params']:7,d} | {s['single_mse']['mean']:9.4f} | "
            f"{s['ood_2law_mse']['mean']:9.4f} | {s['ood_3law_mse']['mean']:9.4f} | "
            f"{s['rollout_10']['mean']:8.4f} | {s['rollout_30']['mean']:8.4f} | "
            f"{ent:>5s} | {nmi:>5s} | {s['flops_per_sample']['mean']:9,.0f}"
        )
        if "c_1law" in s:
            print(
                f"   -> {m} Metacog: u(1->3)={s['u_1law']['mean']:.3f}->{s['u_3law']['mean']:.3f} | "
                f"C(1->3)={s['c_1law']['mean']:.3f}->{s['c_3law']['mean']:.3f} | "
                f"E[T](1->3)={s['steps_1law']['mean']:.2f}->{s['steps_3law']['mean']:.2f}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Suite 3: Multi-Law 2D Particle Physics Runner")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--models", type=str, nargs="*", default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "suite3"))
    p.add_argument("--resume", action="store_true")

    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-specialists", type=int, default=6)
    p.add_argument("--bottleneck-dim", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--tau-start", type=float, default=0.8)
    p.add_argument("--tau-end", type=float, default=0.05)
    p.add_argument("--bid-noise-start", type=float, default=0.1)
    p.add_argument("--alpha-arb", type=float, default=0.5)
    p.add_argument("--lambda-prior", type=float, default=0.25)
    p.add_argument("--beta-ponder", type=float, default=0.01)
    p.add_argument("--beta-energy", type=float, default=1.0)
    p.add_argument("--beta-balance-start", type=float, default=0.15)
    p.add_argument("--ae-dropout", type=float, default=0.0)
    p.add_argument("--exec-state-dropout", type=float, default=0.15)
    p.add_argument("--vigilance", type=float, default=0.15)
    p.add_argument("--maturity-scale", type=float, default=30.0)

    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--n-train-per-law", type=int, default=2000)
    p.add_argument("--n-val-per-law", type=int, default=350)
    p.add_argument("--n-test-single", type=int, default=350)
    p.add_argument("--n-test-multi", type=int, default=800)
    p.add_argument("--n-rollouts", type=int, default=128)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = build_suite3_config(args)
    print(f"[Suite 3 Physics] Device: {device} | Seeds: {args.seeds} | Output: {out_root}")

    results: Dict[str, List[Dict[str, Any]]] = {}
    for seed in args.seeds:
        set_seed(seed)
        models = build_iso_param_suite(cfg, include_transformer=False, include_kan=False)
        target_params = count_parameters(models["V5_EBN_Full"])
        selected = args.models if args.models else list(models.keys())

        for m_name in selected:
            if m_name not in models:
                raise ValueError(f"Unknown Suite 3 model '{m_name}'. Available: {list(models.keys())}")
            save_path = out_root / f"{m_name}_seed{seed}.json"
            if args.resume and save_path.exists():
                print(f"  [S3] Loading cached {save_path.name}")
                res = load_json(save_path)
            else:
                print(f"  [S3] Training {m_name} (seed={seed})...", flush=True)
                res = run_suite3_seed(m_name, models[m_name], target_params, seed, args, device)
                save_json(res, save_path)
                print(
                    f"       done in {res['train_wall_time_s']:.1f}s | "
                    f"1-Law={res['eval_single']['mse']:.4f} "
                    f"2-Law={res['eval_2law']['mse']:.4f} "
                    f"3-Law={res['eval_3law']['mse']:.4f} "
                    f"Roll10={res['rollouts']['rollout_mse_10']:.4f}",
                    flush=True,
                )
            results.setdefault(m_name, []).append(res)

    summary = summarize_suite3(results)
    save_json({"args": vars(args), "summary": summary}, out_root / "suite3_summary.json")
    print_suite3_table(summary)


if __name__ == "__main__":
    main()

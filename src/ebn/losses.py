"""Composite objectives, Amortized-EM energy loss, and schedules for EBN.

All stop-gradient invariants required by Proposition 1 (Exact Zero-Gradient Isolation)
and Proposition 2 (Honest Bidding & No Encoder Collapse) are enforced directly here:
- `amortized_em_energy_loss` detaches arbitration weights `w_{t,k}` so energy updates
  scale purely by stop-gradient responsibilities and remain exactly 0 for inactive specialists.
- `load_balancing_loss` uses Switch-style soft-probability x detached-usage on
  pre-Sparsemax arbitration logits `v_t = -sg(E_t)/tau_b + alpha * W_arb s_t`, so it
  never leaks gradients into specialist autoencoders or inactive specialist action weights.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from ebn.ops import ponder_kl_divergence


def _per_sample_step_loss(
    preds: Tensor,
    targets: Tensor,
    task_type: Union[str, Callable[[Tensor, Tensor], Tensor]],
) -> Tensor:
    """Compute per-sample loss of shape (B,) for a single step's predictions."""
    if callable(task_type):
        loss = task_type(preds, targets)
        if loss.ndim > 1:
            loss = loss.flatten(1).mean(dim=-1)
        return loss

    if task_type == "mse":
        return F.mse_loss(preds, targets, reduction="none").flatten(1).mean(dim=-1)
    if task_type == "l1":
        return F.l1_loss(preds, targets, reduction="none").flatten(1).mean(dim=-1)
    if task_type == "smooth_l1":
        return F.smooth_l1_loss(preds, targets, reduction="none").flatten(1).mean(dim=-1)
    if task_type == "ce":
        # Supports both vector classification (B, C) and dense token/grid classification (B, C, ...)
        if preds.ndim == 2:
            return F.cross_entropy(preds, targets.long(), reduction="none")
        # For (B, C, L) or (B, C, H, W)
        ce = F.cross_entropy(preds, targets.long(), reduction="none")
        return ce.flatten(1).mean(dim=-1)
    if task_type == "bce_logits":
        return F.binary_cross_entropy_with_logits(
            preds, targets.to(preds.dtype), reduction="none"
        ).flatten(1).mean(dim=-1)

    raise ValueError(f"Unsupported task_type: {task_type}")


def expected_task_loss(
    step_preds: Tensor,
    targets: Tensor,
    p_halt: Tensor,
    task_type: Union[str, Callable[[Tensor, Tensor], Tensor]] = "mse",
) -> Tensor:
    """Compute PonderNet expected task loss: E_{t ~ p(t)}[l(y_hat_t, y)].

    Args:
        step_preds: Tensor of shape (B, T_max, ...).
        targets: Target tensor of shape (B, ...).
        p_halt: Halting probability distribution of shape (B, T_max).
        task_type: One of {'mse', 'l1', 'smooth_l1', 'ce', 'bce_logits'} or custom callable.
    """
    max_steps = step_preds.size(1)
    step_losses = []
    for t in range(max_steps):
        step_losses.append(_per_sample_step_loss(step_preds[:, t], targets, task_type))
    losses_bt = torch.stack(step_losses, dim=1)  # (B, T_max)
    return (p_halt * losses_bt).sum(dim=1).mean()


def amortized_em_energy_loss(
    energies: Tensor,
    weights: Tensor,
    p_halt: Optional[Tensor] = None,
) -> Tensor:
    """Compute Amortized-EM local manifold reconstruction loss.

    Formula:
        L_energy = (1 / (B * T)) * sum_{n, t, k} sg(w_{n,t,k}) * E_k(sg(z_{n,t}))

    If `p_halt` is provided, optionally weights steps by stop-gradient halting mass
    (default None matches the exact uniform-over-T protocol definition).
    """
    w_sg = weights.detach()
    weighted_energy = (w_sg * energies).sum(dim=-1)  # (B, T)
    if p_halt is not None:
        return (p_halt.detach() * weighted_energy).sum(dim=-1).mean()
    return weighted_energy.mean()


def load_balancing_loss(
    weights: Tensor,
    arb_logits: Optional[Tensor] = None,
) -> Tensor:
    """Compute Switch-style load balancing loss compatible with exact-zero Sparsemax.

    Formula:
        f_k = mean_{n, t}(sg(w_{n,t,k}))
        P_k = mean_{n, t}(softmax_k(v_{n,t}))
        L_balance = K * sum_{k=1}^K f_k * P_k

    When `arb_logits` is None (or detached, e.g., V2 without executive), returns
    the detached value `K * sum_k f_k^2` for logging without introducing spurious gradients.
    """
    num_specialists = weights.size(-1)
    f_k = weights.detach().mean(dim=(0, 1))  # (K,)
    if arb_logits is None or not arb_logits.requires_grad:
        return float(num_specialists) * (f_k * f_k).sum()

    # Replace -inf (knockout) safely before softmax
    finite_mask = torch.isfinite(arb_logits)
    if not finite_mask.all():
        # Compute softmax only over active unmasked entries
        probs = F.softmax(arb_logits, dim=-1)
        probs = torch.where(finite_mask, probs, torch.zeros_like(probs))
    else:
        probs = F.softmax(arb_logits, dim=-1)

    p_k = probs.mean(dim=(0, 1))  # (K,)
    return float(num_specialists) * (f_k * p_k).sum()


class EBNCompositeLoss:
    """Composite training objective for Executive-Bidding Networks.

    L = L_task + beta_ponder * L_ponder + beta_energy * L_energy + beta_balance * L_balance
    """

    def __init__(
        self,
        task_type: Union[str, Callable[[Tensor, Tensor], Tensor]] = "mse",
        lambda_prior: float = 0.25,
        beta_ponder: float = 1e-2,
        beta_energy: float = 1.0,
        beta_balance: float = 0.1,
        weight_energy_by_halt: bool = False,
    ) -> None:
        self.task_type = task_type
        self.lambda_prior = lambda_prior
        self.beta_ponder = beta_ponder
        self.beta_energy = beta_energy
        self.beta_balance = beta_balance
        self.weight_energy_by_halt = weight_energy_by_halt

    def __call__(
        self,
        outputs: Dict[str, Tensor],
        targets: Tensor,
        beta_balance_override: Optional[float] = None,
        beta_ponder_override: Optional[float] = None,
        beta_energy_override: Optional[float] = None,
    ) -> Dict[str, Tensor]:
        step_preds = outputs["step_preds"]
        p_halt = outputs["p_halt"]

        l_task = expected_task_loss(step_preds, targets, p_halt, task_type=self.task_type)

        bp = self.beta_ponder if beta_ponder_override is None else beta_ponder_override
        be = self.beta_energy if beta_energy_override is None else beta_energy_override
        bb = self.beta_balance if beta_balance_override is None else beta_balance_override

        zero = l_task.new_zeros(())
        if bp > 0.0 and p_halt.size(1) > 1:
            l_ponder = ponder_kl_divergence(p_halt, self.lambda_prior)
        else:
            l_ponder = zero

        if be > 0.0 and "energies" in outputs and outputs["energies"] is not None:
            l_energy = amortized_em_energy_loss(
                outputs["energies"],
                outputs["weights"],
                p_halt=p_halt if self.weight_energy_by_halt else None,
            )
        else:
            l_energy = zero

        if bb > 0.0 and "weights" in outputs and outputs["weights"] is not None:
            l_balance = load_balancing_loss(outputs["weights"], outputs.get("arb_logits"))
        else:
            l_balance = zero

        l_total = l_task + bp * l_ponder + be * l_energy + bb * l_balance
        return {
            "loss": l_total,
            "loss_task": l_task.detach(),
            "loss_ponder": l_ponder.detach(),
            "loss_energy": l_energy.detach(),
            "loss_balance": l_balance.detach(),
        }


def cosine_anneal_schedule(
    step: int,
    total_steps: int,
    start_val: float,
    end_val: float,
    warmup_frac: float = 0.0,
) -> float:
    """Cosine annealing schedule with optional flat initial phase (`warmup_frac`).

    Useful for:
    - Annealing `tau_bid` from 2.0 -> 0.5 smoothly across training.
    - Keeping `beta_balance` active for the first 30% epochs (`warmup_frac=0.3`),
      then cosine-decaying cleanly to 0.0.
    """
    if total_steps <= 1:
        return end_val
    progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
    if progress <= warmup_frac:
        return start_val
    denom = max(1.0 - warmup_frac, 1e-8)
    adj = (progress - warmup_frac) / denom
    return end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * adj))


def linear_anneal_schedule(
    step: int,
    total_steps: int,
    start_val: float,
    end_val: float,
) -> float:
    """Linear annealing schedule from `start_val` to `end_val`."""
    if total_steps <= 1:
        return end_val
    progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return start_val + (end_val - start_val) * progress

"""Exact differentiable operations for Executive-Bidding Networks (EBN).

Implements:
- Exact Sparsemax projection onto the probability simplex with closed-form
  subgradient (Martins & Astudillo, ICML 2016) and optional knockout masking.
- Truncated geometric halting prior & PonderNet halting distribution p(t).
- Exact KL divergence for PonderNet regularization.
- Normalized specialist usage entropy diagnostic.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor


class SparsemaxFunction(torch.autograd.Function):
    """Exact Euclidean projection onto the probability simplex along `dim`.

    Forward computes:
        p = argmin_{p in Delta^{K-1}} 0.5 * ||p - z||_2^2
          = max(z - tau(z), 0)

    Backward computes the exact Jacobian-vector product on the active support
    S = {i : p_i > 0}:
        (J^T g)_i = 1[i in S] * (g_i - (1 / |S|) * sum_{j in S} g_j)

    In particular, whenever p_i == 0, the gradient w.r.t. z_i is identically 0.
    """

    @staticmethod
    def forward(ctx, logits: Tensor, dim: int = -1) -> Tensor:
        dim = dim if dim >= 0 else logits.ndim + dim
        # Numerical stability: sparsemax is shift-invariant (sparsemax(z + c) = sparsemax(z))
        # Handle any -inf entries (e.g. knocked-out specialists) cleanly.
        is_finite = torch.isfinite(logits)
        safe_max = torch.where(
            is_finite,
            logits,
            torch.full_like(logits, float("-inf")),
        ).max(dim=dim, keepdim=True).values
        safe_max = torch.where(torch.isfinite(safe_max), safe_max, torch.zeros_like(safe_max))
        z = logits - safe_max

        # Sort in descending order along `dim`
        z_sorted, _ = torch.sort(z, dim=dim, descending=True)

        # Build 1..K broadcastable range
        k_size = logits.size(dim)
        shape = [1] * logits.ndim
        shape[dim] = k_size
        range_k = torch.arange(1, k_size + 1, device=logits.device, dtype=logits.dtype).view(shape)

        # Replace -inf with 0 for cumulative sums while masking them out of support
        z_sorted_finite = torch.isfinite(z_sorted)
        z_sorted_safe = torch.where(z_sorted_finite, z_sorted, torch.zeros_like(z_sorted))
        z_cumsum = torch.cumsum(z_sorted_safe, dim=dim)

        # Support criterion: 1 + k * z_(k) > sum_{j<=k} z_(j)
        support = z_sorted_finite & ((1.0 + range_k * z_sorted_safe) > z_cumsum)
        k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)

        # Gather cumulative sum at index k_z - 1
        gather_idx = (k_z - 1).long()
        tau_sum = torch.gather(z_cumsum, dim=dim, index=gather_idx)
        tau = (tau_sum - 1.0) / k_z.to(logits.dtype)

        # Project with exact IEEE-754 zeros outside active support
        output = torch.where(is_finite, (z - tau).clamp(min=0.0), torch.zeros_like(z))

        # Edge case: if all entries were non-finite, output zeros safely
        all_nonfinite = ~is_finite.any(dim=dim, keepdim=True)
        if all_nonfinite.any():
            output = torch.where(all_nonfinite, torch.zeros_like(output), output)

        ctx.dim = dim
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tuple[Tensor, None]:
        (output,) = ctx.saved_tensors
        dim = ctx.dim

        support_mask = (output > 0).to(grad_output.dtype)
        support_size = support_mask.sum(dim=dim, keepdim=True).clamp(min=1.0)

        masked_grad = support_mask * grad_output
        mean_grad = masked_grad.sum(dim=dim, keepdim=True) / support_size
        grad_input = support_mask * (grad_output - mean_grad)
        return grad_input, None


def sparsemax(
    logits: Tensor,
    dim: int = -1,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Apply exact differentiable Sparsemax along `dim`.

    Args:
        logits: Unnormalized arbitration scores of arbitrary shape (..., K, ...).
        dim: Dimension along which to project onto the simplex.
        mask: Optional boolean tensor broadcastable to `logits` where True keeps
            an entry active and False forces it to exact 0.0 (e.g., specialist knockout).
    """
    if mask is not None:
        if mask.dtype != torch.bool:
            mask = mask.bool()
        logits = logits.masked_fill(~mask, float("-inf"))
    return SparsemaxFunction.apply(logits, dim)


def truncated_geometric_prior(
    max_steps: int,
    lambda_prior: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute exact tail-lumped truncated geometric prior q(t) for t = 1..T_max.

    Definition:
        q(t)     = (1 - lambda_p)^{t - 1} * lambda_p,  for t = 1, ..., T_max - 1
        q(T_max) = (1 - lambda_p)^{T_max - 1}

    Properties:
        - sum_{t=1}^{T_max} q(t) == 1 identically.
        - Matches `compute_halting_distribution` identically when lambda_t == lambda_p
          for all t < T_max, so KL(p || q) == 0 at exact prior match.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if not (0.0 < lambda_prior < 1.0):
        raise ValueError(f"lambda_prior must be in (0, 1), got {lambda_prior}")

    if max_steps == 1:
        return torch.ones(1, device=device, dtype=dtype)

    steps = torch.arange(max_steps - 1, device=device, dtype=dtype)
    survival = (1.0 - lambda_prior) ** steps
    head = survival * lambda_prior
    tail = torch.tensor([(1.0 - lambda_prior) ** (max_steps - 1)], device=device, dtype=dtype)
    return torch.cat([head, tail], dim=0)


def compute_halting_distribution(
    halting_probs: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Compute truncated PonderNet halting distribution p(t) from step probabilities lambda_t.

    Args:
        halting_probs: Tensor of shape (B, T_max) with values in (0, 1).
            Note: the last entry halting_probs[:, -1] is unused because any remaining
            survival mass halts deterministically at step T_max.

    Returns:
        p_halt: Tensor of shape (B, T_max) with sum_t p_halt[:, t] == 1 identically.
        expected_steps: Tensor of shape (B,) equal to sum_{t=1}^{T_max} t * p_halt[:, t-1].
    """
    if halting_probs.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, T_max), got shape {tuple(halting_probs.shape)}")

    batch_size, max_steps = halting_probs.shape
    if max_steps == 1:
        p_halt = torch.ones((batch_size, 1), device=halting_probs.device, dtype=halting_probs.dtype)
        expected_steps = torch.ones(batch_size, device=halting_probs.device, dtype=halting_probs.dtype)
        return p_halt, expected_steps

    p_list = []
    survival = torch.ones(batch_size, device=halting_probs.device, dtype=halting_probs.dtype)
    for t in range(max_steps - 1):
        lam_t = halting_probs[:, t]
        p_t = survival * lam_t
        p_list.append(p_t)
        survival = survival * (1.0 - lam_t)
    # Remaining survival probability halts at final step T_max
    p_list.append(survival)

    p_halt = torch.stack(p_list, dim=-1)
    step_indices = torch.arange(
        1, max_steps + 1, device=halting_probs.device, dtype=halting_probs.dtype
    )
    expected_steps = (p_halt * step_indices.unsqueeze(0)).sum(dim=-1)
    return p_halt, expected_steps


def ponder_kl_divergence(
    p_halt: Tensor,
    lambda_prior: float,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> Tensor:
    """Compute exact KL(p_halt || q_prior) for PonderNet regularization.

    Uses zero-safe log evaluation so that:
        - KL >= 0 for all valid distributions p_halt on Delta^{T_max - 1}
        - KL == 0.0 identically when p_halt == q_prior
    """
    max_steps = p_halt.size(-1)
    q = truncated_geometric_prior(
        max_steps=max_steps,
        lambda_prior=lambda_prior,
        device=p_halt.device,
        dtype=p_halt.dtype,
    ).unsqueeze(0)

    # Exact 0 * log(0) = 0 handling without distorting non-zero entries
    p_safe = torch.where(p_halt > 0, p_halt.clamp(min=eps), torch.ones_like(p_halt))
    q_safe = q.clamp(min=eps)
    kl_terms = torch.where(
        p_halt > 0,
        p_halt * (torch.log(p_safe) - torch.log(q_safe)),
        torch.zeros_like(p_halt),
    )
    kl_per_sample = kl_terms.sum(dim=-1)

    if reduction == "none":
        return kl_per_sample
    if reduction == "sum":
        return kl_per_sample.sum()
    if reduction == "mean":
        return kl_per_sample.mean()
    raise ValueError(f"Unknown reduction: {reduction}")


def normalized_usage_entropy(
    weights: Tensor,
    p_halt: Optional[Tensor] = None,
    eps: float = 1e-12,
) -> Tensor:
    """Compute normalized specialist usage entropy H(w_bar) / log(K) in [0, 1].

    Args:
        weights: Tensor of shape (B, T, K) or (..., K) summing to 1 along the last dim.
        p_halt: Optional halting distribution (B, T). If provided when `weights` is 3D,
            weights steps by `p_halt` so halted trajectories reflect actual expected usage.
    """
    num_specialists = weights.size(-1)
    if num_specialists <= 1:
        return torch.tensor(0.0, device=weights.device, dtype=weights.dtype)

    if p_halt is not None and weights.ndim == 3:
        # Expected usage per sample: sum_t p_halt[b, t] * weights[b, t, k]
        w_sample = (weights * p_halt.unsqueeze(-1)).sum(dim=1)
        w_bar = w_sample.mean(dim=0)
    else:
        reduce_dims = tuple(range(weights.ndim - 1))
        w_bar = weights.mean(dim=reduce_dims)

    w_bar = w_bar / w_bar.sum().clamp(min=eps)
    w_safe = torch.where(w_bar > 0, w_bar.clamp(min=eps), torch.ones_like(w_bar))
    entropy = -torch.where(w_bar > 0, w_bar * torch.log(w_safe), torch.zeros_like(w_bar)).sum()
    max_entropy = torch.log(torch.tensor(float(num_specialists), device=weights.device, dtype=weights.dtype))
    return entropy / max_entropy

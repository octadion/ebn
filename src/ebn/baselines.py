"""Strong, fair, iso-parameter baselines for EBN benchmarking.

Implements:
- V0: `StaticResMLP` (vector/tabular/1D/physics/vision-features),
      `StaticTransformer` (Suite 1A sequence-of-operators),
      `StaticGridNet` (Suite 1B 1D Prefix Sum & 2D Maze).
- MoE: `TopKMoE` (Static open-loop Top-k MoE with Switch load-balancing loss & knockout hook).
- V1: `BlindLoopedNet` & `BlindLoopedGridNet` (weight-tied shared block, fixed T iterations).
- PonderNet: `PonderNetBaseline` & `PonderNetGridBaseline` (adaptive halting without specialists/bidding).
- RIMs: `RIMsBaseline` (Recurrent Independent Mechanisms, Goyal et al., ICLR 2021).
- KAN: `SplineKANBaseline` (pure-PyTorch cubic B-spline KAN, Liu et al., ICLR 2025, with honest FLOPs).
- `match_param_budget` & `build_iso_param_models`: Exact iso-parameter (±5%) model factory.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ebn.model import (
    BatchedLocalSpecialists,
    EBNConfig,
    ExecutiveBiddingNetwork,
    GridEBN,
    GridEBNConfig,
    LocalSpecialist,
    _logit,
    _safe_num_groups,
)
from ebn.ops import compute_halting_distribution, normalized_usage_entropy, sparsemax
from ebn.utils import count_parameters


# ============================================================================
# V0: Static Baselines (ResMLP, Transformer, Grid ConvNet)
# ============================================================================


class _ResMLPBlock(nn.Module):
    def __init__(self, width: int, expansion: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * expansion)
        self.fc2 = nn.Linear(width * expansion, width)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class StaticResMLP(nn.Module):
    """V0: Static Pre-LN Residual MLP baseline."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        width: int = 96,
        depth: int = 3,
        expansion: int = 2,
        step_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.step_input_dim = step_input_dim
        self.in_proj = nn.Linear(input_dim, width)
        self.step_proj = nn.Linear(step_input_dim, width) if step_input_dim > 0 else None
        self.blocks = nn.ModuleList([_ResMLPBlock(width, expansion) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, output_dim)

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        h = self.in_proj(x)
        if self.step_proj is not None and step_inputs is not None:
            # Bag-of-steps summary for purely static non-recurrent MLP
            h = h + self.step_proj(step_inputs).mean(dim=1)
        for blk in self.blocks:
            h = blk(h)
        preds = self.readout(self.final_norm(h))
        b = x.size(0)
        return {
            "preds": preds,
            "step_preds": preds.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
        }


class StaticTransformer(nn.Module):
    """V0-Seq: Fixed-depth Transformer encoder over [x_token, op_1, ..., op_L] (Suite 1A).

    Uses sinusoidal positional encodings (no hard max-length table) so it accepts
    arbitrary test lengths L_test > L_train while remaining fixed-depth open-loop.
    """

    def __init__(
        self,
        input_dim: int,
        step_input_dim: int,
        output_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.x_proj = nn.Linear(input_dim, d_model)
        self.step_proj = nn.Linear(step_input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * ff_mult,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

    @staticmethod
    def _sinusoidal_pe(seq_len: int, d_model: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=dtype) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros((1, seq_len, d_model), device=device, dtype=dtype)
        pe[0, :, 0::2] = torch.sin(pos * div)
        if d_model % 2 == 1:
            pe[0, :, 1::2] = torch.cos(pos * div[:-1])
        else:
            pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        x_tok = self.x_proj(x).unsqueeze(1)  # (B, 1, D)
        if step_inputs is not None:
            s_toks = self.step_proj(step_inputs)  # (B, L, D)
            tokens = torch.cat([x_tok, s_toks], dim=1)
        else:
            tokens = x_tok
        pe = self._sinusoidal_pe(tokens.size(1), self.d_model, x.device, x.dtype)
        h = self.encoder(tokens + pe)
        # Pool final token
        preds = self.readout(self.norm(h[:, -1]))
        b = x.size(0)
        return {
            "preds": preds,
            "step_preds": preds.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
        }


# ============================================================================
# MoE: Static Open-Loop Top-k Mixture of Experts
# ============================================================================


class _TopKMoELayer(nn.Module):
    """Vectorized Top-k MoE layer (fused batched expert GEMMs + exact FLOP accounting)."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        expert_hidden_dim: int,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.expert_hidden_dim = expert_hidden_dim
        self.top_k = min(top_k, num_experts)
        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, num_experts)

        self.exp_w1 = nn.Parameter(torch.empty(num_experts, expert_hidden_dim, d_model))
        self.exp_b1 = nn.Parameter(torch.empty(num_experts, expert_hidden_dim))
        self.exp_w2 = nn.Parameter(torch.empty(num_experts, d_model, expert_hidden_dim))
        self.exp_b2 = nn.Parameter(torch.empty(num_experts, d_model))
        b1 = 1.0 / math.sqrt(d_model)
        b2 = 1.0 / math.sqrt(expert_hidden_dim)
        nn.init.uniform_(self.exp_w1, -b1, b1)
        nn.init.uniform_(self.exp_b1, -b1, b1)
        nn.init.uniform_(self.exp_w2, -b2, b2)
        nn.init.uniform_(self.exp_b2, -b2, b2)
        self._last_extra_flops: int = 0

    def reset_flops(self) -> None:
        self._last_extra_flops = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def forward(
        self,
        x: Tensor,
        active_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        b = x.size(0)
        h = self.norm(x)
        logits = self.router(h)  # (B, K)
        if active_mask is not None:
            logits = logits.masked_fill(~active_mask, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            probs = torch.where(active_mask, probs, torch.zeros_like(probs))
            k_eff = min(self.top_k, int(active_mask[0].sum().item()))
        else:
            probs = F.softmax(logits, dim=-1)
            k_eff = self.top_k

        if k_eff <= 0:
            weights = torch.zeros_like(probs)
            return x, weights, logits.new_zeros(())

        topk_vals, topk_idx = torch.topk(logits, k=k_eff, dim=-1)
        topk_w = F.softmax(topk_vals, dim=-1)
        weights = torch.zeros_like(probs)
        weights.scatter_(dim=-1, index=topk_idx, src=topk_w)

        h_mid = F.gelu(
            F.linear(
                h,
                self.exp_w1.reshape(self.num_experts * self.expert_hidden_dim, self.d_model),
                self.exp_b1.reshape(-1),
            ).view(b, self.num_experts, self.expert_hidden_dim)
        )
        expert_outs = (
            torch.bmm(h_mid.transpose(0, 1), self.exp_w2.transpose(1, 2)).transpose(0, 1)
            + self.exp_b2.unsqueeze(0)
        )
        self._last_extra_flops += int(
            b * self.num_experts * (
                2 * self.d_model * self.expert_hidden_dim
                + self.expert_hidden_dim
                + 2 * self.expert_hidden_dim * self.d_model
                + self.d_model
            )
        )
        agg = (weights.unsqueeze(-1) * expert_outs).sum(dim=1)

        # Switch-style auxiliary load-balancing loss
        f_k = (weights.detach() > 0).to(x.dtype).mean(dim=0)
        p_k = probs.mean(dim=0)
        aux_loss = float(self.num_experts) * (f_k * p_k).sum()
        return x + agg, weights, aux_loss


class TopKMoE(nn.Module):
    """Static Open-Loop Top-k MoE with Switch load-balancing loss and knockout support."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        num_experts: int = 6,
        expert_hidden_dim: int = 64,
        num_layers: int = 2,
        top_k: int = 2,
        step_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.step_proj = nn.Linear(step_input_dim, d_model) if step_input_dim > 0 else None
        self.layers = nn.ModuleList(
            [_TopKMoELayer(d_model, num_experts, expert_hidden_dim, top_k) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        active_mask: Optional[Tensor] = None
        if knockout_mask is not None:
            if isinstance(knockout_mask, Tensor):
                active_mask = knockout_mask.to(device=x.device, dtype=torch.bool)
                if active_mask.ndim == 1:
                    active_mask = active_mask.unsqueeze(0).expand(b, -1)
            else:
                active_mask = torch.ones((b, self.num_experts), device=x.device, dtype=torch.bool)
                for idx in knockout_mask:
                    active_mask[:, int(idx)] = False

        h = self.encoder(x)
        if self.step_proj is not None and step_inputs is not None:
            h = h + self.step_proj(step_inputs).mean(dim=1)

        weights_list = []
        aux_total = x.new_zeros(())
        for layer in self.layers:
            layer.reset_flops()
            h, w, aux = layer(h, active_mask=active_mask)
            weights_list.append(w)
            aux_total = aux_total + aux

        preds = self.readout(self.final_norm(h))
        return {
            "preds": preds,
            "step_preds": preds.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
            "weights": torch.stack(weights_list, dim=1),
            "aux_balance_loss": aux_total / max(len(self.layers), 1),
        }


class LoopedTopKMoE(nn.Module):
    """Weight-tied Iterative Top-k MoE baseline (analogous to LoopMoE, Chen et al. 2026).

    Combines iterative latent looping with learned linear Top-k MoE routing and Switch
    load-balancing loss, WITHOUT low-rank autoencoder competence sensors, Sparsemax
    manifold isolation, metacognitive executive, FiLM, or adaptive halting.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        num_experts: int = 6,
        expert_hidden_dim: int = 64,
        top_k: int = 2,
        max_steps: int = 6,
        step_input_dim: int = 0,
        use_input_recall: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.max_steps = max_steps

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if step_input_dim > 0:
            self.step_encoder = nn.Linear(step_input_dim, d_model)
            self.eos_step_embed = nn.Parameter(torch.zeros(1, step_input_dim))
            self.step_norm = nn.LayerNorm(d_model)
        else:
            self.step_encoder = None
            self.eos_step_embed = None
            self.step_norm = None

        self.recall_proj = nn.Linear(d_model, d_model) if use_input_recall else None
        self.moe_layer = _TopKMoELayer(d_model, num_experts, expert_hidden_dim, top_k)
        self.workspace_norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)

        active_mask: Optional[Tensor] = None
        if knockout_mask is not None:
            if isinstance(knockout_mask, Tensor):
                active_mask = knockout_mask.to(device=x.device, dtype=torch.bool)
                if active_mask.ndim == 1:
                    active_mask = active_mask.unsqueeze(0).expand(b, -1)
            else:
                active_mask = torch.ones((b, self.num_experts), device=x.device, dtype=torch.bool)
                for idx in knockout_mask:
                    active_mask[:, int(idx)] = False

        z_0 = self.encoder(x)
        z = z_0
        step_preds = []
        weights_list = []
        aux_total = x.new_zeros(())
        self.moe_layer.reset_flops()

        for t in range(t_max):
            z_in = z
            if self.step_encoder is not None and self.step_norm is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    c_step = step_inputs[:, t]
                else:
                    assert self.eos_step_embed is not None
                    c_step = self.eos_step_embed.expand(b, -1)
                z_in = self.step_norm(z_in + self.step_encoder(c_step))
            if self.recall_proj is not None:
                z_in = z_in + self.recall_proj(z_0)

            h_out, w_t, aux_t = self.moe_layer(z_in, active_mask=active_mask)
            delta = h_out - z_in
            z = self.workspace_norm(z + delta)
            step_preds.append(self.readout(z))
            weights_list.append(w_t)
            aux_total = aux_total + aux_t

        step_preds_t = torch.stack(step_preds, dim=1)
        p_halt = torch.zeros((b, t_max), device=x.device, dtype=x.dtype)
        p_halt[:, -1] = 1.0
        return {
            "preds": step_preds_t[:, -1],
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "expected_steps": torch.full((b,), float(t_max), device=x.device, dtype=x.dtype),
            "weights": torch.stack(weights_list, dim=1),
            "aux_balance_loss": aux_total / float(max(t_max, 1)),
        }


class OpenLoopAEMoE(nn.Module):
    """Static 1-Step Open-Loop Autoencoder-Routed MoE (Expert Gate 2017 / Compression is Routing 2025 analogue).

    Uses the exact same low-rank autoencoder competence energy E_k(sg(z)), Sparsemax
    routing, and Amortized-EM / vigilance training as EBN, but executes ONLY a single
    open-loop forward pass (T=1) with NO iterative latent thinking, NO stateful
    executive, NO FiLM modulation, and NO epistemic conflict C_t.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        num_specialists: int = 6,
        bottleneck_dim: int = 4,
        specialist_hidden_dim: int = 64,
        step_input_dim: int = 0,
        tau_bid: float = 0.05,
        bid_noise_std: float = 0.0,
        vigilance_energy: Optional[float] = None,
        maturity_scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_specialists = num_specialists
        self.tau_bid = float(tau_bid)
        self.bid_noise_std = float(bid_noise_std)
        self.vigilance_energy = vigilance_energy
        self.maturity_scale = float(maturity_scale)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.step_proj = nn.Linear(step_input_dim, d_model) if step_input_dim > 0 else None
        self.step_norm = nn.LayerNorm(d_model) if step_input_dim > 0 else None
        self.specialists = BatchedLocalSpecialists(
            num_specialists=num_specialists,
            d_model=d_model,
            bottleneck_dim=bottleneck_dim,
            hidden_dim=specialist_hidden_dim,
            mod_dim=0,
            use_bidding=True,
            use_film=False,
        )
        self.workspace_norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

        self.register_buffer("spec_usage_count", torch.zeros(num_specialists))
        self.register_buffer("virgin_tie_break", torch.linspace(0.0, 0.02, num_specialists))
        self._last_extra_flops: int = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        k_num = self.num_specialists
        active_mask: Optional[Tensor] = None
        if knockout_mask is not None:
            if isinstance(knockout_mask, Tensor):
                active_mask = knockout_mask.to(device=x.device, dtype=torch.bool)
                if active_mask.ndim == 1:
                    active_mask = active_mask.unsqueeze(0).expand(b, -1)
            else:
                active_mask = torch.ones((b, k_num), device=x.device, dtype=torch.bool)
                for idx in knockout_mask:
                    active_mask[:, int(idx)] = False

        z_0 = self.encoder(x)
        if self.step_proj is not None and self.step_norm is not None and step_inputs is not None:
            z_0 = self.step_norm(z_0 + self.step_proj(step_inputs).mean(dim=1))

        self.specialists.reset_flops()
        energies = self.specialists.compute_energies(z_0)  # (B, K)
        deltas = self.specialists.propose_actions(z_0, None)  # (B, K, D)

        e_sg = energies.detach()
        if self.training and self.vigilance_energy is not None:
            rho = (self.spec_usage_count / (self.spec_usage_count + self.maturity_scale)).clamp(0.0, 1.0)
            e_bid = rho.unsqueeze(0) * e_sg + (1.0 - rho).unsqueeze(0) * (
                float(self.vigilance_energy) + self.virgin_tie_break.unsqueeze(0)
            )
        else:
            e_bid = e_sg

        bid_logits = -e_bid / max(self.tau_bid, 1e-4)
        if self.bid_noise_std > 0.0 and self.training:
            bid_logits = bid_logits + torch.randn_like(bid_logits) * self.bid_noise_std

        if active_mask is not None:
            u_val = e_sg.masked_fill(~active_mask, float("inf")).min(dim=-1).values
        else:
            u_val = e_sg.min(dim=-1).values

        w = sparsemax(bid_logits, dim=-1, mask=active_mask)
        if self.training and self.vigilance_energy is not None and active_mask is None:
            self.spec_usage_count.add_(w.detach().pow(2).mean(dim=0))

        agg = (w.unsqueeze(-1) * deltas).sum(dim=1)
        z_1 = self.workspace_norm(z_0 + agg)
        preds = self.readout(z_1)

        self._last_extra_flops = int(b * (k_num * 3 * self.d_model + 2 * k_num * self.d_model + self.d_model))
        w_seq = w.unsqueeze(1)
        return {
            "preds": preds,
            "step_preds": preds.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
            "weights": w_seq,
            "energies": energies.unsqueeze(1),
            "arb_logits": bid_logits.unsqueeze(1),
            "u_final": u_val,
            "usage_entropy": normalized_usage_entropy(w_seq),
        }


class TRMRecursiveNet(nn.Module):
    """Tiny Recursive Model baseline (analogous to TRM, Jolicoeur-Martineau, Oct 2025, arXiv:2510.04871).

    Maintains two persistent latent representations — an answer state `y_t` and a latent
    reasoning scratchpad `z_t` — updated recursively by a single tiny weight-tied 2-layer
    residual network (`n_inner=2` latent refinements `z <- net(x + y + z)` followed by
    an answer refinement `y <- net(y + z)` per outer step). Monolithic (no modular
    specialists, no competence bidding, no Sparsemax isolation, no metacognitive signals).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        hidden_dim: int = 192,
        max_steps: int = 6,
        n_inner: int = 2,
        step_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        self.n_inner = n_inner

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if step_input_dim > 0:
            self.step_encoder = nn.Linear(step_input_dim, d_model)
            self.eos_step_embed = nn.Parameter(torch.zeros(1, step_input_dim))
            self.step_norm = nn.LayerNorm(d_model)
        else:
            self.step_encoder = None
            self.eos_step_embed = None
            self.step_norm = None

        self.z_init = nn.Parameter(torch.zeros(1, d_model))
        self.y_init = nn.Parameter(torch.zeros(1, d_model))

        # Single tiny shared 2-layer residual MLP with LayerScale stability across deep recursion
        self.core_norm = nn.LayerNorm(d_model)
        self.core_fc1 = nn.Linear(d_model, hidden_dim)
        self.core_fc2 = nn.Linear(hidden_dim, d_model)
        nn.init.normal_(self.core_fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.core_fc2.bias)
        self.gamma_z = nn.Parameter(torch.full((d_model,), 0.2))
        self.gamma_y = nn.Parameter(torch.full((d_model,), 0.2))
        self.state_norm_z = nn.LayerNorm(d_model)
        self.state_norm_y = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

    def _core_mlp(self, h: Tensor) -> Tensor:
        return self.core_fc2(F.gelu(self.core_fc1(self.core_norm(h))))

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)

        x_enc = self.encoder(x)
        y = x_enc + self.y_init.expand(b, -1)
        z = self.z_init.expand(b, -1)

        step_preds: List[Tensor] = []
        for t in range(t_max):
            if self.step_encoder is not None and self.step_norm is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    c_step = step_inputs[:, t]
                else:
                    assert self.eos_step_embed is not None
                    c_step = self.eos_step_embed.expand(b, -1)
                x_step = self.step_norm(self.step_encoder(c_step))
            else:
                x_step = x_enc

            # TRM inner latent reasoning cycles with LayerScale stability
            for _ in range(self.n_inner):
                z = self.state_norm_z(z + self.gamma_z * self._core_mlp(x_step + y + z))
            # TRM answer refinement step
            y = self.state_norm_y(y + self.gamma_y * self._core_mlp(y + z))
            step_preds.append(self.readout(y))

        step_preds_t = torch.stack(step_preds, dim=1)
        p_halt = torch.zeros((b, t_max), device=x.device, dtype=x.dtype)
        p_halt[:, -1] = 1.0
        return {
            "preds": step_preds_t[:, -1],
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "expected_steps": torch.full((b,), float(t_max), device=x.device, dtype=x.dtype),
        }


# ============================================================================
# V1: Blind Looped Network (Weight-Tied, Fixed T Iterations)
# ============================================================================


class BlindLoopedNet(nn.Module):
    """V1: Weight-tied shared residual block looped for fixed T iterations."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 96,
        hidden_dim: int = 192,
        max_steps: int = 6,
        step_input_dim: int = 0,
        use_input_recall: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if step_input_dim > 0:
            self.step_encoder = nn.Linear(step_input_dim, d_model)
            self.eos_step_embed = nn.Parameter(torch.zeros(1, step_input_dim))
            self.step_norm = nn.LayerNorm(d_model)
        else:
            self.step_encoder = None
            self.eos_step_embed = None
            self.step_norm = None

        self.recall_proj = nn.Linear(d_model, d_model) if use_input_recall else None
        self.block = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.workspace_norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, output_dim)

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)
        z_0 = self.encoder(x)
        z = z_0
        step_preds = []
        for t in range(t_max):
            z_in = z
            if self.step_encoder is not None and self.step_norm is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    c_step = step_inputs[:, t]
                else:
                    assert self.eos_step_embed is not None
                    c_step = self.eos_step_embed.expand(b, -1)
                z_in = self.step_norm(z_in + self.step_encoder(c_step))
            if self.recall_proj is not None:
                z_in = z_in + self.recall_proj(z_0)
            z = self.workspace_norm(z + self.block(z_in))
            step_preds.append(self.readout(z))

        step_preds_t = torch.stack(step_preds, dim=1)
        p_halt = torch.zeros((b, t_max), device=x.device, dtype=x.dtype)
        p_halt[:, -1] = 1.0
        return {
            "preds": step_preds_t[:, -1],
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "expected_steps": torch.full((b,), float(t_max), device=x.device, dtype=x.dtype),
        }


# ============================================================================
# PonderNet Baseline (Weight-Tied Adaptive Halting without Specialists/Bidding)
# ============================================================================


class PonderNetBaseline(nn.Module):
    """PonderNet baseline: weight-tied recurrent block with probabilistic halting."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 96,
        hidden_dim: int = 192,
        max_steps: int = 6,
        lambda_prior: float = 0.25,
        step_input_dim: int = 0,
        use_input_recall: bool = False,
        halt_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        self.lambda_prior = lambda_prior
        self.halt_threshold = halt_threshold

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if step_input_dim > 0:
            self.step_encoder = nn.Linear(step_input_dim, d_model)
            self.eos_step_embed = nn.Parameter(torch.zeros(1, step_input_dim))
            self.step_norm = nn.LayerNorm(d_model)
        else:
            self.step_encoder = None
            self.eos_step_embed = None
            self.step_norm = None

        self.recall_proj = nn.Linear(d_model, d_model) if use_input_recall else None
        self.block = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.workspace_norm = nn.LayerNorm(d_model)
        self.halt_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.halt_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_head.bias, _logit(lambda_prior))
        self.readout = nn.Linear(d_model, output_dim)

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        early_exit: bool = False,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)
        z_0 = self.encoder(x)
        z = z_0

        step_preds = []
        lam_list = []
        survival_run = torch.ones(b, device=x.device, dtype=x.dtype)
        halted_flags = torch.zeros(b, device=x.device, dtype=torch.bool)
        halted_step = torch.full((b,), t_max, device=x.device, dtype=torch.long)
        steps_executed = 0

        for t in range(t_max):
            steps_executed += 1
            z_in = z
            if self.step_encoder is not None and self.step_norm is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    c_step = step_inputs[:, t]
                else:
                    assert self.eos_step_embed is not None
                    c_step = self.eos_step_embed.expand(b, -1)
                z_in = self.step_norm(z_in + self.step_encoder(c_step))
            if self.recall_proj is not None:
                z_in = z_in + self.recall_proj(z_0)

            z = self.workspace_norm(z + self.block(z_in))
            lam_t = torch.sigmoid(self.halt_head(z)).squeeze(-1)
            step_preds.append(self.readout(z))
            lam_list.append(lam_t)

            if t < t_max - 1:
                survival_run = survival_run * (1.0 - lam_t.detach())
                newly = (~halted_flags) & ((1.0 - survival_run) >= self.halt_threshold)
                halted_step = torch.where(newly, torch.full_like(halted_step, t + 1), halted_step)
                halted_flags = halted_flags | newly
            else:
                halted_step = torch.where(~halted_flags, torch.full_like(halted_step, t + 1), halted_step)
                halted_flags = torch.ones_like(halted_flags)

            if early_exit and (not self.training) and bool(halted_flags.all()):
                break

        step_preds_t = torch.stack(step_preds, dim=1)
        halting_probs = torch.stack(lam_list, dim=1)
        p_halt, expected_steps = compute_halting_distribution(halting_probs)

        halted_step = halted_step.clamp(min=1, max=steps_executed)
        batch_idx = torch.arange(b, device=x.device)
        pred_expected = (p_halt.unsqueeze(-1) * step_preds_t).sum(dim=1)
        pred_halted = step_preds_t[batch_idx, halted_step - 1]
        return {
            "preds": pred_halted if (early_exit and not self.training) else pred_expected,
            "pred_expected": pred_expected,
            "pred_halted": pred_halted,
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "halting_probs": halting_probs,
            "expected_steps": expected_steps,
            "halted_step": halted_step,
        }


# ============================================================================
# RIMs Baseline (Recurrent Independent Mechanisms, Goyal et al., ICLR 2021)
# ============================================================================


class RIMsBaseline(nn.Module):
    """Recurrent Independent Mechanisms (Goyal et al., ICLR 2021).

    K independent GRU mechanisms compete for input via key-query attention against a
    null input token; Top-k_active winners update their private states and communicate
    sparsely via multi-head self-attention.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_modules: int = 6,
        module_dim: int = 24,
        k_active: int = 3,
        max_steps: int = 6,
        step_input_dim: int = 0,
        comm_heads: int = 2,
    ) -> None:
        super().__init__()
        self.num_modules = num_modules
        self.module_dim = module_dim
        self.k_active = min(k_active, num_modules)
        self.max_steps = max_steps

        # Input & null tokens projected to module_dim
        self.in_proj = nn.Linear(input_dim, module_dim)
        self.step_proj = nn.Linear(step_input_dim, module_dim) if step_input_dim > 0 else None
        self.eos_step_embed = (
            nn.Parameter(torch.zeros(1, step_input_dim)) if step_input_dim > 0 else None
        )
        self.null_token = nn.Parameter(torch.zeros(1, 1, module_dim))

        # Input competition key/query/value projections
        self.in_q = nn.Linear(module_dim, module_dim)
        self.in_k = nn.Linear(module_dim, module_dim)
        self.in_v = nn.Linear(module_dim, module_dim)

        # K independent private GRU dynamics
        self.cells = nn.ModuleList([nn.GRUCell(module_dim, module_dim) for _ in range(num_modules)])

        # Inter-module sparse communication attention
        heads = comm_heads if (module_dim % comm_heads == 0) else 1
        self.comm_attn = nn.MultiheadAttention(
            embed_dim=module_dim, num_heads=heads, dropout=0.0, batch_first=True
        )
        self.comm_norm = nn.LayerNorm(module_dim)

        self.readout = nn.Linear(num_modules * module_dim, output_dim)
        self._last_extra_flops: int = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        k_num = self.num_modules
        d_m = self.module_dim
        t_max = self.max_steps if max_steps is None else int(max_steps)

        x_tok = self.in_proj(x).unsqueeze(1)  # (B, 1, d_m)
        null_tok = self.null_token.expand(b, 1, d_m)

        # Initialize K module states
        h = torch.zeros((b, k_num, d_m), device=x.device, dtype=x.dtype)
        step_preds = []
        weights_list = []
        extra_flops = 0

        scale = 1.0 / math.sqrt(float(d_m))
        for t in range(t_max):
            if self.step_proj is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    s_tok = self.step_proj(step_inputs[:, t]).unsqueeze(1)
                else:
                    assert self.eos_step_embed is not None
                    s_tok = self.step_proj(self.eos_step_embed.expand(b, -1)).unsqueeze(1)
                inp_tokens = torch.cat([null_tok, x_tok, s_tok], dim=1)  # (B, 3, d_m)
            else:
                inp_tokens = torch.cat([null_tok, x_tok], dim=1)  # (B, 2, d_m)

            # Input competition: modules query input + null tokens
            q = self.in_q(h)                  # (B, K, d_m)
            k_mat = self.in_k(inp_tokens)     # (B, M, d_m)
            v_mat = self.in_v(inp_tokens)     # (B, M, d_m)
            attn_logits = torch.bmm(q, k_mat.transpose(1, 2)) * scale  # (B, K, M)
            attn_probs = F.softmax(attn_logits, dim=-1)
            attended_in = torch.bmm(attn_probs, v_mat)  # (B, K, d_m)
            m_tok = inp_tokens.size(1)
            extra_flops += b * (4 * k_num * m_tok * d_m + 5 * k_num * m_tok)

            # Competition score = total attention allocated to real input (1 - p_null)
            comp_scores = 1.0 - attn_probs[:, :, 0]  # (B, K)
            _, topk_idx = torch.topk(comp_scores, k=self.k_active, dim=-1)
            active_mask = torch.zeros((b, k_num), device=x.device, dtype=x.dtype)
            active_mask.scatter_(1, topk_idx, 1.0)
            weights_list.append(active_mask / float(self.k_active))

            # Independent GRU transition for each module, gated by Top-k activation
            h_cand = torch.stack(
                [self.cells[i](attended_in[:, i], h[:, i]) for i in range(k_num)],
                dim=1,
            )
            h_updated = active_mask.unsqueeze(-1) * h_cand + (1.0 - active_mask.unsqueeze(-1)) * h

            # Sparse communication among modules (only active modules absorb broadcast)
            comm_out, _ = self.comm_attn(h_updated, h_updated, h_updated, need_weights=False)
            h = self.comm_norm(h_updated + active_mask.unsqueeze(-1) * comm_out)

            step_preds.append(self.readout(h.reshape(b, k_num * d_m)))

        self._last_extra_flops = int(extra_flops)
        step_preds_t = torch.stack(step_preds, dim=1)
        p_halt = torch.zeros((b, t_max), device=x.device, dtype=x.dtype)
        p_halt[:, -1] = 1.0
        return {
            "preds": step_preds_t[:, -1],
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "expected_steps": torch.full((b,), float(t_max), device=x.device, dtype=x.dtype),
            "weights": torch.stack(weights_list, dim=1),
        }


# ============================================================================
# KAN Baseline (Pure-PyTorch Cubic B-Spline KAN for Suite 2A, Liu et al. 2025)
# ============================================================================


class KANLinear(nn.Module):
    """Pure-PyTorch B-spline KAN layer with explicit FLOP accounting (Yu et al., 2024)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-1.5, 1.5),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.num_basis = grid_size + spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        )
        self.register_buffer("grid", grid.unsqueeze(0).expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, self.num_basis))
        self.bias = nn.Parameter(torch.zeros(out_features))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.05)
        self._last_extra_flops: int = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def b_splines(self, x: Tensor) -> Tensor:
        """Compute Cox-de Boor B-spline basis of shape (B, in_features, grid_size + spline_order)."""
        x_exp = x.unsqueeze(-1)  # (B, in_f, 1)
        grid = self.grid.unsqueeze(0)  # (1, in_f, G + 2k + 1)
        bases = ((x_exp >= grid[:, :, :-1]) & (x_exp < grid[:, :, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            denom1 = (grid[:, :, k:-1] - grid[:, :, : -(k + 1)]).clamp(min=1e-8)
            denom2 = (grid[:, :, k + 1 :] - grid[:, :, 1:-k]).clamp(min=1e-8)
            term1 = ((x_exp - grid[:, :, : -(k + 1)]) / denom1) * bases[:, :, :-1]
            term2 = ((grid[:, :, k + 1 :] - x_exp) / denom2) * bases[:, :, 1:]
            bases = term1 + term2
        return bases

    def forward(self, x: Tensor) -> Tensor:
        b = x.size(0)
        base_out = F.linear(F.silu(x), self.base_weight, self.bias)
        splines = self.b_splines(x)  # (B, in_f, num_basis)
        spline_out = F.linear(
            splines.reshape(b, -1),
            self.spline_weight.reshape(self.out_features, -1),
        )
        # Honest FLOP accounting: SiLU + base matmul + Cox-de Boor recursion + spline matmul
        base_flops = 2 * b * self.in_features * self.out_features + 4 * b * self.in_features
        basis_flops = b * self.in_features * self.spline_order * (self.grid_size + self.spline_order) * 8
        spline_flops = 2 * b * (self.in_features * self.num_basis) * self.out_features
        self._last_extra_flops = int(base_flops + basis_flops + spline_flops + b * self.out_features)
        return base_out + spline_out


class SplineKANBaseline(nn.Module):
    """Multi-layer B-Spline KAN baseline for Suite 2A 1D continual regression."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (16, 16),
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-1.5, 1.5),
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        self.layers = nn.ModuleList(
            [
                KANLinear(dims[i], dims[i + 1], grid_size=grid_size, spline_order=spline_order, grid_range=grid_range)
                for i in range(len(dims) - 1)
            ]
        )

    def forward(self, x: Tensor, **kwargs) -> Dict[str, Tensor]:
        h = x
        for layer in self.layers:
            h = layer(h)
        b = x.size(0)
        return {
            "preds": h,
            "step_preds": h.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
        }


# ============================================================================
# Grid Baselines for Suite 1B (Prefix Sum 1D & 2D Maze Extrapolation)
# ============================================================================


class _ConvResBlock(nn.Module):
    def __init__(self, spatial_dims: int, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        pad = kernel_size // 2
        self.norm = nn.GroupNorm(num_groups=_safe_num_groups(channels, 8), num_channels=channels)
        self.conv1 = conv_cls(channels, channels, kernel_size=kernel_size, padding=pad)
        self.conv2 = conv_cls(channels, channels, kernel_size=kernel_size, padding=pad)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.conv1(self.norm(x)))
        return x + self.conv2(h)


class StaticGridNet(nn.Module):
    """V0-Grid: Fixed-depth 1D/2D residual ConvNet baseline (Suite 1B)."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        channels: int = 64,
        depth: int = 6,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        pad = kernel_size // 2
        self.encoder = nn.Sequential(
            conv_cls(in_channels, channels, kernel_size=kernel_size, padding=pad),
            nn.GroupNorm(num_groups=_safe_num_groups(channels, 8), num_channels=channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_ConvResBlock(spatial_dims, channels, kernel_size) for _ in range(depth)])
        self.readout = conv_cls(channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, **kwargs) -> Dict[str, Tensor]:
        h = self.encoder(x)
        for blk in self.blocks:
            h = blk(h)
        preds = self.readout(h)
        b = x.size(0)
        return {
            "preds": preds,
            "step_preds": preds.unsqueeze(1),
            "p_halt": torch.ones((b, 1), device=x.device, dtype=x.dtype),
            "expected_steps": torch.ones(b, device=x.device, dtype=x.dtype),
        }


class BlindLoopedGridNet(nn.Module):
    """V1-Grid (Deep Thinking style): weight-tied Conv1d/Conv2d block with input recall."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        channels: int = 96,
        max_steps: int = 12,
        kernel_size: int = 3,
        use_input_recall: bool = True,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        pad = kernel_size // 2
        self.encoder = nn.Sequential(
            conv_cls(in_channels, channels, kernel_size=kernel_size, padding=pad),
            nn.GroupNorm(num_groups=_safe_num_groups(channels, 8), num_channels=channels),
            nn.GELU(),
        )
        self.recall_proj = conv_cls(channels, channels, kernel_size=1) if use_input_recall else None
        self.block = _ConvResBlock(spatial_dims, channels, kernel_size)
        self.readout = conv_cls(channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, max_steps: Optional[int] = None, **kwargs) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)
        z_0 = self.encoder(x)
        z = z_0
        step_preds = []
        for _ in range(t_max):
            z_in = z + self.recall_proj(z_0) if self.recall_proj is not None else z
            z = self.block(z_in)
            step_preds.append(self.readout(z))

        step_preds_t = torch.stack(step_preds, dim=1)
        p_halt = torch.zeros((b, t_max), device=x.device, dtype=x.dtype)
        p_halt[:, -1] = 1.0
        return {
            "preds": step_preds_t[:, -1],
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "expected_steps": torch.full((b,), float(t_max), device=x.device, dtype=x.dtype),
        }


class PonderNetGridBaseline(nn.Module):
    """PonderNet-Grid: weight-tied Conv1d/Conv2d block with spatial-pooled PonderNet halting."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        channels: int = 96,
        max_steps: int = 12,
        kernel_size: int = 3,
        lambda_prior: float = 0.15,
        use_input_recall: bool = True,
        halt_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.max_steps = max_steps
        self.halt_threshold = halt_threshold
        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        pad = kernel_size // 2
        self.encoder = nn.Sequential(
            conv_cls(in_channels, channels, kernel_size=kernel_size, padding=pad),
            nn.GroupNorm(num_groups=_safe_num_groups(channels, 8), num_channels=channels),
            nn.GELU(),
        )
        self.recall_proj = conv_cls(channels, channels, kernel_size=1) if use_input_recall else None
        self.block = _ConvResBlock(spatial_dims, channels, kernel_size)
        self.halt_head = nn.Linear(channels, 1)
        nn.init.normal_(self.halt_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_head.bias, _logit(lambda_prior))
        self.readout = conv_cls(channels, out_channels, kernel_size=1)

    def forward(
        self,
        x: Tensor,
        max_steps: Optional[int] = None,
        early_exit: bool = False,
        **kwargs,
    ) -> Dict[str, Tensor]:
        b = x.size(0)
        t_max = self.max_steps if max_steps is None else int(max_steps)
        reduce_dims = tuple(range(2, x.ndim))
        z_0 = self.encoder(x)
        z = z_0

        step_preds = []
        lam_list = []
        survival_run = torch.ones(b, device=x.device, dtype=x.dtype)
        halted_flags = torch.zeros(b, device=x.device, dtype=torch.bool)
        halted_step = torch.full((b,), t_max, device=x.device, dtype=torch.long)
        steps_executed = 0

        for t in range(t_max):
            steps_executed += 1
            z_in = z + self.recall_proj(z_0) if self.recall_proj is not None else z
            z = self.block(z_in)
            lam_t = torch.sigmoid(self.halt_head(z.mean(dim=reduce_dims))).squeeze(-1)
            step_preds.append(self.readout(z))
            lam_list.append(lam_t)

            if t < t_max - 1:
                survival_run = survival_run * (1.0 - lam_t.detach())
                newly = (~halted_flags) & ((1.0 - survival_run) >= self.halt_threshold)
                halted_step = torch.where(newly, torch.full_like(halted_step, t + 1), halted_step)
                halted_flags = halted_flags | newly
            else:
                halted_step = torch.where(~halted_flags, torch.full_like(halted_step, t + 1), halted_step)
                halted_flags = torch.ones_like(halted_flags)

            if early_exit and (not self.training) and bool(halted_flags.all()):
                break

        step_preds_t = torch.stack(step_preds, dim=1)
        halting_probs = torch.stack(lam_list, dim=1)
        p_halt, expected_steps = compute_halting_distribution(halting_probs)
        halted_step = halted_step.clamp(min=1, max=steps_executed)
        batch_idx = torch.arange(b, device=x.device)
        p_view = p_halt.view((b, steps_executed, 1) + (1,) * self.spatial_dims)
        pred_expected = (p_view * step_preds_t).sum(dim=1)
        pred_halted = step_preds_t[batch_idx, halted_step - 1]
        return {
            "preds": pred_halted if (early_exit and not self.training) else pred_expected,
            "pred_expected": pred_expected,
            "pred_halted": pred_halted,
            "step_preds": step_preds_t,
            "p_halt": p_halt,
            "halting_probs": halting_probs,
            "expected_steps": expected_steps,
            "halted_step": halted_step,
        }


# ============================================================================
# Iso-Parameter (±5%) Model Matching Factory
# ============================================================================


def match_param_budget(
    builder: Callable[[int], nn.Module],
    target_params: int,
    min_width: int = 8,
    max_width: int = 1024,
    step: int = 1,
    tolerance: float = 0.05,
) -> Tuple[nn.Module, int]:
    """Find integer width maximizing parameter parity with `target_params` (within `tolerance`)."""
    candidates = list(range(min_width, max_width + 1, step))
    lo, hi = 0, len(candidates) - 1
    best_model: Optional[nn.Module] = None
    best_width = candidates[0]
    best_err = float("inf")

    # Binary search on monotonic width -> parameter count
    while lo <= hi:
        mid = (lo + hi) // 2
        w = candidates[mid]
        m = builder(w)
        p = count_parameters(m)
        err = abs(p - target_params) / float(target_params)
        if err < best_err:
            best_err = err
            best_model = m
            best_width = w
        if p < target_params:
            lo = mid + 1
        elif p > target_params:
            hi = mid - 1
        else:
            break

    # Refine neighbors around best index
    best_idx = candidates.index(best_width)
    for delta in (-2, -1, 1, 2):
        idx = best_idx + delta
        if 0 <= idx < len(candidates):
            w = candidates[idx]
            m = builder(w)
            p = count_parameters(m)
            err = abs(p - target_params) / float(target_params)
            if err < best_err:
                best_err = err
                best_model = m
                best_width = w

    assert best_model is not None
    if best_err > tolerance:
        raise ValueError(
            f"Could not match parameter budget {target_params} within {tolerance*100:.1f}% "
            f"(closest width={best_width} gives {count_parameters(best_model)}, err={best_err*100:.2f}%)."
        )
    return best_model, best_width


def build_iso_param_suite(
    ebn_cfg: EBNConfig,
    include_kan: bool = False,
    include_transformer: bool = False,
    tolerance: float = 0.05,
) -> Dict[str, nn.Module]:
    """Construct Full EBN (V5) plus all iso-parameter (±5%) ablations and baselines."""
    models: Dict[str, nn.Module] = {}

    # Anchor model: V5 Full EBN
    v5 = ExecutiveBiddingNetwork(ebn_cfg)
    target = count_parameters(v5)
    models["V5_EBN_Full"] = v5

    # V5 w/o C_t (exact identical parameter count by design)
    models["V5_no_conflict"] = ExecutiveBiddingNetwork(replace(ebn_cfg, use_conflict_signal=False))

    # V4 (EBN w/o FiLM): scale specialist_hidden_dim to match V5 params
    models["V4_no_film"], _ = match_param_budget(
        lambda w: ExecutiveBiddingNetwork(replace(ebn_cfg, use_film=False, specialist_hidden_dim=w)),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # V3 (Singular Executive Only, no bidding AEs): scale specialist_hidden_dim
    models["V3_exec_only"], _ = match_param_budget(
        lambda w: ExecutiveBiddingNetwork(replace(ebn_cfg, use_bidding=False, specialist_hidden_dim=w)),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # V2 (Pure Multi-Agent, no executive / no FiLM): scale specialist_hidden_dim
    models["V2_multi_agent"], _ = match_param_budget(
        lambda w: ExecutiveBiddingNetwork(
            replace(ebn_cfg, use_executive=False, use_film=False, specialist_hidden_dim=w)
        ),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # V0 Static ResMLP
    models["V0_Static_ResMLP"], _ = match_param_budget(
        lambda w: StaticResMLP(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            width=w,
            depth=3,
            expansion=2,
            step_input_dim=ebn_cfg.step_input_dim,
        ),
        target_params=target,
        min_width=12,
        max_width=512,
        step=2,
        tolerance=tolerance,
    )

    # Optional V0 Static Transformer (for Suite 1A)
    if include_transformer and ebn_cfg.step_input_dim > 0:
        models["V0_Static_Transformer"], _ = match_param_budget(
            lambda w: StaticTransformer(
                input_dim=ebn_cfg.input_dim,
                step_input_dim=ebn_cfg.step_input_dim,
                output_dim=ebn_cfg.output_dim,
                d_model=w,
                nhead=4,
                num_layers=3,
                ff_mult=2,
            ),
            target_params=target,
            min_width=16,
            max_width=256,
            step=4,
            tolerance=tolerance,
        )

    # Static Top-k MoE
    models["MoE_TopK"], _ = match_param_budget(
        lambda w: TopKMoE(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            num_experts=ebn_cfg.num_specialists,
            expert_hidden_dim=w,
            num_layers=2,
            top_k=2,
            step_input_dim=ebn_cfg.step_input_dim,
        ),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # Static 1-Step Open-Loop AE-Routed MoE (Expert Gate 2017 / Compression is Routing 2025)
    models["OpenLoop_AE_MoE"], _ = match_param_budget(
        lambda w: OpenLoopAEMoE(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            num_specialists=ebn_cfg.num_specialists,
            bottleneck_dim=ebn_cfg.bottleneck_dim,
            specialist_hidden_dim=w,
            step_input_dim=ebn_cfg.step_input_dim,
            tau_bid=ebn_cfg.tau_bid,
            bid_noise_std=ebn_cfg.bid_noise_std,
            vigilance_energy=ebn_cfg.vigilance_energy,
            maturity_scale=ebn_cfg.maturity_scale,
        ),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # Iterative Weight-Tied Top-k MoE (LoopMoE 2026 baseline)
    models["Looped_MoE"], _ = match_param_budget(
        lambda w: LoopedTopKMoE(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            num_experts=ebn_cfg.num_specialists,
            expert_hidden_dim=w,
            top_k=2,
            max_steps=ebn_cfg.max_steps,
            step_input_dim=ebn_cfg.step_input_dim,
            use_input_recall=ebn_cfg.use_input_recall,
        ),
        target_params=target,
        min_width=8,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # Tiny Recursive Model (TRM 2025 dual-state recursive latent reasoning baseline)
    models["TRM_Recursive"], _ = match_param_budget(
        lambda w: TRMRecursiveNet(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            hidden_dim=w,
            max_steps=ebn_cfg.max_steps,
            n_inner=2,
            step_input_dim=ebn_cfg.step_input_dim,
        ),
        target_params=target,
        min_width=16,
        max_width=2048,
        step=2,
        tolerance=tolerance,
    )

    # V1 Blind Looped Network
    models["V1_Blind_Looped"], _ = match_param_budget(
        lambda w: BlindLoopedNet(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            hidden_dim=w,
            max_steps=ebn_cfg.max_steps,
            step_input_dim=ebn_cfg.step_input_dim,
            use_input_recall=ebn_cfg.use_input_recall,
        ),
        target_params=target,
        min_width=16,
        max_width=2048,
        step=2,
        tolerance=tolerance,
    )

    # PonderNet Baseline
    models["PonderNet"], _ = match_param_budget(
        lambda w: PonderNetBaseline(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            d_model=ebn_cfg.d_model,
            hidden_dim=w,
            max_steps=ebn_cfg.max_steps,
            lambda_prior=ebn_cfg.lambda_prior,
            step_input_dim=ebn_cfg.step_input_dim,
            use_input_recall=ebn_cfg.use_input_recall,
        ),
        target_params=target,
        min_width=16,
        max_width=2048,
        step=2,
        tolerance=tolerance,
    )

    # RIMs Baseline
    models["RIMs"], _ = match_param_budget(
        lambda w: RIMsBaseline(
            input_dim=ebn_cfg.input_dim,
            output_dim=ebn_cfg.output_dim,
            num_modules=ebn_cfg.num_specialists,
            module_dim=w,
            k_active=max(2, ebn_cfg.num_specialists // 2),
            max_steps=ebn_cfg.max_steps,
            step_input_dim=ebn_cfg.step_input_dim,
            comm_heads=2,
        ),
        target_params=target,
        min_width=8,
        max_width=256,
        step=2,
        tolerance=tolerance,
    )

    # Optional B-Spline KAN Baseline (Suite 2A)
    if include_kan:
        models["KAN_BSpline"], _ = match_param_budget(
            lambda w: SplineKANBaseline(
                input_dim=ebn_cfg.input_dim,
                output_dim=ebn_cfg.output_dim,
                hidden_dims=(w, w),
                grid_size=8,
                spline_order=3,
            ),
            target_params=target,
            min_width=4,
            max_width=256,
            step=1,
            tolerance=tolerance,
        )

    return models


def build_iso_param_grid_suite(
    grid_cfg: GridEBNConfig,
    tolerance: float = 0.05,
) -> Dict[str, nn.Module]:
    """Construct Full GridEBN (V5) plus iso-parameter (±5%) grid baselines & ablations (Suite 1B)."""
    models: Dict[str, nn.Module] = {}
    v5 = GridEBN(grid_cfg)
    target = count_parameters(v5)
    models["V5_GridEBN_Full"] = v5
    models["V5_GridEBN_no_conflict"] = GridEBN(replace(grid_cfg, use_conflict_signal=False))

    # V4 w/o FiLM
    models["V4_GridEBN_no_film"], _ = match_param_budget(
        lambda w: GridEBN(replace(grid_cfg, use_film=False, specialist_channels=w)),
        target_params=target,
        min_width=8,
        max_width=256,
        step=1,
        tolerance=tolerance,
    )

    # V3 Executive only
    models["V3_GridEBN_exec_only"], _ = match_param_budget(
        lambda w: GridEBN(replace(grid_cfg, use_bidding=False, specialist_channels=w)),
        target_params=target,
        min_width=8,
        max_width=256,
        step=1,
        tolerance=tolerance,
    )

    # V2 Pure Multi-Agent
    models["V2_GridEBN_multi_agent"], _ = match_param_budget(
        lambda w: GridEBN(replace(grid_cfg, use_executive=False, use_film=False, specialist_channels=w)),
        target_params=target,
        min_width=8,
        max_width=256,
        step=1,
        tolerance=tolerance,
    )

    # V0 Static ConvNet (fine step=1 with safe GroupNorm divisor for tight iso-param parity)
    models["V0_Static_GridNet"], _ = match_param_budget(
        lambda w: StaticGridNet(
            spatial_dims=grid_cfg.spatial_dims,
            in_channels=grid_cfg.in_channels,
            out_channels=grid_cfg.out_channels,
            channels=w,
            depth=4,
            kernel_size=grid_cfg.kernel_size,
        ),
        target_params=target,
        min_width=12,
        max_width=256,
        step=1,
        tolerance=tolerance,
    )

    # V1 Blind Looped GridNet (Deep Thinking)
    models["V1_BlindLooped_GridNet"], _ = match_param_budget(
        lambda w: BlindLoopedGridNet(
            spatial_dims=grid_cfg.spatial_dims,
            in_channels=grid_cfg.in_channels,
            out_channels=grid_cfg.out_channels,
            channels=w,
            max_steps=grid_cfg.max_steps,
            kernel_size=grid_cfg.kernel_size,
            use_input_recall=grid_cfg.use_input_recall,
        ),
        target_params=target,
        min_width=12,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    # PonderNet Grid Baseline
    models["PonderNet_Grid"], _ = match_param_budget(
        lambda w: PonderNetGridBaseline(
            spatial_dims=grid_cfg.spatial_dims,
            in_channels=grid_cfg.in_channels,
            out_channels=grid_cfg.out_channels,
            channels=w,
            max_steps=grid_cfg.max_steps,
            kernel_size=grid_cfg.kernel_size,
            lambda_prior=grid_cfg.lambda_prior,
            use_input_recall=grid_cfg.use_input_recall,
        ),
        target_params=target,
        min_width=12,
        max_width=512,
        step=1,
        tolerance=tolerance,
    )

    return models

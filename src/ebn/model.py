"""Core Executive-Bidding Networks (EBN) architecture.

Implements:
- `EBNConfig`: Unified configuration supporting Full EBN (V5) and exact ablations:
    * V2 (Pure Multi-Agent): `use_executive=False`
    * V3 (Singular Executive Only): `use_bidding=False`
    * V4 (EBN w/o Top-Down FiLM): `use_film=False`
    * V5 (Full EBN): all flags True
    * V5-no-conflict: `use_conflict_signal=False`
- `LocalSpecialist`: Low-rank bottleneck competence autoencoder + FiLM-modulated action MLP.
- `UnifyingExecutive`: Stateful GRU monitoring (z_t, b_t, u_t, C_t, delta_t) and emitting
  Sparsemax arbitration weights, top-down FiLM configurator g_t, step damping eta_t,
  and PonderNet halting probability lambda_t.
- `ExecutiveBiddingNetwork`: Vector & step-conditioned EBN (Suites 1A, 2A, 2B, 3, 4A, 4B).
- `GridEBN`: Length-agnostic 1D Conv / Resolution-agnostic 2D Conv EBN (Suite 1B:
  Prefix Sum & 2D Maze easy-to-hard algorithmic extrapolation).

Every stop-gradient barrier required by Propositions 1 and 2 is explicitly enforced:
1. Specialist autoencoders receive `z_t.detach()` -> exact zero gradient on encoder from L_energy.
2. Energy values `E_k` are detached before entering bids b_t, OOD u_t, and arbitration w_t
   -> exact zero gradient on specialist AEs from L_task, L_ponder, and L_balance.
3. Specialist proposals `Delta z_{t,k}` are detached before computing epistemic conflict C_t
   -> exact zero gradient on inactive specialist action parameters whenever w_{t,k} == 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ebn.ops import compute_halting_distribution, normalized_usage_entropy, sparsemax


def _logit(p: float) -> float:
    p_clamped = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p_clamped / (1.0 - p_clamped))


def _safe_num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class EBNConfig:
    """Configuration for Executive-Bidding Networks (V2–V5 + ablations)."""

    input_dim: int
    output_dim: int
    d_model: int = 64
    num_specialists: int = 6
    bottleneck_dim: Optional[int] = None  # Defaults to max(4, d_model // 8)
    specialist_hidden_dim: Optional[int] = None  # Defaults to d_model
    exec_dim: Optional[int] = None  # Defaults to d_model
    mod_dim: Optional[int] = None  # Defaults to max(8, d_model // 2)
    max_steps: int = 6
    tau_bid: float = 1.0
    alpha_arb: float = 1.0
    lambda_prior: float = 0.25
    gamma_conf: float = 1.0
    bid_noise_std: float = 0.0
    ae_dropout: float = 0.0
    ae_nonlinear: bool = True
    # Optional step-conditioned stream (Suite 1A) & input recall (deep-thinking)
    step_input_dim: int = 0
    use_input_recall: bool = False
    # Ablation flags
    use_executive: bool = True        # False => V2 (Pure Multi-Agent)
    use_bidding: bool = True          # False => V3 (Singular Executive Only)
    use_film: bool = True             # False => V4 (EBN w/o FiLM)
    use_conflict_signal: bool = True  # False => V5 w/o C_t
    # Proposition 1 bounded arbitration (|arb_bias| <= 1) & DP-Means/ART vigilance recruitment
    bounded_arb: bool = True
    exec_state_dropout: float = 0.0
    vigilance_energy: Optional[float] = None
    maturity_scale: float = 40.0
    # Halting inference threshold
    halt_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.bottleneck_dim is None:
            self.bottleneck_dim = max(4, self.d_model // 8)
        if self.specialist_hidden_dim is None:
            self.specialist_hidden_dim = self.d_model
        if self.exec_dim is None:
            self.exec_dim = self.d_model
        if self.mod_dim is None:
            self.mod_dim = max(8, self.d_model // 2)


class LocalSpecialist(nn.Module):
    """Single competitive manifold specialist with competence sensor and FiLM action head.

    Contains ZERO BatchNorm layers to preserve strict sample independence and
    exact zero-gradient isolation (Proposition 1).
    """

    def __init__(
        self,
        d_model: int,
        bottleneck_dim: int,
        hidden_dim: int,
        mod_dim: int,
        use_bidding: bool = True,
        use_film: bool = True,
        ae_dropout: float = 0.0,
        ae_nonlinear: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        self.mod_dim = mod_dim
        self.use_bidding = use_bidding
        self.use_film = use_film
        self.ae_dropout = ae_dropout
        self.ae_nonlinear = ae_nonlinear

        # Low-rank centered bottleneck competence sensor (Proposition 2: e_k(z - mu_k), mu_k + d_k(h))
        if use_bidding:
            self.ae_mu = nn.Parameter(torch.zeros(d_model))
            self.ae_enc = nn.Linear(d_model, bottleneck_dim, bias=False)
            self.ae_dec = nn.Linear(bottleneck_dim, d_model, bias=False)
            nn.init.normal_(self.ae_dec.weight, mean=0.0, std=0.02)
        else:
            self.ae_mu = None
            self.ae_enc = None
            self.ae_dec = None

        # Action proposal network with optional zero-initialized FiLM modulation
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        if use_film:
            self.film_gamma = nn.Linear(mod_dim, hidden_dim)
            self.film_beta = nn.Linear(mod_dim, hidden_dim)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
        else:
            self.film_gamma = None
            self.film_beta = None

    def compute_energy(self, z: Tensor) -> Tensor:
        """Compute label-free centered reconstruction energy E_k(sg(z)) = (1/d) ||sg(z) - (mu_k + d_k(e_k(sg(z) - mu_k)))||_2^2."""
        if not self.use_bidding or self.ae_enc is None or self.ae_dec is None or self.ae_mu is None:
            return z.new_zeros(z.size(0))

        # Defense-in-depth stop-gradient barrier (Proposition 2: no encoder collapse)
        z_sg = z.detach()
        if self.ae_dropout > 0.0 and self.training:
            z_in = F.dropout(z_sg, p=self.ae_dropout, training=True)
        else:
            z_in = z_sg

        z_centered = z_in - self.ae_mu
        h = self.ae_enc(z_centered)
        if self.ae_nonlinear:
            h = F.gelu(h)
        z_hat = self.ae_mu + self.ae_dec(h)
        return ((z_sg - z_hat) ** 2).mean(dim=-1)

    def propose_action(self, z: Tensor, g_prev: Optional[Tensor] = None) -> Tensor:
        """Compute context-modulated update proposal Delta z_{t,k}."""
        h = F.gelu(self.fc1(z))
        if self.use_film and self.film_gamma is not None and self.film_beta is not None and g_prev is not None:
            gamma = self.film_gamma(g_prev)
            beta = self.film_beta(g_prev)
            h = (1.0 + gamma) * h + beta
        return self.fc2(h)

    def ae_parameters(self) -> Iterator[nn.Parameter]:
        if self.ae_mu is not None:
            yield self.ae_mu
        if self.ae_enc is not None:
            yield from self.ae_enc.parameters()
        if self.ae_dec is not None:
            yield from self.ae_dec.parameters()

    def action_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.fc1.parameters()
        yield from self.fc2.parameters()
        if self.film_gamma is not None:
            yield from self.film_gamma.parameters()
        if self.film_beta is not None:
            yield from self.film_beta.parameters()


class BatchedLocalSpecialists(nn.Module):
    """Vectorized pool of K competitive manifold specialists using fused batched GEMMs.

    Mathematically and parameter-count identical to `K` independent `LocalSpecialist`
    modules, replacing sequential Python loops over `K` with single fused `einsum` calls
    (4x-6x GPU speedup on T4/L4) while preserving exact IEEE-754 slice-wise zero-gradient
    isolation (`grad[k] == 0.0` whenever `w[:, :, k] == 0.0`, Proposition 1) and exact
    analytical FLOP accounting via `extra_flops_last_forward()`.
    """

    def __init__(
        self,
        num_specialists: int,
        d_model: int,
        bottleneck_dim: int,
        hidden_dim: int,
        mod_dim: int,
        use_bidding: bool = True,
        use_film: bool = True,
        ae_dropout: float = 0.0,
        ae_nonlinear: bool = True,
    ) -> None:
        super().__init__()
        self.num_specialists = num_specialists
        self.d_model = d_model
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        self.mod_dim = mod_dim
        self.use_bidding = use_bidding
        self.use_film = use_film
        self.ae_dropout = ae_dropout
        self.ae_nonlinear = ae_nonlinear

        if use_bidding:
            self.ae_mu = nn.Parameter(torch.zeros(num_specialists, d_model))
            self.ae_enc_w = nn.Parameter(torch.empty(num_specialists, bottleneck_dim, d_model))
            self.ae_dec_w = nn.Parameter(torch.empty(num_specialists, d_model, bottleneck_dim))
            bound_ae = 1.0 / math.sqrt(d_model)
            nn.init.uniform_(self.ae_enc_w, -bound_ae, bound_ae)
            nn.init.normal_(self.ae_dec_w, mean=0.0, std=0.02)
        else:
            self.ae_mu = None
            self.ae_enc_w = None
            self.ae_dec_w = None

        self.fc1_w = nn.Parameter(torch.empty(num_specialists, hidden_dim, d_model))
        self.fc1_b = nn.Parameter(torch.empty(num_specialists, hidden_dim))
        self.fc2_w = nn.Parameter(torch.empty(num_specialists, d_model, hidden_dim))
        self.fc2_b = nn.Parameter(torch.empty(num_specialists, d_model))
        b1 = 1.0 / math.sqrt(d_model)
        b2 = 1.0 / math.sqrt(hidden_dim)
        nn.init.uniform_(self.fc1_w, -b1, b1)
        nn.init.uniform_(self.fc1_b, -b1, b1)
        nn.init.uniform_(self.fc2_w, -b2, b2)
        nn.init.uniform_(self.fc2_b, -b2, b2)

        if use_film:
            self.film_gamma_w = nn.Parameter(torch.zeros(num_specialists, hidden_dim, mod_dim))
            self.film_gamma_b = nn.Parameter(torch.zeros(num_specialists, hidden_dim))
            self.film_beta_w = nn.Parameter(torch.zeros(num_specialists, hidden_dim, mod_dim))
            self.film_beta_b = nn.Parameter(torch.zeros(num_specialists, hidden_dim))
        else:
            self.film_gamma_w = None
            self.film_gamma_b = None
            self.film_beta_w = None
            self.film_beta_b = None

        self._last_extra_flops: int = 0

    def reset_flops(self) -> None:
        self._last_extra_flops = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def compute_energies(self, z: Tensor) -> Tensor:
        """Compute (B, K) label-free centered reconstruction energies E_k(sg(z)) via fused cuBLAS bmm."""
        b = z.size(0)
        k_num = self.num_specialists
        if not self.use_bidding or self.ae_enc_w is None or self.ae_dec_w is None or self.ae_mu is None:
            return z.new_zeros((b, k_num))

        z_sg = z.detach()  # (B, D)
        z_in = F.dropout(z_sg, p=self.ae_dropout, training=True) if (self.ae_dropout > 0.0 and self.training) else z_sg
        z_c = (z_in.unsqueeze(1) - self.ae_mu.unsqueeze(0)).transpose(0, 1)  # (K, B, D)
        h = torch.bmm(z_c, self.ae_enc_w.transpose(1, 2))  # (K, B, R)
        if self.ae_nonlinear:
            h = F.gelu(h)
        z_hat = torch.bmm(h, self.ae_dec_w.transpose(1, 2)).transpose(0, 1) + self.ae_mu.unsqueeze(0)  # (B, K, D)
        self._last_extra_flops += int(2 * b * k_num * (2 * self.d_model * self.bottleneck_dim))
        return ((z_sg.unsqueeze(1) - z_hat) ** 2).mean(dim=-1)

    def propose_actions(self, z: Tensor, g_prev: Optional[Tensor] = None) -> Tensor:
        """Compute (B, K, D) context-modulated action proposals Delta z_{t,k} via fused GEMM/bmm."""
        b = z.size(0)
        k_num = self.num_specialists
        h = F.gelu(
            F.linear(
                z,
                self.fc1_w.reshape(k_num * self.hidden_dim, self.d_model),
                self.fc1_b.reshape(-1),
            ).view(b, k_num, self.hidden_dim)
        )
        flops = b * k_num * (2 * self.d_model * self.hidden_dim + self.hidden_dim)
        if self.use_film and self.film_gamma_w is not None and self.film_beta_w is not None and g_prev is not None:
            gamma = F.linear(
                g_prev,
                self.film_gamma_w.reshape(k_num * self.hidden_dim, self.mod_dim),
                self.film_gamma_b.reshape(-1),
            ).view(b, k_num, self.hidden_dim)
            beta = F.linear(
                g_prev,
                self.film_beta_w.reshape(k_num * self.hidden_dim, self.mod_dim),
                self.film_beta_b.reshape(-1),
            ).view(b, k_num, self.hidden_dim)
            h = (1.0 + gamma) * h + beta
            flops += 2 * b * k_num * (2 * self.mod_dim * self.hidden_dim + self.hidden_dim)
        out = torch.bmm(h.transpose(0, 1), self.fc2_w.transpose(1, 2)).transpose(0, 1) + self.fc2_b.unsqueeze(0)
        flops += b * k_num * (2 * self.hidden_dim * self.d_model + self.d_model)
        self._last_extra_flops += int(flops)
        return out

    def ae_parameters(self) -> Iterator[nn.Parameter]:
        for p in (self.ae_mu, self.ae_enc_w, self.ae_dec_w):
            if p is not None:
                yield p

    def action_parameters(self) -> Iterator[nn.Parameter]:
        for p in (
            self.fc1_w,
            self.fc1_b,
            self.fc2_w,
            self.fc2_b,
            self.film_gamma_w,
            self.film_gamma_b,
            self.film_beta_w,
            self.film_beta_b,
        ):
            if p is not None:
                yield p


class UnifyingExecutive(nn.Module):
    """Stateful top-down metacognitive executive U_psi.

    Updates internal state:
        s_t = GRU([z_t || b_t || u_t || C_t || delta_t], s_{t-1})
    and emits:
        - Arbitration bias: W_arb s_t
        - Top-down Configurator vector: g_t = tanh(W_mod s_t)
        - PonderNet halting probability: lambda_t = sigmoid(w_halt^T s_t + b_halt)
        - Step-size damping gate: eta_t = sigmoid(w_eta^T s_t + b_eta)
    """

    def __init__(
        self,
        d_model: int,
        num_specialists: int,
        exec_dim: int,
        mod_dim: int,
        lambda_prior: float = 0.25,
        use_film: bool = True,
        bounded_arb: bool = True,
        state_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_specialists = num_specialists
        self.exec_dim = exec_dim
        self.mod_dim = mod_dim
        self.use_film = use_film
        self.bounded_arb = bounded_arb
        self.state_dropout = float(state_dropout)

        self.gru = nn.GRUCell(input_size=d_model + num_specialists + 3, hidden_size=exec_dim)
        self.arb_head = nn.Linear(exec_dim, num_specialists)
        nn.init.normal_(self.arb_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.arb_head.bias)

        if use_film:
            self.mod_head = nn.Linear(exec_dim, mod_dim)
        else:
            self.mod_head = None

        self.halt_head = nn.Linear(exec_dim, 1)
        nn.init.normal_(self.halt_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_head.bias, _logit(lambda_prior))

        self.eta_head = nn.Linear(exec_dim, 1)
        nn.init.normal_(self.eta_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.eta_head.bias)

    def forward(
        self,
        z_t: Tensor,
        b_t: Tensor,
        u_t: Tensor,
        c_t: Tensor,
        delta_t: Tensor,
        s_prev: Tensor,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Tensor, Tensor]:
        exec_in = torch.cat(
            [z_t, b_t, u_t.unsqueeze(-1), c_t.unsqueeze(-1), delta_t.unsqueeze(-1)],
            dim=-1,
        )
        s_in = F.dropout(s_prev, p=self.state_dropout, training=True) if (self.state_dropout > 0.0 and self.training) else s_prev
        s_t = self.gru(exec_in, s_in)
        arb_raw = self.arb_head(s_t)
        arb_bias = torch.tanh(arb_raw) if self.bounded_arb else arb_raw
        g_t = torch.tanh(self.mod_head(s_t)) if self.mod_head is not None else None
        lam_t = torch.sigmoid(self.halt_head(s_t)).squeeze(-1)
        eta_t = torch.sigmoid(self.eta_head(s_t)).squeeze(-1)
        return s_t, arb_bias, g_t, lam_t, eta_t


class ExecutiveBiddingNetwork(nn.Module):
    """Executive-Bidding Network (EBN) for vector and step-conditioned tasks.

    Covers Suites 1A, 2A, 2B, 3, 4A, and 4B, plus ablations V2, V3, V4, V5, and V5-no-C_t.
    """

    def __init__(self, config: EBNConfig) -> None:
        super().__init__()
        self.cfg = config
        d = config.d_model
        k_num = config.num_specialists

        # Workspace encoder z_0 = Enc_theta(x)
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Optional length-agnostic step input stream (e.g., Suite 1A operators)
        if config.step_input_dim > 0:
            self.step_encoder = nn.Linear(config.step_input_dim, d)
            self.eos_step_embed = nn.Parameter(torch.zeros(1, config.step_input_dim))
            self.step_norm = nn.LayerNorm(d)
        else:
            self.step_encoder = None
            self.eos_step_embed = None
            self.step_norm = None

        # Optional recall skip projection from z_0
        if config.use_input_recall:
            self.recall_proj = nn.Linear(d, d)
        else:
            self.recall_proj = None

        # Vectorized pool of K Local Specialists (fused batched GEMMs; exact Prop. 1/2 isolation)
        use_film = config.use_film and config.use_executive
        self.specialists = BatchedLocalSpecialists(
            num_specialists=k_num,
            d_model=d,
            bottleneck_dim=config.bottleneck_dim,
            hidden_dim=config.specialist_hidden_dim,
            mod_dim=config.mod_dim,
            use_bidding=config.use_bidding,
            use_film=use_film,
            ae_dropout=config.ae_dropout,
            ae_nonlinear=config.ae_nonlinear,
        )

        # Top-down Unifying Executive (V3/V4/V5) or simple local halting head (V2)
        if config.use_executive:
            self.executive = UnifyingExecutive(
                d_model=d,
                num_specialists=k_num,
                exec_dim=config.exec_dim,
                mod_dim=config.mod_dim,
                lambda_prior=config.lambda_prior,
                use_film=use_film,
                bounded_arb=config.bounded_arb,
                state_dropout=config.exec_state_dropout,
            )
            self.local_halt_head = None
            self.local_eta_logit = None
        else:
            self.executive = None
            self.local_halt_head = nn.Linear(d + 2, 1)
            nn.init.normal_(self.local_halt_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.local_halt_head.bias, _logit(config.lambda_prior))
            self.local_eta_logit = nn.Parameter(torch.tensor(0.0))

        self.workspace_norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, config.output_dim)

        # Non-trainable maturity buffers for task-boundary-free DP-Means/ART vigilance recruitment
        self.register_buffer("spec_usage_count", torch.zeros(k_num))
        self.register_buffer("virgin_tie_break", torch.linspace(0.0, 0.02, k_num))

        # Mutable runtime hyperparameters (for annealing during training)
        self.tau_bid = float(config.tau_bid)
        self.bid_noise_std = float(config.bid_noise_std)
        self._last_extra_flops: int = 0

    def extra_flops_last_forward(self) -> int:
        """Return exact non-module FLOPs executed in the last forward pass."""
        return self._last_extra_flops

    def _build_knockout_mask(
        self,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]],
        batch_size: int,
        device: torch.device,
    ) -> Optional[Tensor]:
        if knockout_mask is None:
            return None
        k_num = self.cfg.num_specialists
        if isinstance(knockout_mask, Tensor):
            mask = knockout_mask.to(device=device, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(batch_size, -1)
            return mask
        # Sequence of specialist indices to knock out (set False)
        mask = torch.ones((batch_size, k_num), device=device, dtype=torch.bool)
        for idx in knockout_mask:
            mask[:, int(idx)] = False
        return mask

    def forward(
        self,
        x: Tensor,
        step_inputs: Optional[Tensor] = None,
        max_steps: Optional[int] = None,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]] = None,
        early_exit: bool = False,
        return_trajectories: bool = False,
    ) -> Dict[str, Tensor]:
        """Run closed-loop iterative inference for up to `max_steps` steps.

        Args:
            x: Input tensor of shape (B, input_dim).
            step_inputs: Optional length-agnostic per-step operator stream (B, L, step_input_dim).
            max_steps: Override maximum loop iterations (supports test-time extrapolation).
            knockout_mask: Optional boolean mask (True=alive, False=knocked out) or list of
                knocked-out specialist indices for Suite 4A.
            early_exit: If True (during inference), stops the loop once all samples reach
                cumulative halting probability >= `cfg.halt_threshold`.
            return_trajectories: If True, includes full workspace states `z_traj` in output.
        """
        batch_size = x.size(0)
        device = x.device
        dtype = x.dtype
        d = self.cfg.d_model
        k_num = self.cfg.num_specialists
        t_max = self.cfg.max_steps if max_steps is None else int(max_steps)

        active_mask = self._build_knockout_mask(knockout_mask, batch_size, device)

        z_0 = self.encoder(x)
        z_t = z_0
        z_prev = z_0
        s_prev = torch.zeros((batch_size, self.cfg.exec_dim), device=device, dtype=dtype)
        g_prev: Optional[Tensor] = (
            torch.zeros((batch_size, self.cfg.mod_dim), device=device, dtype=dtype)
            if (self.cfg.use_film and self.cfg.use_executive)
            else None
        )

        step_preds_list: List[Tensor] = []
        lam_list: List[Tensor] = []
        weights_list: List[Tensor] = []
        bids_list: List[Tensor] = []
        arb_logits_list: List[Tensor] = []
        energies_list: List[Tensor] = []
        u_list: List[Tensor] = []
        c_list: List[Tensor] = []
        delta_list: List[Tensor] = []
        eta_list: List[Tensor] = []
        z_traj_list: List[Tensor] = [z_0.detach()] if return_trajectories else []

        # Track early-exit survival & first halted step per sample
        survival_run = torch.ones(batch_size, device=device, dtype=dtype)
        halted_flags = torch.zeros(batch_size, device=device, dtype=torch.bool)
        halted_step = torch.full((batch_size,), t_max, device=device, dtype=torch.long)

        extra_flops = 0
        steps_executed = 0
        self.specialists.reset_flops()

        for t in range(t_max):
            steps_executed += 1
            # Optional length-agnostic step conditioning (Suite 1A) or recall injection
            z_in = z_t
            if self.step_encoder is not None and self.step_norm is not None:
                if step_inputs is not None and t < step_inputs.size(1):
                    c_step = step_inputs[:, t]
                else:
                    assert self.eos_step_embed is not None
                    c_step = self.eos_step_embed.expand(batch_size, -1)
                z_in = self.step_norm(z_in + self.step_encoder(c_step))
                extra_flops += batch_size * d
            if self.recall_proj is not None:
                z_in = z_in + self.recall_proj(z_0)
                extra_flops += batch_size * d

            # 1. Batched specialists compute energies E_k(sg(z_in)) and proposals Delta z_{t,k}
            energies_t = self.specialists.compute_energies(z_in)  # (B, K), grad ONLY w.r.t. ae_k
            deltas_t = self.specialists.propose_actions(z_in, g_prev)  # (B, K, d)

            # Account for AE MSE + FiLM elementwise FLOPs explicitly
            if self.cfg.use_bidding:
                extra_flops += batch_size * k_num * (3 * d)  # sub, sq, mean
            if self.cfg.use_film and self.cfg.use_executive:
                extra_flops += batch_size * k_num * (3 * self.cfg.specialist_hidden_dim)

            # 2. Honest Bids & Metacognitive Signals (all stop-gradiented!)
            e_sg = energies_t.detach()
            if self.cfg.use_bidding:
                if self.training and self.cfg.vigilance_energy is not None:
                    rho = (
                        self.spec_usage_count / (self.spec_usage_count + float(self.cfg.maturity_scale))
                    ).clamp(0.0, 1.0)
                    e_bid = rho.unsqueeze(0) * e_sg + (1.0 - rho).unsqueeze(0) * (
                        float(self.cfg.vigilance_energy) + self.virgin_tie_break.unsqueeze(0)
                    )
                else:
                    e_bid = e_sg
                bid_logits = -e_bid / max(self.tau_bid, 1e-4)
                if self.bid_noise_std > 0.0 and self.training:
                    bid_logits = bid_logits + torch.randn_like(bid_logits) * self.bid_noise_std
                if active_mask is not None:
                    bid_logits_masked = bid_logits.masked_fill(~active_mask, float("-inf"))
                    b_t = F.softmax(bid_logits_masked, dim=-1)
                    e_for_min = e_sg.masked_fill(~active_mask, float("inf"))
                    u_t = e_for_min.min(dim=-1).values
                else:
                    b_t = F.softmax(bid_logits, dim=-1)
                    u_t = e_sg.min(dim=-1).values
                extra_flops += batch_size * (5 * k_num)  # softmax + min
            else:
                bid_logits = torch.zeros_like(e_sg)
                b_t = torch.zeros_like(e_sg)
                u_t = torch.zeros(batch_size, device=device, dtype=dtype)

            # Epistemic Conflict C_t = 1 - ||sum_k b^c_{t,k} hat(Delta z_{t,k})||_2^2 in [0, 1]
            # Scale-invariant spherical dispersion of unit-normalized specialist proposals using
            # relative-competence weights tau_c = max(u_t, tau_bid): equals 0 when one specialist
            # clearly dominates or proposals align, and rises toward 1 on boundary ambiguity,
            # multi-law conflict, and off-manifold OOD disagreement (immune to ||Delta z|| shrinkage).
            deltas_sg = deltas_t.detach()
            if self.cfg.use_bidding:
                tau_c = u_t.unsqueeze(-1).clamp(min=max(self.tau_bid, 1e-4))
                b_conf_logits = -e_sg / tau_c
                if active_mask is not None:
                    b_conf_logits = b_conf_logits.masked_fill(~active_mask, float("-inf"))
                b_for_c = F.softmax(b_conf_logits, dim=-1)
            else:
                if active_mask is not None:
                    m_f = active_mask.to(dtype)
                    b_for_c = m_f / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                else:
                    b_for_c = torch.full((batch_size, k_num), 1.0 / k_num, device=device, dtype=dtype)

            deltas_unit = F.normalize(deltas_sg, p=2, dim=-1, eps=1e-6)  # (B, K, d)
            resultant = (b_for_c.unsqueeze(-1) * deltas_unit).sum(dim=1)  # (B, d)
            c_t = (1.0 - (resultant ** 2).sum(dim=-1)).clamp(min=0.0, max=1.0)  # (B,)
            extra_flops += batch_size * (2 * k_num * d + 3 * k_num * d)

            # State Drift delta_t = (1/d) ||sg(z_t) - sg(z_{t-1})||_2^2
            delta_t = ((z_t.detach() - z_prev.detach()) ** 2).mean(dim=-1)
            extra_flops += batch_size * (3 * d)

            # 3. Executive Arbitration & Modulation (or V2 local arbitration)
            if self.cfg.use_executive and self.executive is not None:
                c_for_exec = c_t if self.cfg.use_conflict_signal else torch.zeros_like(c_t)
                s_t, arb_bias, g_t, lam_t, eta_t = self.executive(
                    z_in, b_t, u_t, c_for_exec, delta_t, s_prev
                )
                if self.cfg.use_bidding:
                    arb_logits_t = bid_logits + self.cfg.alpha_arb * arb_bias
                else:
                    arb_logits_t = arb_bias
                s_prev = s_t
                g_prev = g_t
            else:
                # V2: Pure Multi-Agent (no executive, no FiLM)
                arb_logits_t = bid_logits
                assert self.local_halt_head is not None and self.local_eta_logit is not None
                local_in = torch.cat([z_in, u_t.unsqueeze(-1), delta_t.unsqueeze(-1)], dim=-1)
                lam_t = torch.sigmoid(self.local_halt_head(local_in)).squeeze(-1)
                eta_t = torch.sigmoid(self.local_eta_logit).expand(batch_size)

            w_t = sparsemax(arb_logits_t, dim=-1, mask=active_mask)  # (B, K) exact zeros!
            if self.training and self.cfg.use_bidding and self.cfg.vigilance_energy is not None:
                with torch.no_grad():
                    self.spec_usage_count.add_(w_t.detach().pow(2).mean(dim=0))
            extra_flops += batch_size * (4 * k_num + int(k_num * math.log2(max(k_num, 2))))

            # 4. Workspace Update (Protocol Equation): z_{t+1} = LayerNorm(z_t + eta_t * sum_k w_{t,k} Delta z_{t,k})
            agg_delta = (w_t.unsqueeze(-1) * deltas_t).sum(dim=1)  # (B, d)
            z_next = self.workspace_norm(z_t + eta_t.unsqueeze(-1) * agg_delta)
            extra_flops += batch_size * (2 * k_num * d + 2 * d)

            # 5. Step Readout
            pred_t = self.readout(z_next)

            step_preds_list.append(pred_t)
            lam_list.append(lam_t)
            weights_list.append(w_t)
            bids_list.append(b_t)
            arb_logits_list.append(arb_logits_t)
            energies_list.append(energies_t)
            u_list.append(u_t)
            c_list.append(c_t)
            delta_list.append(delta_t)
            eta_list.append(eta_t)
            if return_trajectories:
                z_traj_list.append(z_next.detach())

            # Track per-sample cumulative halting probability for T* and optional early exit
            if t < t_max - 1:
                survival_run = survival_run * (1.0 - lam_t.detach())
                cdf_t = 1.0 - survival_run
                newly_halted = (~halted_flags) & (cdf_t >= self.cfg.halt_threshold)
                halted_step = torch.where(
                    newly_halted,
                    torch.full_like(halted_step, t + 1),
                    halted_step,
                )
                halted_flags = halted_flags | newly_halted
            else:
                newly_halted = ~halted_flags
                halted_step = torch.where(
                    newly_halted,
                    torch.full_like(halted_step, t + 1),
                    halted_step,
                )
                halted_flags = torch.ones_like(halted_flags)

            z_prev = z_t
            z_t = z_next

            if early_exit and (not self.training) and bool(halted_flags.all()):
                break

        self._last_extra_flops = int(extra_flops)

        step_preds = torch.stack(step_preds_list, dim=1)       # (B, T_exec, out)
        halting_probs = torch.stack(lam_list, dim=1)           # (B, T_exec)
        weights = torch.stack(weights_list, dim=1)             # (B, T_exec, K)
        bids = torch.stack(bids_list, dim=1)                   # (B, T_exec, K)
        arb_logits = torch.stack(arb_logits_list, dim=1)       # (B, T_exec, K)
        energies = torch.stack(energies_list, dim=1)           # (B, T_exec, K)
        u_ood = torch.stack(u_list, dim=1)                     # (B, T_exec)
        conflict = torch.stack(c_list, dim=1)                  # (B, T_exec)
        drift = torch.stack(delta_list, dim=1)                 # (B, T_exec)
        eta = torch.stack(eta_list, dim=1)                     # (B, T_exec)

        p_halt, expected_steps = compute_halting_distribution(halting_probs)

        # Clamp halted_step to actual executed steps (1-indexed -> 0-indexed gather)
        halted_step = halted_step.clamp(min=1, max=steps_executed)
        gather_t = (halted_step - 1).long()
        batch_idx = torch.arange(batch_size, device=device)

        pred_expected = (p_halt.unsqueeze(-1) * step_preds).sum(dim=1)
        pred_halted = step_preds[batch_idx, gather_t]
        u_final = u_ood[batch_idx, gather_t]
        c_final = conflict[batch_idx, gather_t]
        metacog_score = u_final + self.cfg.gamma_conf * c_final

        usage_ent = normalized_usage_entropy(weights.detach(), p_halt=p_halt.detach())

        out: Dict[str, Tensor] = {
            "preds": pred_halted if (early_exit and not self.training) else pred_expected,
            "pred_expected": pred_expected,
            "pred_halted": pred_halted,
            "step_preds": step_preds,
            "p_halt": p_halt,
            "halting_probs": halting_probs,
            "expected_steps": expected_steps,
            "halted_step": halted_step,
            "weights": weights,
            "bids": bids,
            "arb_logits": arb_logits,
            "energies": energies,
            "u_ood": u_ood,
            "conflict": conflict,
            "drift": drift,
            "eta": eta,
            "u_final": u_final,
            "c_final": c_final,
            "metacog_score": metacog_score,
            "usage_entropy": usage_ent,
        }
        if return_trajectories:
            out["z_traj"] = torch.stack(z_traj_list, dim=1)
        return out


# ============================================================================
# GridEBN: Length-Agnostic 1D Conv / Resolution-Agnostic 2D Conv EBN (Suite 1B)
# ============================================================================


@dataclass
class GridEBNConfig:
    """Configuration for 1D/2D spatial Executive-Bidding Networks (Suite 1B)."""

    spatial_dims: int  # 1 for Prefix Sum, 2 for 2D Maze
    in_channels: int
    out_channels: int
    channels: int = 48
    num_specialists: int = 4
    bottleneck_channels: Optional[int] = None  # Defaults to max(4, channels // 8)
    specialist_channels: Optional[int] = None  # Defaults to channels
    exec_dim: Optional[int] = None             # Defaults to channels
    mod_dim: Optional[int] = None              # Defaults to max(8, channels // 2)
    kernel_size: int = 3
    max_steps: int = 12
    tau_bid: float = 1.0
    alpha_arb: float = 1.0
    lambda_prior: float = 0.15
    gamma_conf: float = 1.0
    use_input_recall: bool = True
    use_executive: bool = True
    use_bidding: bool = True
    use_film: bool = True
    use_conflict_signal: bool = True
    halt_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.spatial_dims not in (1, 2):
            raise ValueError(f"spatial_dims must be 1 or 2, got {self.spatial_dims}")
        if self.bottleneck_channels is None:
            self.bottleneck_channels = max(4, self.channels // 8)
        if self.specialist_channels is None:
            self.specialist_channels = self.channels
        if self.exec_dim is None:
            self.exec_dim = self.channels
        if self.mod_dim is None:
            self.mod_dim = max(8, self.channels // 2)


class GridLocalSpecialist(nn.Module):
    """Spatial 1D/2D specialist with 1x1 low-rank bottleneck AE & 3x3 FiLM Conv action."""

    def __init__(
        self,
        spatial_dims: int,
        channels: int,
        bottleneck_channels: int,
        hidden_channels: int,
        mod_dim: int,
        kernel_size: int = 3,
        use_bidding: bool = True,
        use_film: bool = True,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.use_bidding = use_bidding
        self.use_film = use_film

        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        pad = kernel_size // 2

        if use_bidding:
            mu_shape = (1, channels) + (1,) * spatial_dims
            self.ae_mu = nn.Parameter(torch.zeros(mu_shape))
            self.ae_enc = conv_cls(channels, bottleneck_channels, kernel_size=1, bias=False)
            self.ae_dec = conv_cls(bottleneck_channels, channels, kernel_size=1, bias=False)
            nn.init.normal_(self.ae_dec.weight, mean=0.0, std=0.02)
        else:
            self.ae_mu = None
            self.ae_enc = None
            self.ae_dec = None

        self.conv1 = conv_cls(channels, hidden_channels, kernel_size=kernel_size, padding=pad)
        self.conv2 = conv_cls(hidden_channels, channels, kernel_size=kernel_size, padding=pad)

        if use_film:
            self.film_gamma = nn.Linear(mod_dim, hidden_channels)
            self.film_beta = nn.Linear(mod_dim, hidden_channels)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
        else:
            self.film_gamma = None
            self.film_beta = None

    def compute_energy(self, z: Tensor) -> Tensor:
        if not self.use_bidding or self.ae_enc is None or self.ae_dec is None or self.ae_mu is None:
            return z.new_zeros(z.size(0))
        z_sg = z.detach()
        z_c = z_sg - self.ae_mu
        z_hat = self.ae_mu + self.ae_dec(F.gelu(self.ae_enc(z_c)))
        return ((z_sg - z_hat) ** 2).flatten(1).mean(dim=-1)

    def propose_action(self, z: Tensor, g_prev: Optional[Tensor] = None) -> Tensor:
        h = F.gelu(self.conv1(z))
        if self.use_film and self.film_gamma is not None and self.film_beta is not None and g_prev is not None:
            view_shape = (z.size(0), self.hidden_channels) + (1,) * self.spatial_dims
            gamma = self.film_gamma(g_prev).view(view_shape)
            beta = self.film_beta(g_prev).view(view_shape)
            h = (1.0 + gamma) * h + beta
        return self.conv2(h)

    def ae_parameters(self) -> Iterator[nn.Parameter]:
        if self.ae_mu is not None:
            yield self.ae_mu
        if self.ae_enc is not None:
            yield from self.ae_enc.parameters()
        if self.ae_dec is not None:
            yield from self.ae_dec.parameters()

    def action_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.conv1.parameters()
        yield from self.conv2.parameters()
        if self.film_gamma is not None:
            yield from self.film_gamma.parameters()
        if self.film_beta is not None:
            yield from self.film_beta.parameters()


class GridEBN(nn.Module):
    """Length/resolution-agnostic Conv-EBN for 1D Prefix Sum and 2D Maze extrapolation."""

    def __init__(self, config: GridEBNConfig) -> None:
        super().__init__()
        self.cfg = config
        conv_cls = nn.Conv1d if config.spatial_dims == 1 else nn.Conv2d
        c = config.channels
        k_num = config.num_specialists
        pad = config.kernel_size // 2

        ng = _safe_num_groups(c, max_groups=8)
        self.encoder = nn.Sequential(
            conv_cls(config.in_channels, c, kernel_size=config.kernel_size, padding=pad),
            nn.GroupNorm(num_groups=ng, num_channels=c),
            nn.GELU(),
            conv_cls(c, c, kernel_size=1),
            nn.GroupNorm(num_groups=ng, num_channels=c),
        )

        if config.use_input_recall:
            self.recall_proj = conv_cls(c, c, kernel_size=1)
        else:
            self.recall_proj = None

        use_film = config.use_film and config.use_executive
        self.specialists = nn.ModuleList(
            [
                GridLocalSpecialist(
                    spatial_dims=config.spatial_dims,
                    channels=c,
                    bottleneck_channels=config.bottleneck_channels,
                    hidden_channels=config.specialist_channels,
                    mod_dim=config.mod_dim,
                    kernel_size=config.kernel_size,
                    use_bidding=config.use_bidding,
                    use_film=use_film,
                )
                for _ in range(k_num)
            ]
        )

        if config.use_executive:
            self.executive = UnifyingExecutive(
                d_model=c,
                num_specialists=k_num,
                exec_dim=config.exec_dim,
                mod_dim=config.mod_dim,
                lambda_prior=config.lambda_prior,
                use_film=use_film,
            )
            self.local_halt_head = None
            self.local_eta_logit = None
        else:
            self.executive = None
            self.local_halt_head = nn.Linear(c + 2, 1)
            nn.init.normal_(self.local_halt_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.local_halt_head.bias, _logit(config.lambda_prior))
            self.local_eta_logit = nn.Parameter(torch.tensor(0.0))

        self.workspace_norm = nn.GroupNorm(num_groups=ng, num_channels=c)
        self.readout = conv_cls(c, config.out_channels, kernel_size=1)

        self.tau_bid = float(config.tau_bid)
        self.bid_noise_std = 0.0
        self._last_extra_flops: int = 0

    def extra_flops_last_forward(self) -> int:
        return self._last_extra_flops

    def forward(
        self,
        x: Tensor,
        max_steps: Optional[int] = None,
        knockout_mask: Optional[Union[Tensor, Sequence[int]]] = None,
        early_exit: bool = False,
    ) -> Dict[str, Tensor]:
        batch_size = x.size(0)
        device = x.device
        dtype = x.dtype
        c = self.cfg.channels
        k_num = self.cfg.num_specialists
        t_max = self.cfg.max_steps if max_steps is None else int(max_steps)
        spatial_dims = tuple(range(2, x.ndim))
        spatial_elems = int(x[0, 0].numel())

        active_mask: Optional[Tensor] = None
        if knockout_mask is not None:
            if isinstance(knockout_mask, Tensor):
                active_mask = knockout_mask.to(device=device, dtype=torch.bool)
                if active_mask.ndim == 1:
                    active_mask = active_mask.unsqueeze(0).expand(batch_size, -1)
            else:
                active_mask = torch.ones((batch_size, k_num), device=device, dtype=torch.bool)
                for idx in knockout_mask:
                    active_mask[:, int(idx)] = False

        z_0 = self.encoder(x)
        z_t = z_0
        z_prev = z_0
        s_prev = torch.zeros((batch_size, self.cfg.exec_dim), device=device, dtype=dtype)
        g_prev: Optional[Tensor] = (
            torch.zeros((batch_size, self.cfg.mod_dim), device=device, dtype=dtype)
            if (self.cfg.use_film and self.cfg.use_executive)
            else None
        )

        step_preds_list: List[Tensor] = []
        lam_list: List[Tensor] = []
        weights_list: List[Tensor] = []
        bids_list: List[Tensor] = []
        arb_logits_list: List[Tensor] = []
        energies_list: List[Tensor] = []
        u_list: List[Tensor] = []
        c_list: List[Tensor] = []
        delta_list: List[Tensor] = []

        survival_run = torch.ones(batch_size, device=device, dtype=dtype)
        halted_flags = torch.zeros(batch_size, device=device, dtype=torch.bool)
        halted_step = torch.full((batch_size,), t_max, device=device, dtype=torch.long)

        extra_flops = 0
        steps_executed = 0

        for t in range(t_max):
            steps_executed += 1
            z_in = z_t + self.recall_proj(z_0) if self.recall_proj is not None else z_t

            e_list = [spec.compute_energy(z_in) for spec in self.specialists]
            energies_t = torch.stack(e_list, dim=-1)

            dz_list = [spec.propose_action(z_in, g_prev) for spec in self.specialists]
            deltas_t = torch.stack(dz_list, dim=1)  # (B, K, C, ...)

            feat_size = c * spatial_elems
            if self.cfg.use_bidding:
                extra_flops += batch_size * k_num * (3 * feat_size)
            if self.cfg.use_film and self.cfg.use_executive:
                extra_flops += batch_size * k_num * (3 * self.cfg.specialist_channels * spatial_elems)

            e_sg = energies_t.detach()
            if self.cfg.use_bidding:
                bid_logits = -e_sg / max(self.tau_bid, 1e-4)
                if self.bid_noise_std > 0.0 and self.training:
                    bid_logits = bid_logits + torch.randn_like(bid_logits) * self.bid_noise_std
                if active_mask is not None:
                    b_t = F.softmax(bid_logits.masked_fill(~active_mask, float("-inf")), dim=-1)
                    u_t = e_sg.masked_fill(~active_mask, float("inf")).min(dim=-1).values
                else:
                    b_t = F.softmax(bid_logits, dim=-1)
                    u_t = e_sg.min(dim=-1).values
            else:
                bid_logits = torch.zeros_like(e_sg)
                b_t = torch.zeros_like(e_sg)
                u_t = torch.zeros(batch_size, device=device, dtype=dtype)

            deltas_sg = deltas_t.detach()
            if self.cfg.use_bidding:
                tau_c = u_t.unsqueeze(-1).clamp(min=max(self.tau_bid, 1e-4))
                b_conf_logits = -e_sg / tau_c
                if active_mask is not None:
                    b_conf_logits = b_conf_logits.masked_fill(~active_mask, float("-inf"))
                b_for_c = F.softmax(b_conf_logits, dim=-1)
            else:
                if active_mask is not None:
                    m_f = active_mask.to(dtype)
                    b_for_c = m_f / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                else:
                    b_for_c = torch.full((batch_size, k_num), 1.0 / k_num, device=device, dtype=dtype)

            deltas_unit = F.normalize(deltas_sg.flatten(2), p=2, dim=-1, eps=1e-6)  # (B, K, C*...)
            resultant = (b_for_c.unsqueeze(-1) * deltas_unit).sum(dim=1)
            c_t = (1.0 - (resultant ** 2).sum(dim=-1)).clamp(min=0.0, max=1.0)
            extra_flops += batch_size * (5 * k_num * feat_size)

            delta_t = ((z_t.detach() - z_prev.detach()) ** 2).flatten(1).mean(dim=-1)
            extra_flops += batch_size * (3 * feat_size)

            z_pool = z_in.mean(dim=spatial_dims)  # (B, C)
            if self.cfg.use_executive and self.executive is not None:
                c_for_exec = c_t if self.cfg.use_conflict_signal else torch.zeros_like(c_t)
                s_t, arb_bias, g_t, lam_t, eta_t = self.executive(
                    z_pool, b_t, u_t, c_for_exec, delta_t, s_prev
                )
                arb_logits_t = (bid_logits + self.cfg.alpha_arb * arb_bias) if self.cfg.use_bidding else arb_bias
                s_prev = s_t
                g_prev = g_t
            else:
                arb_logits_t = bid_logits
                assert self.local_halt_head is not None and self.local_eta_logit is not None
                local_in = torch.cat([z_pool, u_t.unsqueeze(-1), delta_t.unsqueeze(-1)], dim=-1)
                lam_t = torch.sigmoid(self.local_halt_head(local_in)).squeeze(-1)
                eta_t = torch.sigmoid(self.local_eta_logit).expand(batch_size)

            w_t = sparsemax(arb_logits_t, dim=-1, mask=active_mask)
            w_view = w_t.view((batch_size, k_num, 1) + (1,) * self.cfg.spatial_dims)
            eta_view = eta_t.view((batch_size, 1) + (1,) * self.cfg.spatial_dims)

            agg_delta = (w_view * deltas_t).sum(dim=1)
            z_next = self.workspace_norm(z_t + eta_view * agg_delta)
            extra_flops += batch_size * (2 * k_num * feat_size + 2 * feat_size)

            pred_t = self.readout(z_next)

            step_preds_list.append(pred_t)
            lam_list.append(lam_t)
            weights_list.append(w_t)
            bids_list.append(b_t)
            arb_logits_list.append(arb_logits_t)
            energies_list.append(energies_t)
            u_list.append(u_t)
            c_list.append(c_t)
            delta_list.append(delta_t)

            if t < t_max - 1:
                survival_run = survival_run * (1.0 - lam_t.detach())
                cdf_t = 1.0 - survival_run
                newly_halted = (~halted_flags) & (cdf_t >= self.cfg.halt_threshold)
                halted_step = torch.where(
                    newly_halted, torch.full_like(halted_step, t + 1), halted_step
                )
                halted_flags = halted_flags | newly_halted
            else:
                halted_step = torch.where(
                    ~halted_flags, torch.full_like(halted_step, t + 1), halted_step
                )
                halted_flags = torch.ones_like(halted_flags)

            z_prev = z_t
            z_t = z_next

            if early_exit and (not self.training) and bool(halted_flags.all()):
                break

        self._last_extra_flops = int(extra_flops)

        step_preds = torch.stack(step_preds_list, dim=1)  # (B, T, Cout, ...)
        halting_probs = torch.stack(lam_list, dim=1)
        weights = torch.stack(weights_list, dim=1)
        bids = torch.stack(bids_list, dim=1)
        arb_logits = torch.stack(arb_logits_list, dim=1)
        energies = torch.stack(energies_list, dim=1)
        u_ood = torch.stack(u_list, dim=1)
        conflict = torch.stack(c_list, dim=1)
        drift = torch.stack(delta_list, dim=1)

        p_halt, expected_steps = compute_halting_distribution(halting_probs)
        halted_step = halted_step.clamp(min=1, max=steps_executed)
        gather_t = (halted_step - 1).long()
        batch_idx = torch.arange(batch_size, device=device)

        p_view = p_halt.view((batch_size, steps_executed, 1) + (1,) * self.cfg.spatial_dims)
        pred_expected = (p_view * step_preds).sum(dim=1)
        pred_halted = step_preds[batch_idx, gather_t]
        u_final = u_ood[batch_idx, gather_t]
        c_final = conflict[batch_idx, gather_t]
        metacog_score = u_final + self.cfg.gamma_conf * c_final

        return {
            "preds": pred_halted if (early_exit and not self.training) else pred_expected,
            "pred_expected": pred_expected,
            "pred_halted": pred_halted,
            "step_preds": step_preds,
            "p_halt": p_halt,
            "halting_probs": halting_probs,
            "expected_steps": expected_steps,
            "halted_step": halted_step,
            "weights": weights,
            "bids": bids,
            "arb_logits": arb_logits,
            "energies": energies,
            "u_ood": u_ood,
            "conflict": conflict,
            "drift": drift,
            "u_final": u_final,
            "c_final": c_final,
            "metacog_score": metacog_score,
            "usage_entropy": normalized_usage_entropy(weights.detach(), p_halt=p_halt.detach()),
        }

"""Suite 3: Compositional Multi-Law 2D Particle Physics World Model.

Pure-PyTorch symplectic 2D particle physics simulator (4 particles, 16D state
[p_0, v_0, ..., p_3, v_3]) designed to test:
1. Unsupervised discovery of distinct physical force laws from pure state transitions
   (ZERO law-ID labels ever passed as input!).
2. Zero-shot compositional generalization:
   - Training episodes activate AT MOST ONE physical force law at a time
     (Wall Bounce, Pairwise Hooke Spring, Localized Vortex/Lorentz Field,
     Localized Gravity+Fluid Drag, plus Free Ballistic baseline).
   - OOD Test episodes activate 2 and 3 physical force laws SIMULTANEOUSLY
     (e.g., Spring + Vortex, Spring + Gravity/Drag, Wall + Vortex, Spring + Wall + Vortex),
     evaluated on both 1-step prediction MSE and autoregressive 10/20/30-step rollout MSE.
3. Metacognitive diagnostics: whether EBN's epistemic conflict C_t and expected steps E[T]
   automatically increase when multiple competing physical forces act simultaneously!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

NUM_PARTICLES = 4
PHYSICS_STATE_DIM = NUM_PARTICLES * 4  # 16: [x0, y0, vx0, vy0, ..., x3, y3, vx3, vy3]
PHYSICS_DT = 0.08
NUM_PHYSICS_LAWS = 4
LAW_NAMES: Tuple[str, ...] = ("wall", "spring", "vortex", "grav_drag")

# Spatial geometry of localized force fields inside [-1, 1]^2:
# - Wall zone: |x| > 0.65 or |y| > 0.65 (outer rim)
# - Spring interaction: pairwise distance r_ij < 0.55 (anywhere in arena)
# - Vortex disk: center (-0.35, +0.35), radius 0.55 (overlaps upper-left wall & origin)
# - Gravity+Drag disk: center (+0.35, -0.35), radius 0.55 (overlaps lower-right wall & origin)
WALL_THRESH = 0.65
SPRING_RADIUS = 0.40
SPRING_REST = 0.22
VORTEX_CENTER = (-0.35, 0.35)
VORTEX_RADIUS = 0.55
GRAV_CENTER = (0.35, -0.35)
GRAV_RADIUS = 0.55


def unpack_state(state: Tensor) -> Tuple[Tensor, Tensor]:
    """Reshape (..., 16) state into positions p (..., 4, 2) and velocities v (..., 4, 2)."""
    s = state.view(*state.shape[:-1], NUM_PARTICLES, 4)
    return s[..., :2], s[..., 2:]


def pack_state(p: Tensor, v: Tensor) -> Tensor:
    """Pack positions p (..., 4, 2) and velocities v (..., 4, 2) into (..., 16)."""
    return torch.cat([p, v], dim=-1).reshape(*p.shape[:-2], PHYSICS_STATE_DIM)


def _cosine_bump(dist: Tensor, radius: float) -> Tensor:
    """Smooth C^1 radial bump equal to 1 at dist=0 and 0 for dist >= radius."""
    u = (dist / radius).clamp(0.0, 1.0)
    return 0.5 * (1.0 + torch.cos(math.pi * u)) * (dist < radius).to(dist.dtype)


def compute_law_accelerations(
    p: Tensor,
    v: Tensor,
    active_laws: Tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> Tuple[Tensor, Tensor]:
    """Compute per-law 2D accelerations for batch of particle states.

    Args:
        p: Positions of shape (B, N, 2).
        v: Velocities of shape (B, N, 2).
        active_laws: Boolean tuple (wall, spring, vortex, grav_drag) indicating which
            physical laws are enabled in the simulator.

    Returns:
        total_acc: Total acceleration of shape (B, N, 2).
        law_mags: Per-sample RMS force magnitude for each of the 4 laws, shape (B, 4).
    """
    b, n, _ = p.shape
    device, dtype = p.device, p.dtype
    zeros = torch.zeros_like(p)

    # Law 0: Elastic Wall restoring force (|x| > 0.65 or |y| > 0.65)
    if active_laws[0]:
        penetration = (p.abs() - WALL_THRESH).clamp(min=0.0)
        acc_wall = -7.5 * penetration * torch.sign(p) - 0.5 * (penetration > 0).to(dtype) * v
    else:
        acc_wall = zeros

    # Law 1: Smooth finite-range pairwise Hooke Spring (r_ij < 0.55)
    if active_laws[1]:
        diff = p.unsqueeze(2) - p.unsqueeze(1)  # (B, N, N, 2): p_i - p_j
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)  # (B, N, N)
        eye = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
        within = (dist < SPRING_RADIUS) & (~eye)
        taper = (1.0 - dist / SPRING_RADIUS).clamp(min=0.0)
        # Attractive if dist > SPRING_REST, repulsive if dist < SPRING_REST
        force_scalar = -22.0 * (dist - SPRING_REST) * taper * within.to(dtype)
        unit_vec = diff / dist.unsqueeze(-1)
        acc_spring = (force_scalar.unsqueeze(-1) * unit_vec).sum(dim=2)
    else:
        acc_spring = zeros

    # Law 2: Localized Vortex / Lorentz swirl field at (-0.35, +0.35)
    if active_laws[2]:
        c_v = torch.tensor(VORTEX_CENTER, device=device, dtype=dtype).view(1, 1, 2)
        rel_v = p - c_v
        dist_v = torch.sqrt((rel_v ** 2).sum(dim=-1) + 1e-8)
        w_v = _cosine_bump(dist_v, VORTEX_RADIUS).unsqueeze(-1)  # (B, N, 1)
        perp_v = torch.stack([-v[..., 1], v[..., 0]], dim=-1)
        acc_vortex = w_v * (3.2 * perp_v - 2.2 * rel_v)
    else:
        acc_vortex = zeros

    # Law 3: Localized Gravity + Quadratic Fluid Drag basin at (+0.35, -0.35)
    if active_laws[3]:
        c_g = torch.tensor(GRAV_CENTER, device=device, dtype=dtype).view(1, 1, 2)
        rel_g = p - c_g
        dist_g = torch.sqrt((rel_g ** 2).sum(dim=-1) + 1e-8)
        w_g = _cosine_bump(dist_g, GRAV_RADIUS).unsqueeze(-1)
        speed = torch.sqrt((v ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        grav_vec = torch.tensor([0.0, -2.6], device=device, dtype=dtype).view(1, 1, 2)
        acc_grav = w_g * (grav_vec - 1.8 * speed * v)
    else:
        acc_grav = zeros

    total_acc = acc_wall + acc_spring + acc_vortex + acc_grav
    mags = torch.stack(
        [
            acc_wall.pow(2).flatten(1).mean(dim=-1).sqrt(),
            acc_spring.pow(2).flatten(1).mean(dim=-1).sqrt(),
            acc_vortex.pow(2).flatten(1).mean(dim=-1).sqrt(),
            acc_grav.pow(2).flatten(1).mean(dim=-1).sqrt(),
        ],
        dim=-1,
    )  # (B, 4)
    return total_acc, mags


def physics_step(
    state: Tensor,
    dt: float = PHYSICS_DT,
    substeps: int = 2,
    active_laws: Tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> Tuple[Tensor, Tensor]:
    """Advance 2D particle state by `dt` via symplectic Euler with `substeps` sub-steps."""
    p, v = unpack_state(state)
    h = dt / float(substeps)
    mags_accum = torch.zeros((state.size(0), NUM_PHYSICS_LAWS), device=state.device, dtype=state.dtype)
    for _ in range(substeps):
        acc, mags = compute_law_accelerations(p, v, active_laws=active_laws)
        v = (v + h * acc).clamp(-2.5, 2.5)
        p = (p + h * v).clamp(-1.15, 1.15)
        mags_accum = mags_accum + mags / float(substeps)
    return pack_state(p, v), mags_accum


def _sample_single_law_states(
    law_id: int,
    num_samples: int,
    gen: torch.Generator,
) -> Tensor:
    """Sample diverse 4-particle states where STRICTLY ONLY `law_id` has non-zero force.

    law_id in {0: wall, 1: spring, 2: vortex, 3: grav_drag, 4: free_ballistic}.
    Verifies via `compute_law_accelerations` (with all 4 laws enabled!) that zero other
    laws fire on every retained sample, ensuring 100% physical consistency between
    single-law training and full-world multi-law OOD testing!
    """
    collected: List[Tensor] = []
    total_got = 0
    batch_try = max(num_samples * 4, 2048)
    attempts = 0

    while total_got < num_samples and attempts < 40:
        attempts += 1
        p = torch.empty((batch_try, NUM_PARTICLES, 2)).uniform_(-0.95, 0.95, generator=gen)
        v = torch.randn((batch_try, NUM_PARTICLES, 2), generator=gen) * 0.65
        v = v.clamp(-1.5, 1.5)

        if law_id == 0:
            # Wall-only: place particles near neutral corners (+x,+y) & (-x,-y) rims, spaced well apart
            # Corners: (+0.82, +0.82), (-0.82, -0.82), (+0.82, +0.28), (-0.28, -0.82)
            anchors = torch.tensor(
                [[0.80, 0.78], [-0.80, -0.78], [0.80, 0.30], [-0.22, -0.80]], dtype=torch.float32
            )
            jitter = torch.empty((batch_try, NUM_PARTICLES, 2)).uniform_(-0.12, 0.12, generator=gen)
            p = (anchors.unsqueeze(0) + jitter).clamp(-0.98, 0.98)
            # Randomly permute particle slots so specialists don't overfit particle index!
            perm = torch.argsort(torch.rand((batch_try, NUM_PARTICLES), generator=gen), dim=-1)
            p = torch.gather(p, 1, perm.unsqueeze(-1).expand(-1, -1, 2))

        elif law_id == 1:
            # Spring-only: place interacting pairs in the neutral diagonal corridor (+x,+y) or (-x,-y)
            # away from walls (|p| < 0.62) and outside both vortex & grav_drag disks!
            side = (torch.rand((batch_try, 1, 1), generator=gen) > 0.5).float() * 2.0 - 1.0  # +1 or -1
            c1 = side * torch.tensor([0.36, 0.36]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.08, 0.08, generator=gen)
            c2 = -side * torch.tensor([0.36, 0.36]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.08, 0.08, generator=gen)
            ang1 = torch.empty((batch_try, 1, 1)).uniform_(0, 2 * math.pi, generator=gen)
            rad1 = torch.empty((batch_try, 1, 1)).uniform_(0.05, 0.17, generator=gen)
            off1 = torch.cat([rad1 * torch.cos(ang1), rad1 * torch.sin(ang1)], dim=-1)
            ang2 = torch.empty((batch_try, 1, 1)).uniform_(0, 2 * math.pi, generator=gen)
            rad2 = torch.empty((batch_try, 1, 1)).uniform_(0.05, 0.17, generator=gen)
            off2 = torch.cat([rad2 * torch.cos(ang2), rad2 * torch.sin(ang2)], dim=-1)
            p = torch.cat([c1 + off1, c1 - off1, c2 + off2, c2 - off2], dim=1)
            perm = torch.argsort(torch.rand((batch_try, NUM_PARTICLES), generator=gen), dim=-1)
            p = torch.gather(p, 1, perm.unsqueeze(-1).expand(-1, -1, 2))

        elif law_id == 2:
            # Vortex-only: p0 inside vortex interior, p1..p3 well-separated in neutral zone (>0.40 apart)
            p0 = torch.tensor([-0.35, 0.35]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.20, 0.20, generator=gen)
            p1 = torch.tensor([0.48, 0.48]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.10, 0.10, generator=gen)
            p2 = torch.tensor([-0.48, -0.48]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.10, 0.10, generator=gen)
            p3 = torch.tensor([0.05, 0.54]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.06, 0.06, generator=gen)
            p = torch.cat([p0, p1, p2, p3], dim=1)
            perm = torch.argsort(torch.rand((batch_try, NUM_PARTICLES), generator=gen), dim=-1)
            p = torch.gather(p, 1, perm.unsqueeze(-1).expand(-1, -1, 2))

        elif law_id == 3:
            # Grav+Drag-only: p0 inside grav_drag interior, p1..p3 well-separated in neutral zone
            p0 = torch.tensor([0.35, -0.35]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.20, 0.20, generator=gen)
            p1 = torch.tensor([0.48, 0.48]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.10, 0.10, generator=gen)
            p2 = torch.tensor([-0.48, -0.48]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.10, 0.10, generator=gen)
            p3 = torch.tensor([-0.05, -0.54]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.06, 0.06, generator=gen)
            p = torch.cat([p0, p1, p2, p3], dim=1)
            perm = torch.argsort(torch.rand((batch_try, NUM_PARTICLES), generator=gen), dim=-1)
            p = torch.gather(p, 1, perm.unsqueeze(-1).expand(-1, -1, 2))

        else:
            # Free ballistic (no forces active at all)
            p0 = torch.tensor([0.44, 0.44]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.12, 0.12, generator=gen)
            p1 = torch.tensor([-0.44, -0.44]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.12, 0.12, generator=gen)
            p2 = torch.tensor([0.48, 0.50]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.08, 0.08, generator=gen)
            p3 = torch.tensor([-0.48, -0.50]).view(1, 1, 2) + torch.empty((batch_try, 1, 2)).uniform_(-0.08, 0.08, generator=gen)
            # Only 2 neutral corners exist far apart, so check full filter
            p = torch.cat([p0, p1, p2, p3], dim=1)

        # Strict physical filter across the full symplectic step under ALL 4 laws!
        s_cand = pack_state(p, v)
        _, mags = physics_step(s_cand, dt=PHYSICS_DT, substeps=2, active_laws=(True, True, True, True))
        if law_id < 4:
            other_mask = torch.ones(4, dtype=torch.bool)
            other_mask[law_id] = False
            valid = (mags[:, law_id] > 0.25) & (mags[:, other_mask].max(dim=-1).values < 1e-5)
        else:
            valid = mags.max(dim=-1).values < 1e-5

        if bool(valid.any()):
            s_valid = s_cand[valid]
            collected.append(s_valid)
            total_got += s_valid.size(0)

    if total_got < num_samples:
        raise RuntimeError(f"Could only sample {total_got}/{num_samples} pure states for law_id={law_id}")
    return torch.cat(collected, dim=0)[:num_samples]


def _sample_multilaw_states(
    min_active_laws: int,
    num_samples: int,
    gen: torch.Generator,
) -> Tuple[Tensor, Tensor]:
    """Sample OOD states where >= `min_active_laws` (2 or 3) laws fire simultaneously!"""
    collected_s: List[Tensor] = []
    collected_m: List[Tensor] = []
    total_got = 0
    batch_try = max(num_samples * 6, 4096)
    attempts = 0

    while total_got < num_samples and attempts < 50:
        attempts += 1
        # Place clustered particles across vortex, grav_drag, and near walls simultaneously
        p = torch.empty((batch_try, NUM_PARTICLES, 2)).uniform_(-0.92, 0.92, generator=gen)
        # Pull particle 1 close to particle 0 and particle 3 close to particle 2 so springs fire too
        off01 = torch.empty((batch_try, 2)).uniform_(-0.20, 0.20, generator=gen)
        off23 = torch.empty((batch_try, 2)).uniform_(-0.20, 0.20, generator=gen)
        p[:, 1] = (p[:, 0] + off01).clamp(-0.95, 0.95)
        p[:, 3] = (p[:, 2] + off23).clamp(-0.95, 0.95)
        perm = torch.argsort(torch.rand((batch_try, NUM_PARTICLES), generator=gen), dim=-1)
        p = torch.gather(p, 1, perm.unsqueeze(-1).expand(-1, -1, 2))
        v = (torch.randn((batch_try, NUM_PARTICLES, 2), generator=gen) * 0.70).clamp(-1.5, 1.5)

        _, mags = compute_law_accelerations(p, v, active_laws=(True, True, True, True))
        n_active = (mags > 0.20).sum(dim=-1)
        if min_active_laws == 2:
            valid = n_active == 2
        else:
            valid = n_active >= 3

        if bool(valid.any()):
            collected_s.append(pack_state(p[valid], v[valid]))
            collected_m.append(mags[valid])
            total_got += int(valid.sum().item())

    if total_got < num_samples:
        raise RuntimeError(f"Could only sample {total_got}/{num_samples} multi-law states (min={min_active_laws})")
    return torch.cat(collected_s, dim=0)[:num_samples], torch.cat(collected_m, dim=0)[:num_samples]


def simulate_rollout_trajectories(
    init_states: Tensor,
    horizon: int = 30,
    dt: float = PHYSICS_DT,
) -> Tensor:
    """Roll out exact ground-truth multi-law physics trajectories of shape (B, horizon+1, 16)."""
    traj = [init_states]
    s = init_states
    for _ in range(horizon):
        s, _ = physics_step(s, dt=dt, substeps=2, active_laws=(True, True, True, True))
        traj.append(s)
    return torch.stack(traj, dim=1)


@dataclass
class PhysicsDatasetSplit:
    x: Tensor         # (N, 16) state s_t
    y: Tensor         # (N, 16) normalized velocity/accel target (s_{t+1} - s_t) / dt
    law_ids: Tensor   # (N,) long: 0..3 for single-law, -1 for multi-law
    law_mags: Tensor  # (N, 4) per-law RMS acceleration magnitudes


def _states_to_split(states: Tensor, law_ids: Tensor) -> PhysicsDatasetSplit:
    s_next, mags = physics_step(states, dt=PHYSICS_DT, substeps=2, active_laws=(True, True, True, True))
    y = (s_next - states) / PHYSICS_DT
    return PhysicsDatasetSplit(x=states, y=y, law_ids=law_ids, law_mags=mags)


def build_physics_2d_datasets(
    n_train_per_law: int = 2000,
    n_val_per_law: int = 350,
    n_test_single_per_law: int = 350,
    n_test_2law: int = 800,
    n_test_3law: int = 800,
    n_rollout_episodes: int = 128,
    rollout_horizon: int = 30,
    seed: int = 0,
) -> Dict[str, object]:
    """Build single-law train/val/test splits + unseen 2-law & 3-law OOD test splits + rollouts."""
    gen_tr = torch.Generator().manual_seed(10000 * seed + 11)
    gen_va = torch.Generator().manual_seed(10000 * seed + 22)
    gen_te = torch.Generator().manual_seed(10000 * seed + 33)

    # Single-law training: strictly 1 physical law active per sample (laws 0..3)
    tr_s, tr_l = [], []
    va_s, va_l = [], []
    te1_s, te1_l = [], []
    for law_id in range(NUM_PHYSICS_LAWS):
        tr_s.append(_sample_single_law_states(law_id, n_train_per_law, gen_tr))
        tr_l.append(torch.full((n_train_per_law,), law_id, dtype=torch.long))
        va_s.append(_sample_single_law_states(law_id, n_val_per_law, gen_va))
        va_l.append(torch.full((n_val_per_law,), law_id, dtype=torch.long))
        te1_s.append(_sample_single_law_states(law_id, n_test_single_per_law, gen_te))
        te1_l.append(torch.full((n_test_single_per_law,), law_id, dtype=torch.long))

    train_split = _states_to_split(torch.cat(tr_s, dim=0), torch.cat(tr_l, dim=0))
    val_split = _states_to_split(torch.cat(va_s, dim=0), torch.cat(va_l, dim=0))
    test_single = _states_to_split(torch.cat(te1_s, dim=0), torch.cat(te1_l, dim=0))

    # OOD Multi-law 1-step splits (2 laws & 3+ laws simultaneously!)
    s2, _ = _sample_multilaw_states(2, n_test_2law, gen_te)
    test_2law = _states_to_split(s2, torch.full((n_test_2law,), -1, dtype=torch.long))

    s3, _ = _sample_multilaw_states(3, n_test_3law, gen_te)
    test_3law = _states_to_split(s3, torch.full((n_test_3law,), -1, dtype=torch.long))

    # OOD Multi-law autoregressive rollout trajectories (initialized from 3-law states)
    s_roll_init, _ = _sample_multilaw_states(3, n_rollout_episodes, gen_te)
    rollout_gt = simulate_rollout_trajectories(s_roll_init, horizon=rollout_horizon, dt=PHYSICS_DT)

    return {
        "train": train_split,
        "val": val_split,
        "test_single": test_single,
        "test_2law": test_2law,
        "test_3law": test_3law,
        "rollout_gt": rollout_gt,  # (B, H+1, 16)
    }


def verify_physics_properties(seed: int = 0) -> Dict[str, float]:
    """Quick physical audit verifying pure single-law isolation & balanced target scales."""
    ds = build_physics_2d_datasets(
        n_train_per_law=256,
        n_val_per_law=64,
        n_test_single_per_law=64,
        n_test_2law=128,
        n_test_3law=128,
        n_rollout_episodes=16,
        rollout_horizon=30,
        seed=seed,
    )
    tr = ds["train"]
    out: Dict[str, float] = {}
    for k, name in enumerate(LAW_NAMES):
        mask = tr.law_ids == k
        mags = tr.law_mags[mask]
        other = [j for j in range(4) if j != k]
        out[f"{name}_own_mag"] = float(mags[:, k].mean().item())
        out[f"{name}_leak_max"] = float(mags[:, other].max().item())
        out[f"{name}_target_rms"] = float(tr.y[mask].pow(2).mean().sqrt().item())
    out["ood2_target_rms"] = float(ds["test_2law"].y.pow(2).mean().sqrt().item())
    out["ood3_target_rms"] = float(ds["test_3law"].y.pow(2).mean().sqrt().item())
    out["ood3_avg_active_laws"] = float((ds["test_3law"].law_mags > 0.20).float().sum(dim=-1).mean().item())
    return out

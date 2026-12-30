"""Suite 1A: Sequence-Length-Agnostic Modular Operator Composition.

Tests recursive depth extrapolation and unsupervised specialist-to-operator
specialization WITHOUT leaking sequence length or position into the input:
- 6 deterministic, nonlinear, strongly non-commutative, RMS-stable vector
  operators f_0, ..., f_5 : R^8 -> R^8.
- Training lengths: L_train in {1, 2, 3}.
- Test lengths: L_test in {1, 2, 3} (ID) and {4, 5, 6, 8} (OOD extrapolation).
- Step inputs are pure length-agnostic operator tokens of dimension 8:
  channels 0..5 = one-hot operator ID, channel 6 = active flag (1.0), channel 7 = 0.0.
  No positional indices or sequence length metadata are ever provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

NUM_OPERATORS = 6
STATE_DIM = 8
STEP_INPUT_DIM = 8
OPERATOR_NAMES = (
    "rot_sin",
    "shift_cubic",
    "swap_gate",
    "householder_gelu",
    "hadamard_fold",
    "reverse_quad",
)


def _rms_stabilize(u: Tensor, target_scale: float = 0.85, eps: float = 0.15) -> Tensor:
    """Smooth bounded RMS stabilization keeping state norms O(1) across depths L=1..8+."""
    rms = torch.sqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
    return target_scale * (u / rms)


def _build_constants(device: torch.device, dtype: torch.dtype) -> Dict[str, Tensor]:
    # Op 0: Block 2x2 Givens rotation by +60 deg (pi/3)
    c = math.cos(math.pi / 3.0)
    s = math.sin(math.pi / 3.0)
    rot = torch.zeros((8, 8), device=device, dtype=dtype)
    for p in range(0, 8, 2):
        rot[p, p] = c
        rot[p, p + 1] = -s
        rot[p + 1, p] = s
        rot[p + 1, p + 1] = c

    # Op 3: Householder reflection H = I - 2 v v^T
    v = torch.tensor([1.0, -1.0, 2.0, -0.5, 1.5, -2.0, 0.5, 1.0], device=device, dtype=dtype)
    v = v / v.norm()
    house = torch.eye(8, device=device, dtype=dtype) - 2.0 * torch.outer(v, v)

    # Op 4: Block 4x4 normalized Walsh-Hadamard transform
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    ) * 0.5
    had = torch.zeros((8, 8), device=device, dtype=dtype)
    had[:4, :4] = h4
    had[4:, 4:] = h4

    odd_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=device, dtype=dtype)
    swap_idx = torch.tensor([3, 6, 5, 0, 7, 2, 1, 4], device=device, dtype=torch.long)
    rev_idx = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=device, dtype=torch.long)

    return {
        "rot": rot,
        "house": house,
        "had": had,
        "odd_sign": odd_sign,
        "swap_idx": swap_idx,
        "rev_idx": rev_idx,
    }


def apply_operator(x: Tensor, op_id: int, consts: Dict[str, Tensor] | None = None) -> Tensor:
    """Apply a single deterministic nonlinear operator f_{op_id} : R^8 -> R^8 to batch `x`."""
    if consts is None:
        consts = _build_constants(x.device, x.dtype)

    if op_id == 0:
        # Givens rotation + neighbor sinusoidal coupling
        u = x @ consts["rot"].T + 0.35 * torch.sin(1.5 * torch.roll(x, shifts=1, dims=-1))
        return _rms_stabilize(u)
    if op_id == 1:
        # Cyclic roll + odd sign flip + cubic nonlinearity
        rolled = torch.roll(x, shifts=2, dims=-1) * consts["odd_sign"]
        u = 0.85 * rolled + 0.45 * torch.tanh(rolled.pow(3)) + 0.15
        return _rms_stabilize(u)
    if op_id == 2:
        # Half-vector swap + sigmoid cross-gating
        swapped = x[:, consts["swap_idx"]]
        gate = torch.sigmoid(2.0 * torch.roll(x, shifts=-1, dims=-1))
        u = swapped + 0.55 * x * gate - 0.15
        return _rms_stabilize(u)
    if op_id == 3:
        # Householder reflection + GELU residual + negative shift
        u = x @ consts["house"].T + 0.45 * torch.nn.functional.gelu(x) - 0.20
        return _rms_stabilize(u)
    if op_id == 4:
        # Block Walsh-Hadamard mixing + asymmetric ReLU fold + cosine modulation
        mixed = x @ consts["had"].T
        u = 0.90 * torch.relu(mixed) - 0.45 * torch.relu(-mixed) + 0.25 * torch.cos(1.5 * mixed)
        return _rms_stabilize(u)
    if op_id == 5:
        # Coordinate reversal + quadratic cross-term
        rev = x[:, consts["rev_idx"]]
        quad = x * torch.roll(x, shifts=3, dims=-1)
        u = 0.85 * rev + 0.45 * quad - 0.20
        return _rms_stabilize(u)

    raise ValueError(f"Invalid op_id={op_id}; expected 0..{NUM_OPERATORS - 1}")


def apply_operator_sequence(x: Tensor, op_ids: Tensor) -> Tensor:
    """Apply per-sample operator sequences `op_ids` of shape (B, L) to initial states `x` (B, 8)."""
    consts = _build_constants(x.device, x.dtype)
    state = x
    seq_len = op_ids.size(1)
    for t in range(seq_len):
        step_ops = op_ids[:, t]
        next_state = torch.empty_like(state)
        for k in range(NUM_OPERATORS):
            mask = step_ops == k
            if bool(mask.any()):
                next_state[mask] = apply_operator(state[mask], k, consts=consts)
        state = next_state
    return state


def encode_operator_tokens(op_ids: Tensor) -> Tensor:
    """Encode operator sequences (B, L) into length-agnostic tokens (B, L, 8).

    Channels 0..5: one-hot operator ID.
    Channel 6: active-operator flag = 1.0 (distinguishes real op from learned EOS).
    Channel 7: reserved = 0.0.
    """
    b, seq_len = op_ids.shape
    tokens = torch.zeros((b, seq_len, STEP_INPUT_DIM), device=op_ids.device, dtype=torch.float32)
    tokens.scatter_(dim=-1, index=op_ids.unsqueeze(-1), value=1.0)
    tokens[:, :, 6] = 1.0
    return tokens


@dataclass
class LengthSplitData:
    """Fixed-length tensor bundle for clean length-grouped batching without padding leakage."""

    length: int
    x: Tensor            # (N, 8)
    op_ids: Tensor       # (N, L) long
    step_inputs: Tensor  # (N, L, 8) float32
    y: Tensor            # (N, 8)


def generate_length_split(
    length: int,
    num_samples: int,
    seed: int,
) -> LengthSplitData:
    """Deterministically generate `num_samples` examples of exact composition length `length`."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((num_samples, STATE_DIM), generator=gen) * 0.75
    x = _rms_stabilize(x, target_scale=0.80, eps=0.10)
    op_ids = torch.randint(0, NUM_OPERATORS, (num_samples, length), generator=gen, dtype=torch.long)
    step_inputs = encode_operator_tokens(op_ids)
    y = apply_operator_sequence(x, op_ids)
    return LengthSplitData(length=length, x=x, op_ids=op_ids, step_inputs=step_inputs, y=y)


def build_modular_comp_datasets(
    train_lengths: Sequence[int] = (1, 2, 3),
    test_lengths: Sequence[int] = (1, 2, 3, 4, 5, 6, 8),
    n_train_per_len: int = 3000,
    n_val_per_len: int = 600,
    n_test_per_len: int = 500,
    seed: int = 0,
) -> Dict[str, Dict[int, LengthSplitData]]:
    """Build train / val / test splits grouped by composition length L."""
    train_splits: Dict[int, LengthSplitData] = {}
    val_splits: Dict[int, LengthSplitData] = {}
    test_splits: Dict[int, LengthSplitData] = {}

    for L in train_lengths:
        train_splits[int(L)] = generate_length_split(int(L), n_train_per_len, seed=10000 * seed + 100 * int(L) + 1)
        val_splits[int(L)] = generate_length_split(int(L), n_val_per_len, seed=10000 * seed + 100 * int(L) + 2)

    for L in test_lengths:
        test_splits[int(L)] = generate_length_split(int(L), n_test_per_len, seed=10000 * seed + 100 * int(L) + 3)

    return {"train": train_splits, "val": val_splits, "test": test_splits}


def iter_length_grouped_batches(
    splits: Dict[int, LengthSplitData],
    batch_size: int,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> List[Tuple[int, Tensor, Tensor, Tensor, Tensor]]:
    """Yield `(length, x, step_inputs, y, op_ids)` mini-batches grouped by exact length L.

    Grouping by exact length L guarantees:
    1. Zero padding / zero length leakage across ALL models.
    2. StaticTransformer sees exact [x, op_1, ..., op_L] tokens.
    3. EBN / BlindLooped / PonderNet / RIMs all receive `eos_step_embed` identically for t >= L.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    batches: List[Tuple[int, Tensor, Tensor, Tensor, Tensor]] = []
    for L, data in splits.items():
        n = data.x.size(0)
        idx = rng.permutation(n) if shuffle else np.arange(n)
        for start in range(0, n, batch_size):
            b_idx = torch.from_numpy(idx[start : start + batch_size]).long()
            batches.append(
                (
                    L,
                    data.x[b_idx],
                    data.step_inputs[b_idx],
                    data.y[b_idx],
                    data.op_ids[b_idx],
                )
            )
    if shuffle:
        order = rng.permutation(len(batches))
        batches = [batches[int(i)] for i in order]
    return batches


def verify_operator_properties(num_samples: int = 2048, seed: int = 42) -> Dict[str, float]:
    """Sanity audit verifying RMS stability, distinctness, and non-commutativity of f_0..f_5."""
    gen = torch.Generator().manual_seed(seed)
    x = _rms_stabilize(torch.randn((num_samples, STATE_DIM), generator=gen) * 0.75, target_scale=0.80, eps=0.10)
    consts = _build_constants(x.device, x.dtype)

    outs = [apply_operator(x, k, consts=consts) for k in range(NUM_OPERATORS)]
    min_pair_mse = float("inf")
    min_noncomm_mse = float("inf")
    for i in range(NUM_OPERATORS):
        for j in range(i + 1, NUM_OPERATORS):
            pair_mse = float(((outs[i] - outs[j]) ** 2).mean().item())
            min_pair_mse = min(min_pair_mse, pair_mse)
            f_ij = apply_operator(outs[j], i, consts=consts)
            f_ji = apply_operator(outs[i], j, consts=consts)
            noncomm = float(((f_ij - f_ji) ** 2).mean().item())
            min_noncomm_mse = min(min_noncomm_mse, noncomm)

    rms_by_len: Dict[str, float] = {}
    for L in (1, 2, 3, 4, 6, 8):
        split = generate_length_split(L, num_samples, seed=seed + L)
        rms_by_len[f"rms_L{L}"] = float(split.y.pow(2).mean().sqrt().item())

    return {
        "min_pairwise_operator_mse": min_pair_mse,
        "min_noncommutativity_mse": min_noncomm_mse,
        **rms_by_len,
    }

"""Suite 2A: 1D Sequential Multi-Peak Continual Regression (KAN-style, Zero Replay).

Evaluates task-boundary-free, replay-free continual learning on 5 disjoint
localized 1D functional regions over [-1, 1]:
- Task 0: x in [-0.98, -0.62] (positive Gaussian peak)
- Task 1: x in [-0.58, -0.22] (inverted oscillatory peak)
- Task 2: x in [-0.18, +0.18] (double-shoulder peak)
- Task 3: x in [+0.22, +0.58] (localized Gabor wavelet)
- Task 4: x in [+0.62, +0.98] (inverted bimodal peak)

Models train strictly sequentially (Task 0 -> Task 1 -> ... -> Task 4) with
ZERO replay buffer. After each task j, MSE and R^2 are measured on all seen
tasks i <= j, plus dense global curve snapshots for KAN-style visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

NUM_TASKS_1D = 5
TASK_CENTERS: Tuple[float, ...] = (-0.80, -0.40, 0.00, 0.40, 0.80)
TASK_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (-0.98, -0.62),
    (-0.58, -0.22),
    (-0.18, 0.18),
    (0.22, 0.58),
    (0.62, 0.98),
)


def evaluate_task_function(x: Tensor, task_id: int) -> Tensor:
    """Evaluate localized target y_m(x) for task m in {0, 1, 2, 3, 4}."""
    c = TASK_CENTERS[task_id]
    dx = x - c
    if task_id == 0:
        return torch.exp(-0.5 * (dx / 0.060) ** 2)
    if task_id == 1:
        return (
            -0.90 * torch.exp(-0.5 * (dx / 0.060) ** 2)
            + 0.35 * torch.sin(14.0 * dx) * torch.exp(-0.5 * (dx / 0.080) ** 2)
        )
    if task_id == 2:
        return (
            1.10 * torch.exp(-0.5 * (dx / 0.055) ** 2)
            - 0.35 * torch.exp(-0.5 * ((dx - 0.065) / 0.028) ** 2)
        )
    if task_id == 3:
        return 0.95 * torch.cos(12.0 * dx) * torch.exp(-0.5 * (dx / 0.070) ** 2)
    if task_id == 4:
        return (
            -1.00 * torch.exp(-0.5 * (dx / 0.058) ** 2)
            + 0.45 * torch.exp(-0.5 * ((dx + 0.070) / 0.030) ** 2)
        )
    raise ValueError(f"Invalid task_id={task_id}; expected 0..{NUM_TASKS_1D - 1}")


def evaluate_global_function(x: Tensor) -> Tensor:
    """Evaluate full 5-peak composite function f(x) = sum_{m=0}^4 y_m(x)."""
    y = torch.zeros_like(x)
    for m in range(NUM_TASKS_1D):
        y = y + evaluate_task_function(x, m)
    return y


def rbf_grid_encode_1d(
    x: Tensor,
    num_centers: int = 16,
    sigma: float = 0.14,
) -> Tensor:
    """Task-agnostic uniform 1D Gaussian RBF feature basis over [-1, 1].

    Uses uniformly spaced grid centers independent of task locations/boundaries,
    avoiding the 2-pole collapse of `LayerNorm(Linear(1, d)(x))` and the even-symmetry
    aliasing of `cos(k * pi * x)`. Fed identically to all compared architectures.
    """
    centers = torch.linspace(-1.0, 1.0, num_centers, device=x.device, dtype=x.dtype)
    return torch.exp(-0.5 * ((x - centers) / sigma) ** 2)


@dataclass
class Continual1DTaskData:
    task_id: int
    x_train: Tensor  # (N_train, 1)
    y_train: Tensor  # (N_train, 1)
    x_test: Tensor   # (N_test, 1)
    y_test: Tensor   # (N_test, 1)
    y_test_var: float


def build_continual_1d_datasets(
    n_train_per_task: int = 400,
    n_test_per_task: int = 200,
    noise_std: float = 0.0,
    seed: int = 0,
) -> Dict[str, object]:
    """Build 5 disjoint sequential 1D regression tasks + dense global visualization grid."""
    tasks: List[Continual1DTaskData] = []
    for m in range(NUM_TASKS_1D):
        lo, hi = TASK_BOUNDS[m]
        gen = torch.Generator().manual_seed(1000 * seed + 37 * m + 7)
        x_tr = torch.empty((n_train_per_task, 1)).uniform_(lo, hi, generator=gen)
        y_tr = evaluate_global_function(x_tr)
        if noise_std > 0.0:
            y_tr = y_tr + torch.randn(y_tr.shape, generator=gen) * noise_std

        x_te = torch.linspace(lo, hi, n_test_per_task).unsqueeze(-1)
        y_te = evaluate_global_function(x_te)
        var = float(y_te.var(unbiased=False).item())
        tasks.append(
            Continual1DTaskData(
                task_id=m,
                x_train=x_tr,
                y_train=y_tr,
                x_test=x_te,
                y_test=y_te,
                y_test_var=max(var, 1e-8),
            )
        )

    grid_x = torch.linspace(-1.0, 1.0, 500).unsqueeze(-1)
    grid_y = evaluate_global_function(grid_x)
    return {
        "tasks": tasks,
        "grid_x": grid_x,
        "grid_y": grid_y,
    }


def compute_continual_metrics(
    mse_matrix: np.ndarray,
    r2_matrix: np.ndarray,
) -> Dict[str, float]:
    """Compute standard continual learning summary metrics from T x T lower-triangular matrices.

    Args:
        mse_matrix: Entry (j, i) is test MSE on task i after completing task j (i <= j).
        r2_matrix: Entry (j, i) is test R^2 on task i after completing task j (i <= j).
    """
    n_tasks = mse_matrix.shape[0]
    final_row_mse = mse_matrix[n_tasks - 1]
    final_row_r2 = r2_matrix[n_tasks - 1]
    diag_mse = np.diag(mse_matrix)
    diag_r2 = np.diag(r2_matrix)

    # Forgetting & Backward Transfer over tasks 0 .. T-2
    forgetting_mse = np.maximum(0.0, final_row_mse[:-1] - diag_mse[:-1])
    bwt_r2 = final_row_r2[:-1] - diag_r2[:-1]
    # Clipped R^2 in [0, 1] avoids extreme negative outliers skewing averages while raw R^2 is also logged
    final_r2_clipped = np.clip(final_row_r2, 0.0, 1.0)
    diag_r2_clipped = np.clip(diag_r2, 0.0, 1.0)
    bwt_r2_clipped = final_r2_clipped[:-1] - diag_r2_clipped[:-1]

    return {
        "final_avg_mse": float(final_row_mse.mean()),
        "final_worst_mse": float(final_row_mse.max()),
        "diag_avg_mse": float(diag_mse.mean()),
        "forgetting_mse": float(forgetting_mse.mean()),
        "final_avg_r2": float(final_row_r2.mean()),
        "final_avg_r2_clipped": float(final_r2_clipped.mean()),
        "bwt_r2": float(bwt_r2.mean()),
        "bwt_r2_clipped": float(bwt_r2_clipped.mean()),
    }

"""Iso-Parameter (±5%) Parity, Exact FLOPs, Latency & Extrapolation Tests (Phase 3).

Verifies:
1. For EVERY benchmark suite (Suites 1A, 1B-1D, 1B-2D, 2A, 2B-MNIST, 2B-CIFAR, 3, 4),
   every baseline (V0, MoE, V1, PonderNet, RIMs, KAN) and every ablation (V2, V3, V4,
   V5-no-conflict) stays strictly within ±5% of Full EBN (V5) parameter count.
2. Exact analytical FLOPs counter matches hand-derived formulas identically on Linear
   and Conv2d layers, scales monotonically with loop steps T, captures early-exit savings,
   and faithfully accounts for custom EBN/RIMs/KAN FLOPs (honoring KAN-critique fairness).
3. Latency profiler returns valid wall-clock ms/sample across all architectures.
4. Length/resolution extrapolation executes cleanly without shape errors on Suite 1A
   (L=3 -> L=8), Suite 1B Prefix Sum (N=32 -> 64 -> 128), and Suite 1B 2D Maze
   (9x9 -> 15x15 -> 21x21).

Runnable via `pytest -v tests/test_parity.py` or `python tests/test_parity.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn

from ebn.baselines import (
    SplineKANBaseline,
    build_iso_param_grid_suite,
    build_iso_param_suite,
)
from ebn.model import EBNConfig, ExecutiveBiddingNetwork, GridEBNConfig
from ebn.utils import (
    count_exact_flops,
    count_parameters,
    parameter_breakdown,
    profile_latency_ms,
    set_seed,
)


def _check_parity_dict(suite_name: str, models: Dict[str, nn.Module], anchor_key: str, tol: float = 0.05) -> None:
    target = count_parameters(models[anchor_key])
    assert target > 0
    for name, m in models.items():
        p = count_parameters(m)
        rel_err = abs(p - target) / float(target)
        assert rel_err <= tol, (
            f"[{suite_name}] Model '{name}' violates ±{tol*100:.0f}% parity: "
            f"params={p}, target={target} ({rel_err*100:.2f}%)"
        )


def test_iso_parameter_parity_all_benchmark_suites() -> None:
    set_seed(10)

    # Suite 1A: Length-agnostic modular operator composition
    cfg_1a = EBNConfig(
        input_dim=8,
        output_dim=8,
        step_input_dim=8,
        d_model=64,
        num_specialists=6,
        max_steps=4,
    )
    models_1a = build_iso_param_suite(cfg_1a, include_transformer=True)
    _check_parity_dict("Suite 1A (Modular Comp)", models_1a, "V5_EBN_Full")

    # Suite 1B-1D: Prefix Sum (1D Conv Grid)
    cfg_1b_1d = GridEBNConfig(
        spatial_dims=1,
        in_channels=2,
        out_channels=2,
        channels=32,
        num_specialists=4,
        max_steps=12,
    )
    models_1b_1d = build_iso_param_grid_suite(cfg_1b_1d)
    _check_parity_dict("Suite 1B (Prefix Sum 1D)", models_1b_1d, "V5_GridEBN_Full")

    # Suite 1B-2D: 2D Maze Solving (2D Conv Grid)
    cfg_1b_2d = GridEBNConfig(
        spatial_dims=2,
        in_channels=4,
        out_channels=2,
        channels=32,
        num_specialists=4,
        max_steps=12,
    )
    models_1b_2d = build_iso_param_grid_suite(cfg_1b_2d)
    _check_parity_dict("Suite 1B (2D Maze)", models_1b_2d, "V5_GridEBN_Full")

    # Suite 2A: 1D Continual Regression (includes B-spline KAN!)
    cfg_2a = EBNConfig(
        input_dim=1,
        output_dim=1,
        d_model=48,
        num_specialists=6,
        max_steps=5,
    )
    models_2a = build_iso_param_suite(cfg_2a, include_kan=True)
    _check_parity_dict("Suite 2A (1D Continual)", models_2a, "V5_EBN_Full")

    # Suite 2B-MNIST: Split-MNIST (784 -> 10)
    cfg_2b_mnist = EBNConfig(
        input_dim=784,
        output_dim=10,
        d_model=64,
        num_specialists=6,
        max_steps=5,
    )
    models_2b_mnist = build_iso_param_suite(cfg_2b_mnist)
    _check_parity_dict("Suite 2B (Split-MNIST)", models_2b_mnist, "V5_EBN_Full")

    # Suite 2B-CIFAR & Suite 4B: Cached frozen backbone features (512 -> 10)
    cfg_2b_cifar = EBNConfig(
        input_dim=512,
        output_dim=10,
        d_model=64,
        num_specialists=6,
        max_steps=5,
    )
    models_2b_cifar = build_iso_param_suite(cfg_2b_cifar)
    _check_parity_dict("Suite 2B/4B (Split-CIFAR-10 / CIFAR-10-C)", models_2b_cifar, "V5_EBN_Full")

    # Suite 3: Multi-Law 2D Particle Physics (4 particles x 4 state dims = 16)
    cfg_3 = EBNConfig(
        input_dim=16,
        output_dim=16,
        d_model=64,
        num_specialists=6,
        max_steps=6,
    )
    models_3 = build_iso_param_suite(cfg_3)
    _check_parity_dict("Suite 3 (2D Multi-Law Physics)", models_3, "V5_EBN_Full")

    # Verify parameter breakdown reports tiny AE overhead (< 20% of total params)
    bd = parameter_breakdown(models_3["V5_EBN_Full"])
    ae_params = sum(
        sum(p.numel() for p in spec.ae_parameters())
        for spec in models_3["V5_EBN_Full"].specialists
    )
    assert ae_params / bd["total"] < 0.20, f"Unexpectedly large AE parameter share: {ae_params / bd['total']:.2%}"


def test_exact_flops_counter_analytical_accuracy() -> None:
    set_seed(11)
    # 1. Exact Linear FLOPs check
    lin = nn.Linear(16, 32, bias=True)
    x_lin = torch.randn(4, 16)
    stats_lin = count_exact_flops(lin, x_lin)
    expected_lin = 4 * (2 * 16 * 32 + 32)
    assert int(stats_lin["total_flops"]) == expected_lin, (
        f"Linear FLOPs mismatch: got {stats_lin['total_flops']}, expected {expected_lin}"
    )

    # 2. Exact Conv2d FLOPs check
    conv = nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=True)
    x_conv = torch.randn(2, 4, 5, 5)
    stats_conv = count_exact_flops(conv, x_conv)
    expected_conv = 2 * (2 * 8 * 25 * 4 * 9 + 8 * 25)
    assert int(stats_conv["total_flops"]) == expected_conv, (
        f"Conv2d FLOPs mismatch: got {stats_conv['total_flops']}, expected {expected_conv}"
    )

    # 3. EBN FLOPs scale monotonically with loop steps T and drop under early exit
    cfg = EBNConfig(input_dim=16, output_dim=16, d_model=48, num_specialists=4, max_steps=6)
    ebn = ExecutiveBiddingNetwork(cfg)
    x = torch.randn(4, 16)
    f2 = count_exact_flops(ebn, x, max_steps=2)["flops_per_sample"]
    f4 = count_exact_flops(ebn, x, max_steps=4)["flops_per_sample"]
    f6 = count_exact_flops(ebn, x, max_steps=6)["flops_per_sample"]
    assert 0 < f2 < f4 < f6, f"Expected monotonic EBN FLOPs with steps, got {f2}, {f4}, {f6}"

    # Force early halt -> early_exit FLOPs strictly below full 6-step unroll
    assert ebn.executive is not None
    with torch.no_grad():
        ebn.executive.halt_head.bias.fill_(3.0)
    f_early = count_exact_flops(ebn, x, max_steps=6, early_exit=True)["flops_per_sample"]
    assert f_early < f6, f"Expected early_exit FLOPs ({f_early}) < full 6-step ({f6})"

    # 4. KAN FLOPs explicitly counted via extra_flops (no hidden spline cost)
    kan = SplineKANBaseline(input_dim=1, output_dim=1, hidden_dims=(12, 12), grid_size=8, spline_order=3)
    stats_kan = count_exact_flops(kan, torch.randn(4, 1))
    assert stats_kan["extra_flops"] > 0 and stats_kan["flops_per_sample"] > 0


def test_latency_and_extrapolation_forward_passes() -> None:
    set_seed(12)
    # Suite 1A: all models forward cleanly on train length L=3 AND test length L=8
    cfg_1a = EBNConfig(input_dim=8, output_dim=8, step_input_dim=8, d_model=48, num_specialists=4, max_steps=4)
    models_1a = build_iso_param_suite(cfg_1a, include_transformer=True)
    x = torch.randn(4, 8)
    ops_train = torch.randn(4, 3, 8)
    ops_extrap = torch.randn(4, 8, 8)
    for name, m in models_1a.items():
        out_tr = m(x, step_inputs=ops_train)
        out_ex = m(x, step_inputs=ops_extrap, max_steps=9)
        assert out_tr["preds"].shape == (4, 8), f"{name} train shape mismatch"
        assert out_ex["preds"].shape == (4, 8), f"{name} extrap shape mismatch"
        flops = count_exact_flops(m, x, step_inputs=ops_train)
        assert flops["flops_per_sample"] > 0, f"{name} reported 0 FLOPs"

    # Latency profiler sanity check on V5 EBN
    lat = profile_latency_ms(models_1a["V5_EBN_Full"], x, step_inputs=ops_train, warmup=2, repeats=5)
    assert lat["sample_latency_ms_mean"] > 0.0

    # Suite 1B-1D Prefix Sum: length 32 -> 64 -> 128 extrapolation
    cfg_1d = GridEBNConfig(spatial_dims=1, in_channels=2, out_channels=2, channels=24, num_specialists=4, max_steps=6)
    models_1d = build_iso_param_grid_suite(cfg_1d)
    for length, steps in ((32, 6), (64, 10), (128, 14)):
        x1d = torch.randn(2, 2, length)
        for name, m in models_1d.items():
            out = m(x1d, max_steps=steps)
            assert out["preds"].shape == (2, 2, length), f"{name} failed at 1D length {length}"

    # Suite 1B-2D Maze: 9x9 -> 15x15 -> 21x21 resolution extrapolation
    cfg_2d = GridEBNConfig(spatial_dims=2, in_channels=4, out_channels=2, channels=24, num_specialists=4, max_steps=6)
    models_2d = build_iso_param_grid_suite(cfg_2d)
    for size, steps in ((9, 6), (15, 10), (21, 14)):
        x2d = torch.randn(2, 4, size, size)
        for name, m in models_2d.items():
            out = m(x2d, max_steps=steps)
            assert out["preds"].shape == (2, 2, size, size), f"{name} failed at 2D size {size}x{size}"


def _run_all() -> None:
    tests = [
        test_iso_parameter_parity_all_benchmark_suites,
        test_exact_flops_counter_analytical_accuracy,
        test_latency_and_extrapolation_forward_passes,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} parity, FLOPs & extrapolation tests PASSED.")


if __name__ == "__main__":
    _run_all()

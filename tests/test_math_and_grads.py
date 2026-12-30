"""Programmatic Mathematical & Gradient Audit for EBN (Phase 2).

Verifies:
1. Sparsemax exact simplex projection, exact IEEE-754 zeros, masking, and finite-difference gradcheck.
2. PonderNet truncated geometric prior, halting distribution normalization, and exact KL properties.
3. Proposition 1 (Exact Zero-Gradient Isolation): when w_{t,k} == 0 for all t, ALL action and
   autoencoder parameters of specialist k receive exact IEEE-754 zero gradients under the full
   composite objective (tested for BOTH natural Sparsemax zeroing and knockout masking, across
   ExecutiveBiddingNetwork and 1D/2D GridEBN).
4. Proposition 2 (Honest Bidding & No Encoder Collapse): L_energy produces exact zero gradients
   on encoder/executive/action/readout parameters, and L_task + L_ponder + L_balance produces
   exact zero gradients on ALL specialist autoencoder parameters.
5. Zero-initialized FiLM exact identity at init, ablation flags (V2-V5, V5-no-conflict), and
   early-exit equivalence.

Runnable via `pytest -v tests/test_math_and_grads.py` or `python tests/test_math_and_grads.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure `src` is importable when running directly via `python tests/test_math_and_grads.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn

from ebn.losses import EBNCompositeLoss, amortized_em_energy_loss
from ebn.model import EBNConfig, ExecutiveBiddingNetwork, GridEBN, GridEBNConfig
from ebn.ops import (
    compute_halting_distribution,
    normalized_usage_entropy,
    ponder_kl_divergence,
    sparsemax,
    truncated_geometric_prior,
)
from ebn.utils import set_seed


def _assert_exact_zero_grad(param: nn.Parameter, label: str = "", slice_idx: int | None = None) -> None:
    if param.grad is None:
        return
    g = param.grad[slice_idx] if slice_idx is not None else param.grad
    assert torch.equal(g, torch.zeros_like(g)), (
        f"Expected exact 0.0 gradient for {label}, got max abs = {g.abs().max().item():.3e}"
    )


def test_sparsemax_simplex_and_exact_zeros() -> None:
    set_seed(0)
    # 1. General dispersed logits -> must produce exact IEEE-754 zeros and sum to 1
    logits = torch.tensor(
        [
            [5.0, 4.5, -2.0, -5.0, 0.0],
            [10.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [-100.0, -99.8, -105.0, -110.0, -99.7],
        ],
        dtype=torch.float64,
    )
    p = sparsemax(logits, dim=-1)
    assert torch.all(p >= 0.0), "Sparsemax produced negative probabilities"
    assert torch.allclose(p.sum(dim=-1), torch.ones(logits.size(0), dtype=torch.float64), atol=1e-12)

    # Row 0: entries -2, -5, 0 must be exact 0.0
    assert (p[0, 2:] == 0.0).all(), f"Expected exact zeros in row 0, got {p[0]}"
    # Row 1: winner 10.0 dominates by >1, so one-hot [1, 0, 0, 0, 0]
    assert torch.equal(p[1], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    # Row 2: uniform logits -> exact uniform 1/5
    assert torch.allclose(p[2], torch.full((5,), 0.2, dtype=torch.float64), atol=1e-12)

    # 2. Shift invariance: sparsemax(z + c) == sparsemax(z)
    p_shifted = sparsemax(logits + 1234.5, dim=-1)
    assert torch.allclose(p, p_shifted, atol=1e-12)

    # 3. Knockout masking: masked entries must be exact 0.0 and active entries sum to 1.0
    mask = torch.tensor([[False, True, True, True, False]] * 4, dtype=torch.bool)
    p_masked = sparsemax(logits, dim=-1, mask=mask)
    assert (p_masked[:, 0] == 0.0).all() and (p_masked[:, 4] == 0.0).all()
    assert torch.allclose(p_masked.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-12)


def test_sparsemax_gradcheck_and_zero_grad_outside_support() -> None:
    set_seed(1)
    # Interior points across sparse, medium, and full support regimes
    inputs = [
        torch.tensor([[3.2, 2.9, -1.5, -4.0, 0.1], [-0.2, 0.3, 0.1, -2.5, 0.4]], dtype=torch.float64, requires_grad=True),
        torch.zeros((2, 5), dtype=torch.float64, requires_grad=True),
        torch.tensor([[10.0, 9.7, 9.6, -3.0, -5.0]], dtype=torch.float64, requires_grad=True),
    ]
    for z in inputs:
        assert torch.autograd.gradcheck(lambda x: sparsemax(x, dim=-1), (z,), eps=1e-6, atol=1e-5)

    # Masked sparsemax gradcheck (ensures zero NaNs and exact finite-diff grads)
    z_m = torch.tensor([[2.0, 1.8, 1.6, -2.0, 0.5]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[False, True, True, True, True]], dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda x: sparsemax(x, dim=-1, mask=mask), (z_m,), eps=1e-6, atol=1e-5)

    # Verify exact zero gradient on coordinates where p_i == 0
    z_sp = torch.tensor([[4.0, 3.8, -5.0, -6.0]], dtype=torch.float64, requires_grad=True)
    p = sparsemax(z_sp, dim=-1)
    assert p[0, 2].item() == 0.0 and p[0, 3].item() == 0.0
    loss = (p * torch.tensor([[1.0, 2.0, 100.0, -50.0]], dtype=torch.float64)).sum()
    loss.backward()
    assert z_sp.grad is not None
    assert z_sp.grad[0, 2].item() == 0.0 and z_sp.grad[0, 3].item() == 0.0
    # Shift invariance implies sum of gradients along dim equals 0
    assert abs(z_sp.grad.sum().item()) < 1e-12


def test_pondernet_halting_and_kl_properties() -> None:
    set_seed(2)
    for t_max in (1, 2, 5, 12):
        for lam_p in (0.05, 0.25, 0.5, 0.85):
            q = truncated_geometric_prior(t_max, lam_p, dtype=torch.float64)
            assert torch.all(q > 0.0)
            assert abs(q.sum().item() - 1.0) < 1e-13

            # Exact prior match: lambda_t == lambda_p everywhere -> p_halt == q and KL == 0
            lam_match = torch.full((4, t_max), lam_p, dtype=torch.float64)
            p_match, exp_steps = compute_halting_distribution(lam_match)
            assert torch.allclose(p_match.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-13)
            assert torch.allclose(p_match, q.unsqueeze(0).expand(4, -1), atol=1e-13)
            kl_zero = ponder_kl_divergence(p_match, lam_p)
            assert abs(kl_zero.item()) < 1e-13, f"Expected KL == 0 at prior match, got {kl_zero.item()}"

            # Random halting probabilities -> sum to 1, KL >= 0, finite gradients
            logits = torch.randn((8, t_max), dtype=torch.float64, requires_grad=True)
            lam_rand = torch.sigmoid(logits)
            p_rand, exp_rand = compute_halting_distribution(lam_rand)
            assert torch.allclose(p_rand.sum(dim=-1), torch.ones(8, dtype=torch.float64), atol=1e-12)
            assert torch.all((exp_rand >= 1.0 - 1e-9) & (exp_rand <= t_max + 1e-9))
            kl = ponder_kl_divergence(p_rand, lam_p)
            assert kl.item() >= -1e-12, f"KL became negative: {kl.item()}"
            if t_max > 1:
                kl.backward()
                assert logits.grad is not None and torch.isfinite(logits.grad).all()
                assert logits.grad[:, :-1].abs().sum().item() > 0.0
            else:
                assert abs(kl.item()) < 1e-13


def test_proposition1_exact_zero_gradient_isolation_vector_ebn() -> None:
    """Proposition 1: w_{t,k} == 0 for all t => exact 0.0 grad on ALL action & AE params of specialist k."""
    set_seed(3)
    cfg = EBNConfig(
        input_dim=12,
        output_dim=4,
        d_model=32,
        num_specialists=5,
        bottleneck_dim=4,
        max_steps=4,
        tau_bid=0.25,
        alpha_arb=0.5,
        lambda_prior=0.3,
        use_executive=True,
        use_bidding=True,
        use_film=True,
        use_conflict_signal=True,
    )
    loss_fn = EBNCompositeLoss(
        task_type="mse",
        lambda_prior=cfg.lambda_prior,
        beta_ponder=0.05,
        beta_energy=1.0,
        beta_balance=0.2,
    )

    # --- Case A: Natural Sparsemax zeroing (no manual mask!) ---
    model = ExecutiveBiddingNetwork(cfg)
    inactive_k = 2
    # Push specialist `inactive_k` autoencoder far off manifold so its E_k is large and
    # Sparsemax naturally assigns w_{t, inactive_k} == 0.0 on all steps without any mask!
    with torch.no_grad():
        assert model.specialists.ae_mu is not None
        model.specialists.ae_mu[inactive_k].fill_(50.0)

    x = torch.randn(16, cfg.input_dim)
    y = torch.randn(16, cfg.output_dim)

    model.zero_grad(set_to_none=True)
    out = model(x)
    w = out["weights"]  # (B, T, K)
    assert torch.equal(w[:, :, inactive_k], torch.zeros_like(w[:, :, inactive_k])), (
        f"Test setup failed: expected natural Sparsemax w[:, :, {inactive_k}] == 0, "
        f"got max {w[:, :, inactive_k].max().item()}"
    )
    # Ensure at least one other specialist is strictly active
    active_k = int(w.mean(dim=(0, 1)).argmax().item())
    assert active_k != inactive_k and w[:, :, active_k].sum().item() > 0.0

    losses = loss_fn(out, y)
    losses["loss"].backward()

    for idx, p in enumerate(model.specialists.action_parameters()):
        _assert_exact_zero_grad(p, f"natural-zero specialist[{inactive_k}].action[{idx}]", slice_idx=inactive_k)
    for idx, p in enumerate(model.specialists.ae_parameters()):
        _assert_exact_zero_grad(p, f"natural-zero specialist[{inactive_k}].ae[{idx}]", slice_idx=inactive_k)

    # Non-vacuity: active specialist MUST have strictly non-zero grads on BOTH action and AE
    act_grad_norm = sum(
        p.grad[active_k].abs().sum().item() for p in model.specialists.action_parameters() if p.grad is not None
    )
    ae_grad_norm = sum(
        p.grad[active_k].abs().sum().item() for p in model.specialists.ae_parameters() if p.grad is not None
    )
    assert act_grad_norm > 0.0, "Active specialist action gradients unexpectedly zero"
    assert ae_grad_norm > 0.0, "Active specialist AE gradients unexpectedly zero"

    # --- Case B: Explicit knockout mask on specialist 0 and 4 ---
    model2 = ExecutiveBiddingNetwork(cfg)
    model2.zero_grad(set_to_none=True)
    out2 = model2(x, knockout_mask=[0, 4])
    assert (out2["weights"][:, :, 0] == 0.0).all()
    assert (out2["weights"][:, :, 4] == 0.0).all()
    loss_fn(out2, y)["loss"].backward()
    for dead_k in (0, 4):
        for idx, p in enumerate(model2.specialists.action_parameters()):
            _assert_exact_zero_grad(p, f"knockout specialist[{dead_k}].action[{idx}]", slice_idx=dead_k)
        for idx, p in enumerate(model2.specialists.ae_parameters()):
            _assert_exact_zero_grad(p, f"knockout specialist[{dead_k}].ae[{idx}]", slice_idx=dead_k)

    # --- Case C: DP-Means/ART Vigilance mode active (exact zero isolation preserved) ---
    cfg_vig = EBNConfig(
        input_dim=12,
        output_dim=4,
        d_model=24,
        num_specialists=5,
        bottleneck_dim=4,
        max_steps=4,
        tau_bid=0.05,
        alpha_arb=0.2,
        vigilance_energy=0.15,
        maturity_scale=20.0,
    )
    model_vig = ExecutiveBiddingNetwork(cfg_vig)
    # Mark specialist 2 as mature & off-manifold so vigilance recruits virgin specialist 0
    with torch.no_grad():
        assert model_vig.specialists.ae_mu is not None
        model_vig.spec_usage_count[2] = 500.0
        model_vig.specialists.ae_mu[2].fill_(25.0)
    model_vig.zero_grad(set_to_none=True)
    out_vig = model_vig(x)
    assert (out_vig["weights"][:, :, 2] == 0.0).all(), "Mature off-manifold specialist was not zeroed under vigilance"
    loss_fn(out_vig, y)["loss"].backward()
    for idx, p in enumerate(model_vig.specialists.action_parameters()):
        _assert_exact_zero_grad(p, f"vigilance-zero specialist[2].action[{idx}]", slice_idx=2)
    for idx, p in enumerate(model_vig.specialists.ae_parameters()):
        _assert_exact_zero_grad(p, f"vigilance-zero specialist[2].ae[{idx}]", slice_idx=2)


def test_proposition1_exact_zero_gradient_isolation_grid_ebn() -> None:
    """Proposition 1 verified on both 1D (Prefix Sum) and 2D (Maze) GridEBN."""
    set_seed(4)
    for spatial_dims, shape in ((1, (4, 3, 16)), (2, (4, 3, 7, 7))):
        cfg = GridEBNConfig(
            spatial_dims=spatial_dims,
            in_channels=3,
            out_channels=2,
            channels=16,
            num_specialists=4,
            bottleneck_channels=4,
            max_steps=4,
            tau_bid=0.25,
            alpha_arb=0.5,
        )
        model = GridEBN(cfg)
        inactive_k = 1
        with torch.no_grad():
            model.specialists[inactive_k].ae_mu.fill_(50.0)

        x = torch.randn(*shape)
        target_shape = (shape[0],) + shape[2:]
        y = torch.randint(0, 2, target_shape)

        model.zero_grad(set_to_none=True)
        out = model(x)
        assert (out["weights"][:, :, inactive_k] == 0.0).all()

        loss_fn = EBNCompositeLoss(task_type="ce", lambda_prior=cfg.lambda_prior, beta_ponder=0.05, beta_energy=1.0, beta_balance=0.1)
        loss_fn(out, y)["loss"].backward()

        for idx, p in enumerate(model.specialists[inactive_k].action_parameters()):
            _assert_exact_zero_grad(p, f"GridEBN({spatial_dims}D) specialist[{inactive_k}].action[{idx}]")
        for idx, p in enumerate(model.specialists[inactive_k].ae_parameters()):
            _assert_exact_zero_grad(p, f"GridEBN({spatial_dims}D) specialist[{inactive_k}].ae[{idx}]")


def test_proposition2_no_encoder_collapse_and_no_task_to_ae_leak() -> None:
    """Proposition 2:
    (a) L_energy produces EXACT ZERO gradient on encoder, executive, action, and readout.
    (b) L_task + L_ponder + L_balance produces EXACT ZERO gradient on ALL specialist AE params.
    """
    set_seed(5)
    cfg = EBNConfig(
        input_dim=10,
        output_dim=3,
        d_model=32,
        num_specialists=4,
        bottleneck_dim=4,
        max_steps=4,
        step_input_dim=6,
        use_input_recall=True,
    )
    model = ExecutiveBiddingNetwork(cfg)
    x = torch.randn(12, cfg.input_dim)
    step_in = torch.randn(12, 3, cfg.step_input_dim)
    y = torch.randn(12, cfg.output_dim)

    # --- Part A: Backprop ONLY L_energy ---
    model.zero_grad(set_to_none=True)
    out = model(x, step_inputs=step_in)
    l_energy = amortized_em_energy_loss(out["energies"], out["weights"])
    l_energy.backward()

    for name, p in model.encoder.named_parameters():
        _assert_exact_zero_grad(p, f"L_energy -> encoder.{name}")
    assert model.step_encoder is not None and model.recall_proj is not None
    for name, p in model.step_encoder.named_parameters():
        _assert_exact_zero_grad(p, f"L_energy -> step_encoder.{name}")
    for name, p in model.recall_proj.named_parameters():
        _assert_exact_zero_grad(p, f"L_energy -> recall_proj.{name}")
    assert model.executive is not None
    for name, p in model.executive.named_parameters():
        _assert_exact_zero_grad(p, f"L_energy -> executive.{name}")
    for name, p in model.readout.named_parameters():
        _assert_exact_zero_grad(p, f"L_energy -> readout.{name}")
    for idx, p in enumerate(model.specialists.action_parameters()):
        _assert_exact_zero_grad(p, f"L_energy -> specialists.action[{idx}]")

    # Non-vacuity: AE parameters MUST receive strictly non-zero gradient from L_energy
    total_ae_grad = sum(
        p.grad.abs().sum().item()
        for p in model.specialists.ae_parameters()
        if p.grad is not None
    )
    assert total_ae_grad > 0.0, "L_energy produced zero gradient on all specialist autoencoders"

    # --- Part B: Backprop L_task + L_ponder + L_balance (beta_energy = 0) ---
    model.zero_grad(set_to_none=True)
    out2 = model(x, step_inputs=step_in)
    loss_no_energy = EBNCompositeLoss(
        task_type="mse",
        lambda_prior=cfg.lambda_prior,
        beta_ponder=0.05,
        beta_energy=0.0,
        beta_balance=0.2,
    )
    loss_no_energy(out2, y)["loss"].backward()

    for idx, p in enumerate(model.specialists.ae_parameters()):
        _assert_exact_zero_grad(p, f"L_task+ponder+balance -> specialists.ae[{idx}]")

    # Non-vacuity: encoder, executive, readout must have non-zero grads
    enc_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
    exec_grad = sum(p.grad.abs().sum().item() for p in model.executive.parameters() if p.grad is not None)
    read_grad = sum(p.grad.abs().sum().item() for p in model.readout.parameters() if p.grad is not None)
    assert enc_grad > 0.0 and exec_grad > 0.0 and read_grad > 0.0


def test_zero_init_film_identity_and_ablation_modes() -> None:
    set_seed(6)
    cfg = EBNConfig(input_dim=8, output_dim=4, d_model=32, num_specialists=4, max_steps=4)
    v5 = ExecutiveBiddingNetwork(cfg)

    # Zero-initialized FiLM must act as exact identity at init regardless of g
    z = torch.randn(8, 32)
    g_random = torch.randn(8, cfg.mod_dim) * 10.0
    dz_none = v5.specialists.propose_actions(z, None)
    dz_mod = v5.specialists.propose_actions(z, g_random)
    assert torch.equal(dz_none, dz_mod), "Zero-init FiLM is not exact identity at initialization"

    # All ablation modes V2, V3, V4, V5, V5-no-conflict run cleanly forward & backward
    x = torch.randn(8, 8)
    y = torch.randn(8, 4)
    loss_fn = EBNCompositeLoss(task_type="mse", lambda_prior=cfg.lambda_prior)

    variants = {
        "V2": EBNConfig(input_dim=8, output_dim=4, d_model=32, num_specialists=4, max_steps=4, use_executive=False, use_film=False),
        "V3": EBNConfig(input_dim=8, output_dim=4, d_model=32, num_specialists=4, max_steps=4, use_bidding=False),
        "V4": EBNConfig(input_dim=8, output_dim=4, d_model=32, num_specialists=4, max_steps=4, use_film=False),
        "V5": cfg,
        "V5_no_C": EBNConfig(input_dim=8, output_dim=4, d_model=32, num_specialists=4, max_steps=4, use_conflict_signal=False),
    }
    for name, vcfg in variants.items():
        m = ExecutiveBiddingNetwork(vcfg)
        out = m(x)
        res = loss_fn(out, y)
        res["loss"].backward()
        assert torch.isfinite(res["loss"]), f"Non-finite loss in {name}"
        assert 0.0 <= out["usage_entropy"].item() <= 1.0 + 1e-6

    # Verify normalized_usage_entropy bounds: uniform -> 1.0, collapsed -> 0.0
    w_unif = torch.full((4, 3, 5), 0.2)
    w_one = torch.zeros((4, 3, 5))
    w_one[:, :, 0] = 1.0
    assert abs(normalized_usage_entropy(w_unif).item() - 1.0) < 1e-6
    assert abs(normalized_usage_entropy(w_one).item() - 0.0) < 1e-6


def test_early_exit_matches_full_unroll_halted_prediction() -> None:
    set_seed(7)
    cfg = EBNConfig(input_dim=8, output_dim=3, d_model=32, num_specialists=4, max_steps=6, lambda_prior=0.6)
    model = ExecutiveBiddingNetwork(cfg)
    # Bias halting high so all samples halt before max_steps
    assert model.executive is not None
    with torch.no_grad():
        model.executive.halt_head.bias.fill_(2.0)

    model.eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        out_full = model(x, early_exit=False)
        out_early = model(x, early_exit=True)

    assert out_early["step_preds"].size(1) < cfg.max_steps, "Expected early_exit to stop before max_steps"
    assert torch.equal(out_full["halted_step"], out_early["halted_step"])
    assert torch.allclose(out_full["pred_halted"], out_early["preds"], atol=1e-6)
    assert torch.allclose(out_full["metacog_score"], out_early["metacog_score"], atol=1e-6)


def _run_all() -> None:
    tests = [
        test_sparsemax_simplex_and_exact_zeros,
        test_sparsemax_gradcheck_and_zero_grad_outside_support,
        test_pondernet_halting_and_kl_properties,
        test_proposition1_exact_zero_gradient_isolation_vector_ebn,
        test_proposition1_exact_zero_gradient_isolation_grid_ebn,
        test_proposition2_no_encoder_collapse_and_no_task_to_ae_leak,
        test_zero_init_film_identity_and_ablation_modes,
        test_early_exit_matches_full_unroll_halted_prediction,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} mathematical & gradient audit tests PASSED.")


if __name__ == "__main__":
    _run_all()

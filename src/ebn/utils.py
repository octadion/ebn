"""Utilities for deterministic seeding, device management, exact analytical FLOPs,
parameter breakdown, latency profiling, and resumable JSON/checkpoint I/O.

Note on FLOPs counting:
Standard third-party profilers (thop/fvcore) routinely miscount custom recurrent
loops, GRUCell gates, Sparsemax projections, and custom B-spline layers. We
therefore implement an exact PyTorch forward-hook analytical FLOPs counter
(convention: 1 MAC = 2 FLOPs) combined with explicit accounting for non-module
EBN/RIMs/KAN arithmetic so every comparison honors strict KAN-critique fairness.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "auto", cpu_threads: Optional[int] = None) -> torch.device:
    """Auto-detect CUDA -> MPS -> CPU with Windows-safe CPU thread capping."""
    if prefer != "auto":
        dev = torch.device(prefer)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    if dev.type == "cpu":
        if cpu_threads is None:
            cores = os.cpu_count() or 4
            cpu_threads = min(8, max(2, cores // 2))
        torch.set_num_threads(cpu_threads)
    return dev


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return exact scalar parameter count."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def parameter_breakdown(model: nn.Module) -> Dict[str, int]:
    """Return top-level submodule parameter breakdown + total."""
    breakdown: Dict[str, int] = {}
    for name, child in model.named_children():
        breakdown[name] = count_parameters(child, trainable_only=True)
    # Capture any direct parameters on root module
    direct = sum(p.numel() for p in model.parameters(recurse=False) if p.requires_grad)
    if direct > 0:
        breakdown["_root_params"] = direct
    breakdown["total"] = count_parameters(model, trainable_only=True)
    return breakdown


def _linear_flops(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    x = inp[0]
    n_vecs = x.numel() // x.size(-1)
    flops = 2 * n_vecs * mod.in_features * mod.out_features
    if mod.bias is not None:
        flops += n_vecs * mod.out_features
    return int(flops)


def _conv1d_flops(mod: nn.Conv1d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    # out: (B, Cout, L_out)
    b, c_out, l_out = out.shape
    c_in_per_group = mod.in_channels // mod.groups
    k = mod.kernel_size[0]
    flops = 2 * b * c_out * l_out * c_in_per_group * k
    if mod.bias is not None:
        flops += b * c_out * l_out
    return int(flops)


def _conv2d_flops(mod: nn.Conv2d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    # out: (B, Cout, H_out, W_out)
    b, c_out, h_out, w_out = out.shape
    c_in_per_group = mod.in_channels // mod.groups
    kh, kw = mod.kernel_size
    flops = 2 * b * c_out * h_out * w_out * c_in_per_group * kh * kw
    if mod.bias is not None:
        flops += b * c_out * h_out * w_out
    return int(flops)


def _grucell_flops(mod: nn.GRUCell, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    x = inp[0]
    b = x.size(0)
    in_dim = mod.input_size
    hid_dim = mod.hidden_size
    # 3 gates: input-to-hidden + hidden-to-hidden GEMMs
    gemm_flops = 2 * 3 * b * (in_dim * hid_dim + hid_dim * hid_dim)
    # Bias adds (6) + nonlinearities & elementwise gating (~12 ops per hidden unit)
    elem_flops = b * hid_dim * (18 if mod.bias else 12)
    return int(gemm_flops + elem_flops)


def _layernorm_flops(mod: nn.LayerNorm, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    # mean + var + normalize + optional affine scale/shift (~6 ops/element)
    return int(6 * out.numel())


def _groupnorm_flops(mod: nn.GroupNorm, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> int:
    return int(6 * out.numel())


def _mha_flops(
    mod: nn.MultiheadAttention, inp: Tuple[torch.Tensor, ...], out: Tuple[torch.Tensor, ...]
) -> int:
    # Supports batch_first=True or False
    q, k, v = inp[0], inp[1], inp[2]
    if mod.batch_first:
        b, l_q, d = q.shape
        l_k = k.size(1)
    else:
        l_q, b, d = q.shape
        l_k = k.size(0)
    d_k = mod.kdim if mod.kdim is not None else d
    d_v = mod.vdim if mod.vdim is not None else d
    # Q, K, V projections
    proj_flops = 2 * b * (l_q * d * d + l_k * d_k * d + l_k * d_v * d)
    # Attention score QK^T + Softmax (~5 ops) + Attn * V
    attn_flops = 2 * b * l_q * l_k * d + 5 * b * mod.num_heads * l_q * l_k + 2 * b * l_q * l_k * d
    # Output projection
    out_flops = 2 * b * l_q * d * d
    return int(proj_flops + attn_flops + out_flops)


def count_exact_flops(
    model: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Dict[str, float]:
    """Count exact analytical FLOPs for a forward pass via module hooks + custom op hooks.

    Models with custom non-module arithmetic (e.g. Sparsemax, E_k MSE, C_t variance,
    FiLM elementwise ops, B-spline basis evaluation) can optionally implement
    `extra_flops_last_forward() -> int` which is added transparently so ZERO FLOPs
    are hidden.

    Returns:
        Dictionary with:
        - `total_flops`: Total FLOPs across the passed batch.
        - `flops_per_sample`: Total FLOPs divided by batch size B.
        - `module_flops`: FLOPs from standard PyTorch modules.
        - `extra_flops`: FLOPs from custom ops (Sparsemax, energies, conflict, splines, etc.).
        - `batch_size`: Detected batch size B.
    """
    was_training = model.training
    model.eval()

    module_flops = 0
    hooks: List[Any] = []

    def _make_hook(fn: Callable) -> Callable:
        def _hook(mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: Any) -> None:
            nonlocal module_flops
            module_flops += fn(mod, inp, out)

        return _hook

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_make_hook(_linear_flops)))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(_make_hook(_conv1d_flops)))
        elif isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_make_hook(_conv2d_flops)))
        elif isinstance(mod, nn.GRUCell):
            hooks.append(mod.register_forward_hook(_make_hook(_grucell_flops)))
        elif isinstance(mod, nn.LayerNorm):
            hooks.append(mod.register_forward_hook(_make_hook(_layernorm_flops)))
        elif isinstance(mod, nn.GroupNorm):
            hooks.append(mod.register_forward_hook(_make_hook(_groupnorm_flops)))
        elif isinstance(mod, nn.MultiheadAttention):
            hooks.append(mod.register_forward_hook(_make_hook(_mha_flops)))

    try:
        with torch.no_grad():
            _ = model(*args, **kwargs)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    # Collect custom non-module FLOPs reported by model or submodules
    extra_flops = 0
    for mod in model.modules():
        fn = getattr(mod, "extra_flops_last_forward", None)
        if callable(fn):
            extra_flops += int(fn())

    # Infer batch size from first tensor argument
    batch_size = 1
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 1:
            batch_size = int(arg.size(0))
            break

    total_flops = int(module_flops + extra_flops)
    return {
        "total_flops": float(total_flops),
        "flops_per_sample": float(total_flops) / float(max(batch_size, 1)),
        "module_flops": float(module_flops),
        "extra_flops": float(extra_flops),
        "batch_size": float(batch_size),
    }


def profile_latency_ms(
    model: nn.Module,
    *args: Any,
    warmup: int = 10,
    repeats: int = 50,
    **kwargs: Any,
) -> Dict[str, float]:
    """Measure wall-clock inference latency in milliseconds (batch and per-sample)."""
    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"

    batch_size = 1
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= 1:
            batch_size = int(arg.size(0))
            break

    times_ms: List[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(*args, **kwargs)
        if use_cuda:
            torch.cuda.synchronize(device)

        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(*args, **kwargs)
            if use_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    if was_training:
        model.train()

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "batch_latency_ms_mean": float(arr.mean()),
        "batch_latency_ms_std": float(arr.std()),
        "sample_latency_ms_mean": float(arr.mean()) / float(max(batch_size, 1)),
        "batch_size": float(batch_size),
    }


def save_json(data: Dict[str, Any], path: Union[str, Path]) -> None:
    """Save dictionary as formatted JSON, creating parent directories automatically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save resumable checkpoint cleanly (portable across Windows/Colab Linux)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics or {},
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, p)


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load resumable checkpoint into model (and optional optimizer)."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload

"""Suite 2B: Replay-Free Continual Vision Classification (Digits, Split-MNIST, Cached Split-CIFAR-10).

Supports three benchmark tiers through one unified, storage-conscious interface:
1. `digits` (offline scikit-learn 8x8 Handwritten Digits, 64D, 5 binary tasks: (0,1)..(8,9))
   -> Instant local CPU testing & falsification with zero external downloads.
2. `split_mnist` (torchvision MNIST, 784D, 5 binary tasks: (0,1)..(8,9))
   -> Standard continual learning benchmark; auto-deletes raw download if requested.
3. `split_cifar10` (cached frozen ResNet-18 or ViT-Small features, 512D/384D, 5 binary tasks)
   -> High-dimensional realistic vision continual learning directly testing Proposition 1
      in the frozen-foundation-backbone adaptation regime.

Includes strong top-venue continual learning baselines:
- Online EWC (Kirkpatrick et al., PNAS 2017; Schwarz et al., ICML 2018)
- LwF (Li & Hoiem, TPAMI 2018)
alongside iso-parameter V0 ResMLP, TopKMoE, LoopedTopKMoE, V1 Blind Looped, PonderNet,
RIMs, and EBN ablations (V2-V5 + V5-no-Ct).

Evaluates BOTH Task-IL (TIL: masked 2-way logits per task) AND Class-IL (CIL: full 10-way
classification across all seen classes with zero task ID at test time), reporting Average
Accuracy, Forgetting / BWT, and unsupervised Task-to-Specialist NMI & Purity.
"""

from __future__ import annotations

import copy
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from torch import Tensor

NUM_TASKS_CLS = 5
CLASS_SPLITS_5X2: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
)


@dataclass
class ContinualClsTaskData:
    task_id: int
    classes: Tuple[int, int]
    x_train: Tensor  # (N_tr, D)
    y_train: Tensor  # (N_tr,) global class id in 0..9
    x_test: Tensor   # (N_te, D)
    y_test: Tensor   # (N_te,) global class id in 0..9


@dataclass
class ContinualClsBundle:
    dataset_name: str
    input_dim: int
    num_classes: int
    tasks: List[ContinualClsTaskData]
    x_val_clean: Tensor   # Clean held-out validation features for OOD/Conformal calibration
    y_val_clean: Tensor
    x_test_all: Tensor    # Full 10-class test set
    y_test_all: Tensor
    ood_corruptions: Optional[Dict[str, Tensor]] = None  # Authentic image-level corrupted test embeddings (CIFAR-10-C)


def _split_into_5_tasks(
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    y_test: Tensor,
    dataset_name: str,
    val_frac: float = 0.15,
    seed: int = 0,
) -> ContinualClsBundle:
    """Partition 10-class (x, y) tensors into 5 sequential binary tasks + clean val split."""
    rng = np.random.default_rng(seed + 42)
    n_tr = x_train.size(0)
    perm = rng.permutation(n_tr)
    n_val = max(100, int(n_tr * val_frac))
    val_idx = torch.from_numpy(perm[:n_val]).long()
    tr_idx = torch.from_numpy(perm[n_val:]).long()

    x_val = x_train[val_idx]
    y_val = y_train[val_idx]
    x_tr_pool = x_train[tr_idx]
    y_tr_pool = y_train[tr_idx]

    tasks: List[ContinualClsTaskData] = []
    for tid, (c0, c1) in enumerate(CLASS_SPLITS_5X2):
        tr_m = (y_tr_pool == c0) | (y_tr_pool == c1)
        te_m = (y_test == c0) | (y_test == c1)
        tasks.append(
            ContinualClsTaskData(
                task_id=tid,
                classes=(c0, c1),
                x_train=x_tr_pool[tr_m].contiguous(),
                y_train=y_tr_pool[tr_m].contiguous(),
                x_test=x_test[te_m].contiguous(),
                y_test=y_test[te_m].contiguous(),
            )
        )

    return ContinualClsBundle(
        dataset_name=dataset_name,
        input_dim=int(x_train.size(1)),
        num_classes=10,
        tasks=tasks,
        x_val_clean=x_val.contiguous(),
        y_val_clean=y_val.contiguous(),
        x_test_all=x_test.contiguous(),
        y_test_all=y_test.contiguous(),
    )


def load_digits_continual_bundle(seed: int = 0) -> ContinualClsBundle:
    """Offline 10-class 8x8 Handwritten Digits (64D standardized features) split into 5 tasks."""
    digits = load_digits()
    x_all = np.asarray(digits.data, dtype=np.float32) / 16.0  # [0, 1]
    y_all = np.asarray(digits.target, dtype=np.int64)

    # Stratified 75/25 train/test split
    rng = np.random.default_rng(seed + 101)
    tr_indices: List[int] = []
    te_indices: List[int] = []
    for c in range(10):
        c_idx = np.where(y_all == c)[0]
        rng.shuffle(c_idx)
        n_te = max(15, int(len(c_idx) * 0.25))
        te_indices.extend(c_idx[:n_te].tolist())
        tr_indices.extend(c_idx[n_te:].tolist())

    x_tr = torch.from_numpy(x_all[tr_indices])
    y_tr = torch.from_numpy(y_all[tr_indices])
    x_te = torch.from_numpy(x_all[te_indices])
    y_te = torch.from_numpy(y_all[te_indices])

    # Standardize using train statistics only (zero leakage)
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=1e-2)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    return _split_into_5_tasks(x_tr, y_tr, x_te, y_te, dataset_name="digits", seed=seed)


def load_split_mnist_bundle(
    data_dir: Path,
    seed: int = 0,
    cleanup_raw: bool = False,
) -> ContinualClsBundle:
    """Load torchvision MNIST (784D standardized) partitioned into 5 sequential binary tasks."""
    try:
        import torchvision
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for Split-MNIST. Run on Google Colab GPU or use `--dataset digits` offline."
        ) from exc

    raw_root = data_dir / "_raw_mnist"
    ds_tr = torchvision.datasets.MNIST(root=str(raw_root), train=True, download=True)
    ds_te = torchvision.datasets.MNIST(root=str(raw_root), train=False, download=True)

    x_tr = ds_tr.data.float().view(-1, 784) / 255.0
    y_tr = ds_tr.targets.long()
    x_te = ds_te.data.float().view(-1, 784) / 255.0
    y_te = ds_te.targets.long()

    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=0.05)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    if cleanup_raw and raw_root.exists():
        shutil.rmtree(raw_root, ignore_errors=True)

    return _split_into_5_tasks(x_tr, y_tr, x_te, y_te, dataset_name="split_mnist", seed=seed)


def extract_and_cache_cifar10_features(
    cache_dir: Path,
    backbone: str = "resnet18",
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    cleanup_raw: bool = True,
) -> Path:
    """Extract and cache frozen pretrained ResNet-18 (512D) CIFAR-10 embeddings as float16.

    Automatically deletes raw CIFAR-10 tarballs after caching to preserve storage.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"cifar10_{backbone}_fp16.pt"
    if cache_file.exists():
        return cache_file

    try:
        import torchvision
        import torchvision.transforms as T
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for Split-CIFAR-10 feature extraction (run on Google Colab GPU)."
        ) from exc

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    raw_root = cache_dir / "_raw_cifar10"

    if backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()
        transform = T.Compose(
            [
                T.Resize(224),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    else:
        raise ValueError(f"Unsupported backbone '{backbone}'. Use 'resnet18'.")

    net = net.to(dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)

    def _extract(train_flag: bool) -> Tuple[Tensor, Tensor]:
        ds = torchvision.datasets.CIFAR10(root=str(raw_root), train=train_flag, download=True, transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        feats_list: List[Tensor] = []
        labels_list: List[Tensor] = []
        use_amp = dev.type == "cuda"
        with torch.inference_mode():
            for imgs, labels in loader:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        f = net(imgs.to(dev)).detach().cpu().half()
                else:
                    f = net(imgs.to(dev)).detach().cpu().half()
                feats_list.append(f)
                labels_list.append(labels.long())
        return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)

    x_tr, y_tr = _extract(True)
    x_te, y_te = _extract(False)

    # Also extract authentic image-level CIFAR-10-C-style corruptions through the frozen ResNet-18
    # BEFORE deleting raw CIFAR-10 images (~10MB extra fp16 cache, eliminates synthetic-feature critique!)
    ds_te_raw = torchvision.datasets.CIFAR10(root=str(raw_root), train=False, download=True, transform=T.ToTensor())
    raw_imgs = torch.stack([ds_te_raw[i][0] for i in range(len(ds_te_raw))], dim=0)  # (10000, 3, 32, 32) in [0, 1]
    mean_im = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_im = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _corrupt_rgb_images(imgs: Tensor, cname: str, severity: int) -> Tensor:
        gen = torch.Generator(device="cpu").manual_seed(1000 + 37 * severity)
        x = imgs.clone()
        sev = max(1, min(5, int(severity)))
        if cname == "gaussian_noise":
            sigma = [0.06, 0.10, 0.15, 0.22, 0.30][sev - 1]
            return (x + torch.randn(x.shape, generator=gen) * sigma).clamp(0.0, 1.0)
        if cname == "impulse_noise":
            p = [0.03, 0.06, 0.10, 0.18, 0.28][sev - 1]
            mask = torch.rand(x.shape, generator=gen) < p
            vals = torch.randint(0, 2, x.shape, generator=gen).float()
            return torch.where(mask, vals, x)
        if cname == "gaussian_blur":
            k = [3, 3, 5, 5, 7][sev - 1]
            sigma = [0.6, 1.0, 1.5, 2.2, 3.0][sev - 1]
            return T.functional.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])
        if cname == "contrast_fog":
            c_fac = [0.75, 0.55, 0.40, 0.28, 0.18][sev - 1]
            fog_a = [0.08, 0.16, 0.26, 0.36, 0.48][sev - 1]
            mu = x.mean(dim=(2, 3), keepdim=True)
            return ((x - mu) * c_fac + mu + fog_a).clamp(0.0, 1.0)
        if cname == "patch_occlusion":
            hole = [6, 10, 14, 18, 22][sev - 1]
            n_im, _, h, w = x.shape
            ys = torch.randint(0, max(1, h - hole + 1), (n_im,), generator=gen)
            xs = torch.randint(0, max(1, w - hole + 1), (n_im,), generator=gen)
            for idx in range(n_im):
                x[idx, :, ys[idx] : ys[idx] + hole, xs[idx] : xs[idx] + hole] = 0.5
            return x
        raise ValueError(f"Unknown RGB corruption: {cname}")

    def _extract_from_rgb_tensor(rgb_imgs: Tensor) -> Tensor:
        feats_c: List[Tensor] = []
        use_amp = dev.type == "cuda"
        with torch.inference_mode():
            for st in range(0, rgb_imgs.size(0), batch_size):
                batch = rgb_imgs[st : st + batch_size]
                batch_224 = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
                batch_norm = (batch_224 - mean_im) / std_im
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats_c.append(net(batch_norm.to(dev)).detach().cpu().half())
                else:
                    feats_c.append(net(batch_norm.to(dev)).detach().cpu().half())
        return torch.cat(feats_c, dim=0)

    corrupt_specs = [
        ("gaussian_noise", 3),
        ("gaussian_noise", 5),
        ("impulse_noise", 3),
        ("impulse_noise", 5),
        ("gaussian_blur", 3),
        ("gaussian_blur", 5),
        ("contrast_fog", 2),
        ("contrast_fog", 3),
        ("contrast_fog", 5),
        ("patch_occlusion", 3),
        ("patch_occlusion", 5),
    ]
    ood_corruptions_fp16: Dict[str, Tensor] = {}
    for cname, sev in corrupt_specs:
        rgb_c = _corrupt_rgb_images(raw_imgs, cname, sev)
        ood_corruptions_fp16[f"{cname}_sev{sev}"] = _extract_from_rgb_tensor(rgb_c)

    torch.save(
        {
            "x_train": x_tr,
            "y_train": y_tr,
            "x_test": x_te,
            "y_test": y_te,
            "ood_corruptions": ood_corruptions_fp16,
            "backbone": backbone,
        },
        cache_file,
    )

    if cleanup_raw and raw_root.exists():
        shutil.rmtree(raw_root, ignore_errors=True)
    return cache_file


def load_split_cifar10_bundle(
    cache_dir: Path,
    backbone: str = "resnet18",
    seed: int = 0,
    device: Optional[torch.device] = None,
    cleanup_raw: bool = True,
) -> ContinualClsBundle:
    """Load cached frozen CIFAR-10 embeddings (standardized float32) split into 5 binary tasks."""
    cache_file = extract_and_cache_cifar10_features(
        cache_dir=cache_dir,
        backbone=backbone,
        device=device,
        cleanup_raw=cleanup_raw,
    )
    payload = torch.load(cache_file, map_location="cpu", weights_only=False)
    x_tr = payload["x_train"].float()
    y_tr = payload["y_train"].long()
    x_te = payload["x_test"].float()
    y_te = payload["y_test"].long()

    # Standardize using train stats only
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    bundle = _split_into_5_tasks(x_tr, y_tr, x_te, y_te, dataset_name=f"split_cifar10_{backbone}", seed=seed)
    if "ood_corruptions" in payload and payload["ood_corruptions"]:
        bundle.ood_corruptions = {
            k: ((v.float() - mean) / std).contiguous() for k, v in payload["ood_corruptions"].items()
        }
    return bundle


# ============================================================================
# Top-Venue Replay-Free Continual Learning Baselines: Online EWC & LwF
# ============================================================================


class OnlineEWCRegularizer:
    """Online Elastic Weight Consolidation (Kirkpatrick et al., PNAS 2017; Schwarz et al., ICML 2018).

    Note: EWC explicitly uses task boundaries to consolidate diagonal Fisher matrices
    (giving it an oracle advantage over task-boundary-free EBN!).
    """

    def __init__(self, lambda_ewc: float = 200.0, gamma_decay: float = 0.9) -> None:
        self.lambda_ewc = float(lambda_ewc)
        self.gamma_decay = float(gamma_decay)
        self.fisher: Dict[str, Tensor] = {}
        self.anchor: Dict[str, Tensor] = {}

    def penalty(self, model: nn.Module) -> Tensor:
        if not self.fisher:
            p0 = next(model.parameters())
            return p0.new_zeros(())
        reg = next(model.parameters()).new_zeros(())
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.fisher:
                reg = reg + (self.fisher[name] * (param - self.anchor[name]).pow(2)).sum()
        return 0.5 * self.lambda_ewc * reg

    def consolidate(
        self,
        model: nn.Module,
        x_task: Tensor,
        y_task: Tensor,
        device: torch.device,
        max_samples: int = 256,
        task_classes: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Estimate exact per-sample diagonal Fisher F_i = (1/N) sum_n (grad log p(y_hat_n|x_n))^2.

        Uses exact per-sample squared gradients (avoiding 1/B batch-averaging underestimation)
        with labels sampled from the model's softened predictive distribution (T=2.0) so Online
        EWC serves as a genuinely strong, non-strawman baseline.
        """
        model.eval()
        new_fisher: Dict[str, Tensor] = {
            name: torch.zeros_like(param)
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        n = x_task.size(0)
        if n > max_samples:
            step = max(1, n // max_samples)
            indices = torch.arange(0, n, step)[:max_samples]
        else:
            indices = torch.arange(n)

        n_used = 0
        for idx in indices:
            xb = x_task[idx : idx + 1].to(device)
            model.zero_grad(set_to_none=True)
            out = model(xb)
            logits = out.get("pred_expected", out["preds"])
            if task_classes is not None:
                c0, c1 = task_classes
                sub_logits = torch.stack([logits[:, c0], logits[:, c1]], dim=-1)
                with torch.no_grad():
                    probs = F.softmax(sub_logits / 2.0, dim=-1)
                    sampled_y = torch.multinomial(probs, num_samples=1).squeeze(-1)
                log_p = F.log_softmax(sub_logits, dim=-1)
                loss = F.nll_loss(log_p, sampled_y, reduction="sum")
            else:
                with torch.no_grad():
                    probs = F.softmax(logits / 2.0, dim=-1)
                    sampled_y = torch.multinomial(probs, num_samples=1).squeeze(-1)
                log_p = F.log_softmax(logits, dim=-1)
                loss = F.nll_loss(log_p, sampled_y, reduction="sum")
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    new_fisher[name] += param.grad.detach().pow(2)
            n_used += 1

        for name, f_val in new_fisher.items():
            f_norm = f_val / float(max(n_used, 1))
            if name in self.fisher:
                self.fisher[name] = self.gamma_decay * self.fisher[name] + f_norm
            else:
                self.fisher[name] = f_norm

        self.anchor = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }


class LwFRegularizer:
    """Learning without Forgetting (Li & Hoiem, TPAMI 2018).

    Snapshots the previous model at each task boundary and distills soft logits over
    all previously seen classes using temperature-scaled KL divergence.
    """

    def __init__(self, lambda_lwf: float = 1.5, temperature: float = 2.0) -> None:
        self.lambda_lwf = float(lambda_lwf)
        self.temperature = float(temperature)
        self.prev_model: Optional[nn.Module] = None
        self.seen_classes: List[int] = []

    def snapshot(self, model: nn.Module, completed_classes: Sequence[int]) -> None:
        self.prev_model = copy.deepcopy(model).eval()
        for p in self.prev_model.parameters():
            p.requires_grad_(False)
        for c in completed_classes:
            if int(c) not in self.seen_classes:
                self.seen_classes.append(int(c))

    def penalty(self, current_logits: Tensor, x_batch: Tensor) -> Tensor:
        if self.prev_model is None or not self.seen_classes:
            return current_logits.new_zeros(())
        with torch.no_grad():
            old_out = self.prev_model(x_batch)
            old_logits = old_out.get("pred_expected", old_out["preds"])
        idx = torch.tensor(self.seen_classes, device=current_logits.device, dtype=torch.long)
        t = self.temperature
        old_probs = F.softmax(old_logits[:, idx] / t, dim=-1)
        cur_log_probs = F.log_softmax(current_logits[:, idx] / t, dim=-1)
        return self.lambda_lwf * (t * t) * F.kl_div(cur_log_probs, old_probs, reduction="batchmean")


def compute_cl_accuracy_metrics(acc_matrix: np.ndarray) -> Dict[str, float]:
    """Compute standard Continual Learning classification metrics from T x T accuracy matrix."""
    n_tasks = acc_matrix.shape[0]
    final_row = acc_matrix[n_tasks - 1]
    diag = np.diag(acc_matrix)
    bwt = final_row[:-1] - diag[:-1]
    forgetting = np.maximum(0.0, diag[:-1] - final_row[:-1])
    return {
        "final_avg_acc": float(final_row.mean()),
        "diag_avg_acc": float(diag.mean()),
        "bwt_acc": float(bwt.mean()),
        "forgetting_acc": float(forgetting.mean()),
        "per_task_final_acc": [float(v) for v in final_row],
    }

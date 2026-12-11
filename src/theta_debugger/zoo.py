"""Eval-zoo model loaders and fast GPU CIFAR-10/100 evaluation utilities."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn.functional as F
import torchvision
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


@dataclass(frozen=True)
class ZooSpec:
    name: str
    repo_id: str
    dataset: str  # "cifar10" or "cifar100"
    num_classes: int


ZOO_SPECS: dict[str, ZooSpec] = {
    "vit_cifar10": ZooSpec(
        name="vit_cifar10",
        repo_id="weightspacelabs/eval-zoo-vit-cifar10",
        dataset="cifar10",
        num_classes=10,
    ),
    "resnet18_cifar10": ZooSpec(
        name="resnet18_cifar10",
        repo_id="weightspacelabs/eval-zoo-resnet18-cifar10",
        dataset="cifar10",
        num_classes=10,
    ),
    "resnet18_cifar100": ZooSpec(
        name="resnet18_cifar100",
        repo_id="weightspacelabs/eval-zoo-resnet18-cifar100",
        dataset="cifar100",
        num_classes=100,
    ),
}


def _load_make_model_from_repo(repo_id: str) -> Any:
    """Download model.py from a HF dataset repo and return its make_model callable."""
    model_py = hf_hub_download(repo_id, "model.py", repo_type="dataset")
    spec = importlib.util.spec_from_file_location(
        f"zoo_model_{repo_id.replace('/', '_').replace('-', '_')}", model_py
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load model.py from {repo_id}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_model


def make_zoo_model(task: str) -> nn.Module:
    """Instantiate an eval-zoo architecture matching the released checkpoint keys."""
    spec = ZOO_SPECS[task]
    if task == "vit_cifar10":
        return timm.create_model(
            "vit_small_patch16_224",
            img_size=32,
            patch_size=4,
            num_classes=10,
            drop_path_rate=0.1,
        ).eval()
    make_model = _load_make_model_from_repo(spec.repo_id)
    return make_model().eval()


def load_zoo_checkpoint(
    task: str,
    model_id: str = "model_00",
    epoch: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a specific eval-zoo checkpoint (defaults to final epoch for model_id)."""
    spec = ZOO_SPECS[task]
    ds = load_dataset(spec.repo_id, split="test")
    rows = [row for row in ds if row["model"] == model_id]
    if not rows:
        available = sorted({row["model"] for row in ds})
        raise ValueError(f"Model {model_id!r} not found in {spec.repo_id}; available={available[:5]}")
    if epoch is None:
        row = max(rows, key=lambda r: int(r["epoch"]))
    else:
        matches = [r for r in rows if int(r["epoch"]) == epoch]
        if not matches:
            raise ValueError(f"Epoch {epoch} not found for {model_id} in {spec.repo_id}")
        row = matches[0]
    ckpt_path = hf_hub_download(
        spec.repo_id, row["checkpoint"], repo_type="dataset"
    )
    model = make_zoo_model(task)
    model.load_state_dict(load_file(ckpt_path), strict=True)
    model.eval()
    meta = {
        "task": task,
        "repo_id": spec.repo_id,
        "model_id": model_id,
        "epoch": int(row["epoch"]),
        "checkpoint": row["checkpoint"],
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def load_cifar_test_tensors(
    dataset: str,
    data_root: str | Path,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the full 10k CIFAR-10 or CIFAR-100 test split onto GPU for sub-second eval.

    Uses Hugging Face Hub (`uoft-cs/cifar10` / `uoft-cs/cifar100`) test-only split
    cached as a single `.pt` file so it downloads in ~2s instead of slow cs.toronto.edu.
    """
    import numpy as np

    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    cache_pt = data_root / f"{dataset}_test_norm.pt"

    if cache_pt.is_file():
        blob = torch.load(cache_pt, map_location="cpu", weights_only=True)
        return blob["x"].to(device), blob["y"].to(device)

    if dataset == "cifar10":
        hf_ds = load_dataset("uoft-cs/cifar10", split="test")
        img_col, lbl_col = "img", "label"
        mean_vals, std_vals = CIFAR10_MEAN, CIFAR10_STD
    elif dataset == "cifar100":
        hf_ds = load_dataset("uoft-cs/cifar100", split="test")
        img_col, lbl_col = "img", "fine_label"
        mean_vals, std_vals = CIFAR100_MEAN, CIFAR100_STD
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    arr = np.stack([np.asarray(img, dtype=np.uint8) for img in hf_ds[img_col]], axis=0)
    x = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(mean_vals, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std
    y = torch.tensor(hf_ds[lbl_col], dtype=torch.long)
    torch.save({"x": x, "y": y}, cache_pt)
    return x.to(device), y.to(device)


def load_cifar_train_subset(
    dataset: str,
    data_root: str | Path,
    n_samples: int = 2048,
    device: str = "cuda",
) -> torch.Tensor:
    """Load a deterministic normalized CIFAR-10/100 train subset for BatchNorm recalibration."""
    import numpy as np

    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    cache_pt = data_root / f"{dataset}_train_bn_{n_samples}.pt"

    if cache_pt.is_file():
        x = torch.load(cache_pt, map_location="cpu", weights_only=True)
        return x.to(device)

    if dataset == "cifar10":
        hf_ds = load_dataset("uoft-cs/cifar10", split=f"train[:{n_samples}]")
        img_col = "img"
        mean_vals, std_vals = CIFAR10_MEAN, CIFAR10_STD
    elif dataset == "cifar100":
        hf_ds = load_dataset("uoft-cs/cifar100", split=f"train[:{n_samples}]")
        img_col = "img"
        mean_vals, std_vals = CIFAR100_MEAN, CIFAR100_STD
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    arr = np.stack([np.asarray(img, dtype=np.uint8) for img in hf_ds[img_col]], axis=0)
    x = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(mean_vals, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std
    torch.save(x, cache_pt)
    return x.to(device)


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


@torch.inference_mode()
def recalibrate_batchnorm_(
    model: nn.Module,
    x_train: torch.Tensor,
    batch_size: int = 256,
) -> None:
    """Reset and recompute BatchNorm running stats via one pass over x_train (standard WSL eval)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative average
    model.train()
    for start in range(0, x_train.shape[0], batch_size):
        model(x_train[start : start + batch_size])
    model.eval()


def count_negative_bn_vars(state_dict: dict[str, torch.Tensor]) -> int:
    """Count negative entries in BatchNorm running_var buffers."""
    neg = 0
    for key, val in state_dict.items():
        if key.endswith("running_var") and torch.is_tensor(val) and val.is_floating_point():
            neg += int((val < 0).sum().item())
    return neg


def clamp_bn_running_var(
    state_dict: dict[str, torch.Tensor], eps: float = 1e-5
) -> dict[str, torch.Tensor]:
    """Return a shallow copy of state_dict with BatchNorm running_var clamped >= eps."""
    out = dict(state_dict)
    for key, val in state_dict.items():
        if key.endswith("running_var") and torch.is_tensor(val) and val.is_floating_point():
            out[key] = val.clamp(min=eps)
    return out


@torch.inference_mode()
def evaluate_state_dict(
    model_template: nn.Module,
    state_dict: dict[str, torch.Tensor],
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 500,
    n_bins: int = 15,
) -> dict[str, float]:
    """Evaluate top-1 accuracy (%), CE loss, and 15-bin ECE on GPU-cached test tensors."""
    model_template.load_state_dict(state_dict, strict=True)
    model_template.to(x_test.device).eval()

    logits_list = []
    for start in range(0, x_test.shape[0], batch_size):
        logits_list.append(model_template(x_test[start : start + batch_size]).float())
    logits = torch.cat(logits_list, dim=0)

    has_nan = bool(not torch.isfinite(logits).all())
    if has_nan:
        return {
            "top1": 0.0,
            "ce": float("nan"),
            "ece": float("nan"),
            "has_nan": 1.0,
        }

    ce = float(F.cross_entropy(logits, y_test).item())
    preds = logits.argmax(dim=-1)
    correct = (preds == y_test).float()
    top1 = float(100.0 * correct.mean().item())

    probs = F.softmax(logits, dim=-1)
    confidences, _ = probs.max(dim=-1)
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    ece = 0.0
    n_total = float(logits.shape[0])
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(in_bin.sum().item())
        if count > 0:
            acc_bin = float(correct[in_bin].mean().item())
            conf_bin = float(confidences[in_bin].mean().item())
            ece += (count / n_total) * abs(acc_bin - conf_bin)

    return {
        "top1": round(top1, 4),
        "ce": round(ce, 5),
        "ece": round(ece, 5),
        "has_nan": 0.0,
    }


def evaluate_with_bn_report(
    model_template: nn.Module,
    state_dict: dict[str, torch.Tensor],
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    x_train_bn: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate raw state_dict, clamped-BN (if neg vars), and BN-recalibrated (if x_train_bn)."""
    neg_bn = count_negative_bn_vars(state_dict)
    raw = evaluate_state_dict(model_template, state_dict, x_test, y_test)
    result: dict[str, Any] = {
        **raw,
        "neg_bn_vars": neg_bn,
    }
    if neg_bn > 0:
        clamped = evaluate_state_dict(
            model_template, clamp_bn_running_var(state_dict), x_test, y_test
        )
        result["top1_bn_clamped"] = clamped["top1"]
        result["ce_bn_clamped"] = clamped["ce"]
        result["ece_bn_clamped"] = clamped["ece"]
    if x_train_bn is not None and has_batchnorm(model_template):
        model_template.load_state_dict(state_dict, strict=True)
        model_template.to(x_test.device)
        recalibrate_batchnorm_(model_template, x_train_bn)
        recal_sd = {k: v.detach().cpu() for k, v in model_template.state_dict().items()}
        recal = evaluate_state_dict(model_template, recal_sd, x_test, y_test)
        result["top1_bn_recal"] = recal["top1"]
        result["ce_bn_recal"] = recal["ce"]
        result["ece_bn_recal"] = recal["ece"]
    return result

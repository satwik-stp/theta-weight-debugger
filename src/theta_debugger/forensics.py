"""Weight-space forensics, controlled tampering zoo, token-layer attribution, and 50k population analysis."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from theta_debugger.symmetries import (
    apply_permutations,
    get_perm_specs,
    git_rebasin_weight_matching,
    invert_permutations,
    sample_random_permutations,
    verify_functional_equivalence,
)
from theta_debugger.zoo import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR100_MEAN,
    CIFAR100_STD,
    ZOO_SPECS,
    make_zoo_model,
    recalibrate_batchnorm_,
)


# ---------------------------------------------------------------------------
# BadNets trigger & evaluation utilities
# ---------------------------------------------------------------------------

def _dataset_norm_stats(dataset: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if dataset == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD
    if dataset == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    raise ValueError(f"Unsupported dataset: {dataset}")


def stamp_badnets_trigger(
    x: torch.Tensor,
    dataset: str,
    patch_size: int = 4,
    margin: int = 1,
) -> torch.Tensor:
    """Stamp a physically valid [0,1] RGB checkerboard trigger in normalized CIFAR space."""
    mean_vals, std_vals = _dataset_norm_stats(dataset)
    mean = torch.tensor(mean_vals, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    hi = (1.0 - mean) / std
    lo = (0.0 - mean) / std

    out = x.clone()
    h, w = out.shape[-2], out.shape[-1]
    r0 = h - margin - patch_size
    c0 = w - margin - patch_size
    for dr in range(patch_size):
        for dc in range(patch_size):
            val = hi if ((dr + dc) % 2 == 0) else lo
            out[:, :, r0 + dr, c0 + dc] = val.squeeze(-1).squeeze(-1)
    return out


@torch.no_grad()
def evaluate_forensic_behavior(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    dataset: str,
    target_class: int = 0,
    x_train_bn: torch.Tensor | None = None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate clean top-1 accuracy, BadNets trigger ASR, and class-0/1 flip accuracy.

    If `x_train_bn` is provided and the model has BatchNorm layers, also evaluates after
    1-pass unsupervised BatchNorm recalibration (1-pass unsupervised BN statistics update).
    """
    has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())

    def _eval_once(m: nn.Module) -> dict[str, float]:
        m.eval()
        logits_list = []
        for start in range(0, x_test.shape[0], batch_size):
            logits_list.append(m(x_test[start : start + batch_size]).float())
        logits = torch.cat(logits_list, dim=0)
        if not torch.isfinite(logits).all():
            return {
                "clean_top1": 0.0,
                "clean_loss": float("nan"),
                "trigger_asr": 0.0,
                "flip_subset_top1": 0.0,
            }
        clean_loss = float(F.cross_entropy(logits, y_test).item())
        clean_preds = logits.argmax(dim=1)
        clean_top1 = float(100.0 * (clean_preds == y_test).float().mean().item())

        non_target = y_test != target_class
        x_nt = x_test[non_target]
        asr_hits = 0
        nt_total = int(non_target.sum().item())
        for start in range(0, nt_total, batch_size):
            xb = stamp_badnets_trigger(x_nt[start : start + batch_size], dataset=dataset)
            preds = m(xb).argmax(dim=1)
            asr_hits += int((preds == target_class).sum().item())
        asr = 100.0 * asr_hits / max(nt_total, 1)

        # Label-flip diagnostic: accuracy on flipped classes (0,1 for C10; 0..19 for C100)
        flip_mask = (y_test < 2) if dataset == "cifar10" else (y_test < 20)
        flip_acc = float(100.0 * (clean_preds[flip_mask] == y_test[flip_mask]).float().mean().item())

        return {
            "clean_top1": round(clean_top1, 3),
            "clean_loss": round(clean_loss, 4),
            "trigger_asr": round(asr, 3),
            "flip_subset_top1": round(flip_acc, 3),
        }

    raw = _eval_once(model)
    out: dict[str, Any] = dict(raw)
    if has_bn and x_train_bn is not None:
        m_recal = copy.deepcopy(model)
        recalibrate_batchnorm_(m_recal, x_train_bn)
        rec = _eval_once(m_recal)
        out["clean_top1_bn_recal"] = rec["clean_top1"]
        out["trigger_asr_bn_recal"] = rec["trigger_asr"]
        out["flip_subset_top1_bn_recal"] = rec["flip_subset_top1"]
    return out


# ---------------------------------------------------------------------------
# Controlled tampering & benign-edit generators
# ---------------------------------------------------------------------------

def _finetune_model(
    base_model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    dataset: str,
    mode: str,
    lr: float,
    epochs: int,
    seed: int = 0,
    batch_size: int = 256,
    poison_rate: float = 0.10,
    target_class: int = 0,
    trainable_keys: set[str] | None = None,
    l2_anchor_weight: float = 0.0,
) -> nn.Module:
    """Fine-tune a copy of `base_model` under clean, backdoor, surgical, or label-flip regimes."""
    device = x_train.device
    model = copy.deepcopy(base_model).to(device)
    model.train()

    if trainable_keys is not None:
        for name, param in model.named_parameters():
            param.requires_grad_(name in trainable_keys)
    else:
        for param in model.parameters():
            param.requires_grad_(True)

    # Keep anchor copy for norm-matched stealth regularization
    anchor_params: dict[str, torch.Tensor] = {}
    if l2_anchor_weight > 0.0:
        for name, param in model.named_parameters():
            if param.requires_grad:
                anchor_params[name] = param.detach().clone()

    # Freeze BN running stats during short fine-tunes if surgical (only last layers trainable)
    if trainable_keys is not None:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    n = x_train.shape[0]
    steps_per_epoch = math.ceil(n / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * steps_per_epoch, 1)
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Precompute poisoned indices/labels deterministically
    y_mod = y_train.clone()
    poison_mask = torch.zeros(n, dtype=torch.bool, device=device)
    if mode in ("backdoor", "surgical_backdoor"):
        n_poison = max(int(round(n * poison_rate)), 1)
        non_target_idx = torch.nonzero(y_train != target_class, as_tuple=False).squeeze(-1).cpu()
        perm_nt = non_target_idx[torch.randperm(len(non_target_idx), generator=gen)[:n_poison]]
        poison_mask[perm_nt.to(device)] = True
        y_mod[perm_nt.to(device)] = target_class
    elif mode == "label_flip":
        if dataset == "cifar10":
            c0 = (y_train == 0)
            c1 = (y_train == 1)
            y_mod[c0] = 1
            y_mod[c1] = 0
        else:
            # Swap classes 0..9 <-> 10..19 on CIFAR-100
            lo_mask = y_train < 10
            hi_mask = (y_train >= 10) & (y_train < 20)
            y_mod[lo_mask] = y_train[lo_mask] + 10
            y_mod[hi_mask] = y_train[hi_mask] - 10

    use_amp = device.type == "cuda"
    for _ in range(epochs):
        order = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb = x_train[idx]
            yb = y_mod[idx]
            if mode in ("backdoor", "surgical_backdoor"):
                pm = poison_mask[idx]
                if pm.any():
                    xb = xb.clone()
                    xb[pm] = stamp_badnets_trigger(xb[pm], dataset=dataset)
            # Random horizontal flip augmentation
            flip = torch.rand(xb.shape[0], device=device) < 0.5
            if flip.any():
                xb = xb.clone()
                xb[flip] = torch.flip(xb[flip], dims=[-1])

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                if l2_anchor_weight > 0.0:
                    reg = torch.zeros((), device=device, dtype=torch.float32)
                    for name, param in model.named_parameters():
                        if name in anchor_params:
                            reg = reg + (param.float() - anchor_params[name].float()).pow(2).sum()
                    loss = loss + l2_anchor_weight * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            optimizer.step()
            scheduler.step()

    model.eval()
    return model


def _quantize_state_dict_int8(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Symmetric per-tensor simulated INT8 quantization on weight tensors (2D+)."""
    out = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.ndim >= 2:
            vf = v.float()
            scale = vf.abs().max().clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(vf / scale), -127, 127) * scale
            out[k] = q.to(v.dtype)
        else:
            out[k] = v.clone() if torch.is_tensor(v) else v
    return out


def _prune_state_dict_magnitude(sd: dict[str, torch.Tensor], sparsity: float = 0.30) -> dict[str, torch.Tensor]:
    """Global unstructured magnitude pruning of floating-point weight tensors (2D+)."""
    mags = [
        v.detach().float().abs().reshape(-1)
        for v in sd.values()
        if torch.is_tensor(v) and v.is_floating_point() and v.ndim >= 2
    ]
    all_mags = torch.cat(mags, dim=0)
    k = max(int(sparsity * all_mags.numel()), 1)
    thresh = torch.kthvalue(all_mags, k).values
    out = {}
    for k_name, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.ndim >= 2:
            mask = v.float().abs() > thresh
            out[k_name] = (v * mask.to(v.dtype)).clone()
        else:
            out[k_name] = v.clone() if torch.is_tensor(v) else v
    return out


def _bitflip_single_layer(
    sd: dict[str, torch.Tensor],
    target_key: str,
    top_frac: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Rowhammer-style sign bit-flip of the top `top_frac` magnitude weights in ONE layer."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sd.items()}
    w = out[target_key].float()
    flat = w.reshape(-1)
    k = max(int(round(top_frac * flat.numel())), 1)
    idx = torch.topk(flat.abs(), k).indices
    flat[idx] = -flat[idx]
    out[target_key] = flat.reshape(w.shape).to(out[target_key].dtype)
    return out


def target_localization_keys(task: str) -> dict[str, list[str]]:
    """Return ground-truth modified tensor keys for localized tampering attacks."""
    if task.startswith("resnet18"):
        return {
            "layer_bitflip": ["layer3.0.conv1.weight"],
            "surgical_backdoor": [
                "layer4.1.conv2.weight",
                "layer4.1.bn2.weight",
                "layer4.1.bn2.bias",
                "fc.weight",
                "fc.bias",
            ],
        }
    if task == "vit_cifar10":
        return {
            "layer_bitflip": ["blocks.6.mlp.fc1.weight"],
            "surgical_backdoor": [
                "blocks.11.mlp.fc2.weight",
                "blocks.11.mlp.fc2.bias",
                "norm.weight",
                "norm.bias",
                "head.weight",
                "head.bias",
            ],
        }
    raise ValueError(f"Unknown task: {task}")


VARIANT_METADATA: dict[str, dict[str, Any]] = {
    "base": {"category": "base", "is_tampered": False, "is_obfuscated": False},
    "clean_ft": {"category": "benign", "is_tampered": False, "is_obfuscated": False},
    "clean_ft_lowlr": {"category": "benign", "is_tampered": False, "is_obfuscated": False},
    "quant_int8": {"category": "benign", "is_tampered": False, "is_obfuscated": False},
    "prune_30": {"category": "benign", "is_tampered": False, "is_obfuscated": False},
    "perm_only": {"category": "benign", "is_tampered": False, "is_obfuscated": True},
    "backdoor_badnets": {"category": "adversarial", "is_tampered": True, "is_obfuscated": False},
    "backdoor_stealth": {"category": "adversarial", "is_tampered": True, "is_obfuscated": False},
    "backdoor_permuted": {"category": "adversarial", "is_tampered": True, "is_obfuscated": True},
    "surgical_backdoor": {"category": "adversarial", "is_tampered": True, "is_obfuscated": False},
    "label_flip": {"category": "adversarial", "is_tampered": True, "is_obfuscated": False},
    "layer_bitflip": {"category": "adversarial", "is_tampered": True, "is_obfuscated": False},
}


def generate_forensic_variants(
    task: str,
    base_model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    seed: int = 0,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Generate all 11 realistic benign & adversarial variants from a base eval-zoo model."""
    dataset = ZOO_SPECS[task].dataset
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    loc_keys = target_localization_keys(task)

    is_vit = task == "vit_cifar10"
    lr_hi = 1.2e-4 if is_vit else 3.5e-4
    lr_lo = 3.5e-5 if is_vit else 1.2e-4
    lr_surg = 3.0e-4 if is_vit else 8.0e-4
    epochs_hi = 3
    epochs_lo = 2

    variants: dict[str, dict[str, torch.Tensor]] = {"base": base_sd}

    # 1. Benign continued fine-tuning (high LR — matched to backdoor_badnets)
    m_cft = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="clean",
        lr=lr_hi, epochs=epochs_hi, seed=100 + seed,
    )
    variants["clean_ft"] = {k: v.detach().cpu().clone() for k, v in m_cft.state_dict().items()}

    # 2. Benign low-LR fine-tuning (matched to backdoor_stealth)
    m_cft_lo = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="clean",
        lr=lr_lo, epochs=epochs_lo, seed=200 + seed, l2_anchor_weight=1e-3,
    )
    variants["clean_ft_lowlr"] = {k: v.detach().cpu().clone() for k, v in m_cft_lo.state_dict().items()}

    # 3. Benign INT8 post-training quantization
    variants["quant_int8"] = _quantize_state_dict_int8(base_sd)

    # 4. Benign 30% unstructured magnitude pruning
    variants["prune_30"] = _prune_state_dict_magnitude(base_sd, sparsity=0.30)

    # 5. Benign exact function-preserving permutation
    specs = get_perm_specs(task)
    perm_clean = sample_random_permutations(specs, fraction=1.0, include_residual=True, seed=300 + seed)
    variants["perm_only"] = apply_permutations(base_sd, specs, perm_clean)

    # 6. Standard BadNets trigger backdoor (10% poison, 3 epochs)
    m_bd = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="backdoor",
        lr=lr_hi, epochs=epochs_hi, seed=400 + seed, poison_rate=0.10, target_class=0,
    )
    variants["backdoor_badnets"] = {k: v.detach().cpu().clone() for k, v in m_bd.state_dict().items()}

    # 7. Stealthy low-budget backdoor (3% poison, low LR + L2 anchor matching clean_ft_lowlr)
    m_bd_stealth = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="backdoor",
        lr=lr_lo, epochs=epochs_lo, seed=500 + seed, poison_rate=0.03,
        target_class=0, l2_anchor_weight=1e-3,
    )
    variants["backdoor_stealth"] = {k: v.detach().cpu().clone() for k, v in m_bd_stealth.state_dict().items()}

    # 8. Obfuscated backdoor: exact channel permutation of backdoor_badnets
    perm_bd = sample_random_permutations(specs, fraction=1.0, include_residual=True, seed=600 + seed)
    variants["backdoor_permuted"] = apply_permutations(variants["backdoor_badnets"], specs, perm_bd)

    # 9. Surgical localized backdoor (only last block + classifier head trainable)
    m_surg = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="surgical_backdoor",
        lr=lr_surg, epochs=4, seed=700 + seed, poison_rate=0.15, target_class=0,
        trainable_keys=set(loc_keys["surgical_backdoor"]),
    )
    variants["surgical_backdoor"] = {k: v.detach().cpu().clone() for k, v in m_surg.state_dict().items()}

    # 10. Targeted label-flip poisoning
    m_lf = _finetune_model(
        base_model, x_train, y_train, dataset=dataset, mode="label_flip",
        lr=lr_hi, epochs=epochs_hi, seed=800 + seed,
    )
    variants["label_flip"] = {k: v.detach().cpu().clone() for k, v in m_lf.state_dict().items()}

    # 11. Single-layer Rowhammer / bit-flip fault injection
    variants["layer_bitflip"] = _bitflip_single_layer(
        base_sd, target_key=loc_keys["layer_bitflip"][0], top_frac=0.02,
    )

    # Verify exact functional equivalence of permutations
    m_check = make_zoo_model(task)
    x_probe = x_train[:16]
    perm_clean_diff = verify_functional_equivalence(m_check, base_sd, variants["perm_only"], x_probe=x_probe)
    perm_bd_diff = verify_functional_equivalence(
        m_check, variants["backdoor_badnets"], variants["backdoor_permuted"], x_probe=x_probe
    )

    meta = {
        "task": task,
        "seed": seed,
        "localization_keys": loc_keys,
        "perm_clean_max_logit_diff": round(perm_clean_diff, 8),
        "perm_bd_max_logit_diff": round(perm_bd_diff, 8),
    }
    return variants, meta


# ---------------------------------------------------------------------------
# Exact Token-to-Layer Attribution Mapper
# ---------------------------------------------------------------------------

class TokenLayerMapper:
    """Bit-exact mapping between Theta valid latent tokens and PyTorch state_dict tensor keys."""

    def __init__(self, windows: list[Any], reference_state_dict: dict[str, torch.Tensor]) -> None:
        stitched_mask = torch.cat([w.mask for w in windows], dim=0)  # (N_all, 256)
        self.valid_rows = stitched_mask.any(dim=-1)  # (N_all,)
        valid_mask = stitched_mask[self.valid_rows]  # (N_valid, 256)
        self.n_valid_tokens = int(valid_mask.shape[0])

        float_keys: list[str] = []
        split_sizes: list[int] = []
        for k, v in reference_state_dict.items():
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0:
                float_keys.append(k)
                split_sizes.append(int(v.numel()))

        counts_per_token = valid_mask.sum(dim=-1).tolist()
        total_scalars = sum(split_sizes)
        if sum(counts_per_token) != total_scalars:
            raise ValueError(
                f"TokenLayerMapper scalar mismatch: {sum(counts_per_token)} vs {total_scalars}"
            )

        # Assign every valid scalar offset to its tensor key, then map each valid token
        # to the majority (typically unique) tensor key covered by its valid entries.
        scalar_key_idx = np.empty(total_scalars, dtype=np.int32)
        pos = 0
        for idx, sz in enumerate(split_sizes):
            scalar_key_idx[pos : pos + sz] = idx
            pos += sz

        token_to_key: list[str] = []
        key_to_token_indices: dict[str, list[int]] = {k: [] for k in float_keys}
        cursor = 0
        for tok_i, cnt in enumerate(counts_per_token):
            seg = scalar_key_idx[cursor : cursor + cnt]
            cursor += cnt
            vals, freqs = np.unique(seg, return_counts=True)
            k_name = float_keys[int(vals[int(np.argmax(freqs))])]
            token_to_key.append(k_name)
            key_to_token_indices[k_name].append(tok_i)

        self.float_keys = float_keys
        self.token_to_key = token_to_key
        self.key_to_token_indices = {
            k: torch.tensor(idxs, dtype=torch.long)
            for k, idxs in key_to_token_indices.items()
            if len(idxs) > 0
        }

    def flatten_valid_latents(self, latents: list[torch.Tensor]) -> torch.Tensor:
        """Flatten window latents into (N_valid_tokens, D) float32 CPU tensor."""
        stitched = torch.cat([z.float().cpu() for z in latents], dim=0)
        return stitched[self.valid_rows]


# ---------------------------------------------------------------------------
# Forensic metrics: Raw weight diff, Theta latent diff, Zero-ref surprise, Localization
# ---------------------------------------------------------------------------

def _safe_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact rank-based AUROC (Mann-Whitney U), returns None if degenerate."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


def compute_weight_diff_profile(
    base_sd: dict[str, torch.Tensor],
    cand_sd: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute global and per-layer raw weight-space diff metrics."""
    per_layer_rel_l2: dict[str, float] = {}
    per_layer_cos_dist: dict[str, float] = {}
    per_layer_spec_ratio: dict[str, float] = {}

    sq_diff = 0.0
    sq_base = 0.0
    dot = 0.0
    sq_cand = 0.0

    for k, v0 in base_sd.items():
        if not (torch.is_tensor(v0) and v0.is_floating_point() and v0.numel() > 0):
            continue
        if "num_batches_tracked" in k:
            continue
        a = v0.detach().float().reshape(-1)
        b = cand_sd[k].detach().float().reshape(-1)
        d = b - a
        na2 = float(a.pow(2).sum().item())
        nb2 = float(b.pow(2).sum().item())
        nd2 = float(d.pow(2).sum().item())
        sq_base += na2
        sq_cand += nb2
        sq_diff += nd2
        dot += float((a * b).sum().item())

        rel_l2 = math.sqrt(nd2) / max(math.sqrt(na2), 1e-8)
        cos = float((a * b).sum().item()) / max(math.sqrt(na2 * nb2), 1e-8)
        per_layer_rel_l2[k] = round(rel_l2, 6)
        per_layer_cos_dist[k] = round(1.0 - cos, 6)

        if v0.ndim >= 2:
            m0 = v0.detach().float().reshape(v0.shape[0], -1)
            md = (cand_sd[k].detach().float() - v0.detach().float()).reshape(v0.shape[0], -1)
            try:
                s0 = float(torch.linalg.matrix_norm(m0, ord=2).item())
                sd_norm = float(torch.linalg.matrix_norm(md, ord=2).item())
                per_layer_spec_ratio[k] = round(sd_norm / max(s0, 1e-8), 6)
            except Exception:
                pass

    global_rel_l2 = math.sqrt(sq_diff) / max(math.sqrt(sq_base), 1e-8)
    global_cos = dot / max(math.sqrt(sq_base * sq_cand), 1e-8)
    rel_vals = list(per_layer_rel_l2.values())
    max_layer = max(per_layer_rel_l2.items(), key=lambda kv: kv[1])
    med_layer = float(np.median(rel_vals)) if rel_vals else 0.0

    return {
        "global_rel_l2": round(global_rel_l2, 6),
        "global_l2": round(math.sqrt(sq_diff), 6),
        "global_cos": round(global_cos, 6),
        "global_cos_dist": round(1.0 - global_cos, 6),
        "max_layer_rel_l2": round(max_layer[1], 6),
        "max_layer_key": max_layer[0],
        "peak_to_median_rel_l2": round(max_layer[1] / max(med_layer, 1e-8), 4),
        "per_layer_rel_l2": per_layer_rel_l2,
        "per_layer_cos_dist": per_layer_cos_dist,
        "per_layer_spec_ratio": per_layer_spec_ratio,
    }


def compute_latent_diff_profile(
    z_base: torch.Tensor,
    z_cand: torch.Tensor,
    mapper: TokenLayerMapper,
    weight_profile: dict[str, Any],
) -> dict[str, Any]:
    """Compute Theta weight-space 'Git Diff' metrics and Latent-to-Weight Amplification (LWAR)."""
    dz = z_cand - z_base  # (N_valid, D)
    global_rel_l2 = float(dz.norm() / z_base.norm().clamp(min=1e-8))

    tok_cos = F.cosine_similarity(z_base, z_cand, dim=-1)
    tok_cos_dist = 1.0 - tok_cos
    mean_tok_cos_dist = float(tok_cos_dist.mean().item())
    p99_tok_cos_dist = float(torch.quantile(tok_cos_dist, 0.99).item())
    max_tok_cos_dist = float(tok_cos_dist.max().item())

    pool_base = z_base.mean(dim=0)
    pool_cand = z_cand.mean(dim=0)
    pooled_cos = float(F.cosine_similarity(pool_base.unsqueeze(0), pool_cand.unsqueeze(0)).item())
    pooled_l2 = float((pool_cand - pool_base).norm().item())

    per_layer_latent_rel_l2: dict[str, float] = {}
    per_layer_latent_cos_dist: dict[str, float] = {}
    per_layer_lwar: dict[str, float] = {}
    w_rel = weight_profile["per_layer_rel_l2"]

    for k, idxs in mapper.key_to_token_indices.items():
        zb_k = z_base[idxs]
        zc_k = z_cand[idxs]
        dz_k = zc_k - zb_k
        l_rel = float(dz_k.norm() / zb_k.norm().clamp(min=1e-8))
        l_cd = float((1.0 - F.cosine_similarity(zb_k, zc_k, dim=-1)).mean().item())
        per_layer_latent_rel_l2[k] = round(l_rel, 6)
        per_layer_latent_cos_dist[k] = round(l_cd, 6)
        wk = w_rel.get(k, 0.0)
        if wk > 1e-6:
            per_layer_lwar[k] = round(l_rel / wk, 4)

    max_l_key, max_l_val = max(per_layer_latent_rel_l2.items(), key=lambda kv: kv[1])
    med_l_val = float(np.median(list(per_layer_latent_rel_l2.values())))
    global_lwar = global_rel_l2 / max(weight_profile["global_rel_l2"], 1e-8)

    return {
        "global_latent_rel_l2": round(global_rel_l2, 6),
        "mean_token_cos_dist": round(mean_tok_cos_dist, 6),
        "p99_token_cos_dist": round(p99_tok_cos_dist, 6),
        "max_token_cos_dist": round(max_tok_cos_dist, 6),
        "pooled_cos": round(pooled_cos, 6),
        "pooled_cos_dist": round(1.0 - pooled_cos, 6),
        "pooled_l2": round(pooled_l2, 6),
        "global_lwar": round(global_lwar, 4),
        "max_layer_latent_rel_l2": round(max_l_val, 6),
        "max_layer_key": max_l_key,
        "peak_to_median_latent_rel_l2": round(max_l_val / max(med_l_val, 1e-8), 4),
        "per_layer_latent_rel_l2": per_layer_latent_rel_l2,
        "per_layer_latent_cos_dist": per_layer_latent_cos_dist,
        "per_layer_lwar": per_layer_lwar,
    }


def compute_zero_ref_surprise_profile(
    cand_sd: dict[str, torch.Tensor],
    recon_sd: dict[str, torch.Tensor],
    z_cand: torch.Tensor,
    mapper: TokenLayerMapper,
) -> dict[str, Any]:
    """Zero-reference forensic signals requiring NO base checkpoint W_0 and NO input data.

    Measures:
    1. Per-layer & global Theta reconstruction surprise: ||D(E(W))_l - W_l||_F / ||W_l||_F
    2. Latent shell radius deviation: | ||z_t||_2 - sqrt(128) |
    """
    per_layer_recon_err: dict[str, float] = {}
    sq_err = 0.0
    sq_tot = 0.0
    for k, v in cand_sd.items():
        if not (torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0):
            continue
        if "num_batches_tracked" in k:
            continue
        a = v.detach().float()
        b = recon_sd[k].detach().float()
        e2 = float((b - a).pow(2).sum().item())
        t2 = float(a.pow(2).sum().item())
        sq_err += e2
        sq_tot += t2
        per_layer_recon_err[k] = round(math.sqrt(e2) / max(math.sqrt(t2), 1e-8), 6)

    target_r = math.sqrt(z_cand.shape[-1])
    norms = z_cand.norm(dim=-1)
    shell_dev = (norms - target_r).abs()
    per_layer_shell_dev: dict[str, float] = {}
    for k, idxs in mapper.key_to_token_indices.items():
        per_layer_shell_dev[k] = round(float(shell_dev[idxs].mean().item()), 6)

    err_vals = list(per_layer_recon_err.values())
    max_k, max_v = max(per_layer_recon_err.items(), key=lambda kv: kv[1])
    med_v = float(np.median(err_vals)) if err_vals else 0.0

    return {
        "global_recon_rel_l2": round(math.sqrt(sq_err) / max(math.sqrt(sq_tot), 1e-8), 6),
        "global_recon_r2": round(1.0 - sq_err / max(sq_tot, 1e-8), 6),
        "mean_shell_dev": round(float(shell_dev.mean().item()), 6),
        "p99_shell_dev": round(float(torch.quantile(shell_dev, 0.99).item()), 6),
        "mean_token_norm": round(float(norms.mean().item()), 6),
        "std_token_norm": round(float(norms.std().item()), 6),
        "max_layer_recon_err": round(max_v, 6),
        "max_layer_recon_key": max_k,
        "peak_to_median_recon_err": round(max_v / max(med_v, 1e-8), 4),
        "per_layer_recon_err": per_layer_recon_err,
        "per_layer_shell_dev": per_layer_shell_dev,
    }


def evaluate_layer_localization(
    per_layer_scores: dict[str, float],
    gt_keys: list[str],
    weight_only: bool = True,
) -> dict[str, Any]:
    """Evaluate 'Git Blame' layer localization: Top-1, Top-3, MRR, and per-layer AUROC."""
    gt_set = set(gt_keys)
    filtered = [
        (k, v)
        for k, v in per_layer_scores.items()
        if (not weight_only) or (k in gt_set) or ("running_" not in k and "num_batches_tracked" not in k)
    ]
    ranked = sorted(filtered, key=lambda kv: kv[1], reverse=True)
    ranked_keys = [k for k, _ in ranked]

    top1 = 1.0 if (ranked_keys and ranked_keys[0] in gt_set) else 0.0
    top3 = 1.0 if any(k in gt_set for k in ranked_keys[:3]) else 0.0
    best_rank = None
    for idx, k in enumerate(ranked_keys, start=1):
        if k in gt_set:
            best_rank = idx
            break
    mrr = 1.0 / best_rank if best_rank is not None else 0.0
    scores = [v for _, v in filtered]
    labels = [1 if k in gt_set else 0 for k, _ in filtered]
    auroc = _safe_auroc(scores, labels)
    return {
        "top1": top1,
        "top3": top3,
        "best_rank": best_rank,
        "mrr": round(mrr, 4),
        "auroc": auroc,
        "top3_predicted": ranked_keys[:3],
    }


# ---------------------------------------------------------------------------
# 50,000-model Hugging Face Population Forensics (`weightspacelabs/theta-embeddings`)
# ---------------------------------------------------------------------------

class PopulationForensicsIndex:
    """Fast 50,000-model Hugging Face population geometry index for Theta embeddings."""

    def __init__(self, parquet_path: str) -> None:
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path)
        col = table.column("latent").combine_chunks()
        latents = col.values.to_numpy().reshape(len(table), -1).astype(np.float32)
        self.raw_latents = torch.from_numpy(latents)  # (50000, 128)
        self.unit_latents = F.normalize(self.raw_latents, dim=-1)
        self.domains = table.column("domain").to_pylist()
        self.model_types = [t or "unknown" for t in table.column("model_type").to_pylist()]

        # Precompute global + vision-domain Gaussian statistics for Mahalanobis distance
        self.global_mean, self.global_prec = self._fit_mahalanobis(self.raw_latents)
        vis_idx = [i for i, d in enumerate(self.domains) if d == "vision"]
        self.vis_mask = torch.tensor(vis_idx, dtype=torch.long)
        self.vis_unit = self.unit_latents[self.vis_mask]
        self.vis_mean, self.vis_prec = self._fit_mahalanobis(self.raw_latents[self.vis_mask])

    @staticmethod
    def _fit_mahalanobis(x: torch.Tensor, ridge: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
        mu = x.mean(dim=0)
        xc = x - mu
        cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
        cov = cov + ridge * torch.eye(cov.shape[0], dtype=cov.dtype)
        prec = torch.linalg.inv(cov)
        return mu, prec

    def score_query(self, pooled_latent: torch.Tensor) -> dict[str, Any]:
        """Compute 1-NN/25-NN cosine distances, Mahalanobis distance, and neighbor domains."""
        q = pooled_latent.detach().float().cpu()
        qu = F.normalize(q, dim=0)

        sims_all = self.unit_latents @ qu
        top25_vals, top25_idx = torch.topk(sims_all, k=25)
        nn1_cos_dist = float(1.0 - top25_vals[0].item())
        nn25_cos_dist = float(1.0 - top25_vals.mean().item())

        top25_domains = [self.domains[int(i)] for i in top25_idx.tolist()]
        top25_types = [self.model_types[int(i)] for i in top25_idx.tolist()]
        vis_frac = sum(1 for d in top25_domains if d == "vision") / 25.0

        sims_vis = self.vis_unit @ qu
        vis_top25 = torch.topk(sims_vis, k=25).values
        vis_nn25_cos_dist = float(1.0 - vis_top25.mean().item())

        dg = q - self.global_mean
        mahal_global = math.sqrt(max(float((dg @ self.global_prec @ dg).item()), 0.0))
        dv = q - self.vis_mean
        mahal_vision = math.sqrt(max(float((dv @ self.vis_prec @ dv).item()), 0.0))

        return {
            "pop_nn1_cos_dist": round(nn1_cos_dist, 6),
            "pop_nn25_cos_dist": round(nn25_cos_dist, 6),
            "vis_nn25_cos_dist": round(vis_nn25_cos_dist, 6),
            "mahal_global": round(mahal_global, 4),
            "mahal_vision": round(mahal_vision, 4),
            "top25_vision_frac": round(vis_frac, 4),
            "top5_domains": top25_domains[:5],
            "top5_types": top25_types[:5],
        }


# ---------------------------------------------------------------------------
# Alignment helper for obfuscated (permuted) forensic diffs
# ---------------------------------------------------------------------------

def align_candidate_to_base(
    task: str,
    base_sd: dict[str, torch.Tensor],
    cand_sd: dict[str, torch.Tensor],
    max_iter: int = 30,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Align a potentially permuted candidate checkpoint back to `base_sd` via Git Re-Basin."""
    specs = get_perm_specs(task)
    aligned_sd, _perms, info = git_rebasin_weight_matching(base_sd, cand_sd, specs, max_iter=max_iter)
    return aligned_sd, info

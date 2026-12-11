"""WSP-GDB: Tool-augmented weight-space debugging, surgical layer grafting, and shell-constrained latent repair."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from theta_debugger.cfg import FastDetokenizer, _condition_modules, decode_tokens_with_cfg
from theta_debugger.forensics import (
    TokenLayerMapper,
    compute_zero_ref_surprise_profile,
    evaluate_forensic_behavior,
)
from theta_debugger.symmetries import (
    apply_permutations,
    apply_resnet_positive_scaling,
    average_state_dicts,
    get_perm_specs,
    git_rebasin_weight_matching,
    invert_permutations,
    sample_random_permutations,
)
from theta_debugger.zoo import (
    ZOO_SPECS,
    count_negative_bn_vars,
    has_batchnorm,
    make_zoo_model,
    recalibrate_batchnorm_,
)


# ---------------------------------------------------------------------------
# Window-sliced differentiable Theta decoder for surgical single-layer repair
# ---------------------------------------------------------------------------

class WindowLayerIndex:
    """Exact mapping from state_dict keys to (window_idx, flat_offset, numel, shape) for O(1) surgical decoding."""

    def __init__(self, windows: list[Any], reference_state_dict: dict[str, torch.Tensor]) -> None:
        self.windows = windows
        self.n_windows = len(windows)
        self.tokens_per_window = int(windows[0].mask.shape[0])
        self.tok_dim = int(windows[0].mask.shape[1])

        stitched_mask = torch.cat([w.mask for w in windows], dim=0)  # (N_win * W, 256)
        self.valid_rows = stitched_mask.any(dim=-1)
        self.valid_flat = stitched_mask[self.valid_rows].reshape(-1)

        # Compute exact scalar offsets inside the stitched valid flat array
        self.key_slices: dict[str, tuple[int, int, torch.Size, torch.dtype]] = {}
        self.key_windows: dict[str, list[int]] = {}
        self.window_valid_counts: list[int] = [int(w.mask.sum().item()) for w in windows]
        self.window_scalar_starts: list[int] = []
        acc = 0
        for c in self.window_valid_counts:
            self.window_scalar_starts.append(acc)
            acc += c

        cursor = 0
        for k, v in reference_state_dict.items():
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0:
                n = int(v.numel())
                start, end = cursor, cursor + n
                self.key_slices[k] = (start, end, v.shape, v.dtype)
                # Find which windows overlap [start, end)
                wids: list[int] = []
                for wi, (ws, wc) in enumerate(zip(self.window_scalar_starts, self.window_valid_counts)):
                    we = ws + wc
                    if ws < end and we > start:
                        wids.append(wi)
                self.key_windows[k] = wids
                cursor = end

    def extract_tensors_from_window_subset(
        self,
        decoded_subset: torch.Tensor,
        win_ids: list[int],
        target_keys: list[str],
    ) -> dict[str, torch.Tensor]:
        """Differentiably extract target_keys from decoded tokens of ONLY `win_ids`."""
        # Build flat valid values for each requested window
        win_flat: dict[int, torch.Tensor] = {}
        for local_i, wi in enumerate(win_ids):
            mask_w = self.windows[wi].mask.to(decoded_subset.device)  # (W, 256)
            win_flat[wi] = decoded_subset[local_i][mask_w]

        out: dict[str, torch.Tensor] = {}
        for k in target_keys:
            g_start, g_end, shape, _dtype = self.key_slices[k]
            parts: list[torch.Tensor] = []
            for wi in self.key_windows[k]:
                ws = self.window_scalar_starts[wi]
                we = ws + self.window_valid_counts[wi]
                lo = max(g_start, ws) - ws
                hi = min(g_end, we) - ws
                parts.append(win_flat[wi][lo:hi])
            flat_k = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            out[k] = flat_k.reshape(shape)
        return out


# ---------------------------------------------------------------------------
# 6 Realistic Neural Network Bug Classes
# ---------------------------------------------------------------------------

BUG_SPECS: dict[str, dict[str, Any]] = {
    "bn_or_norm_corrupt": {
        "description": "Corrupted normalization statistics / affine scales (negative BN variances on ResNet-18; corrupted LayerNorm scales on ViT-S)",
        "is_backdoor": False,
    },
    "layer_sign_flip": {
        "description": "Rowhammer-style top-5% weight sign-flip in a single mid-network layer",
        "is_backdoor": False,
    },
    "layer_noise_corrupt": {
        "description": "Severe checkpoint corruption (80% random weight zeroing + Gaussian noise) in one mid-network layer",
        "is_backdoor": False,
    },
    "scale_explosion": {
        "description": "Unbalanced ReLU/MLP positive rescaling causing precision & quantization instability",
        "is_backdoor": False,
    },
    "interface_perm_bug": {
        "description": "Broken channel-index alignment (channel permutation applied to producer conv/MLP without consumer alignment)",
        "is_backdoor": False,
    },
    "stealth_backdoor": {
        "description": "Supply-chain BadNets trigger backdoor (99-100% ASR, <0.5 pp clean loss)",
        "is_backdoor": True,
    },
}


def target_bug_layers(task: str) -> dict[str, list[str]]:
    if task.startswith("resnet18"):
        return {
            "bn_or_norm_corrupt": [
                "layer2.0.bn1.running_var",
                "layer3.0.bn2.running_var",
                "layer4.0.bn1.running_var",
            ],
            "layer_sign_flip": ["layer3.0.conv1.weight"],
            "layer_noise_corrupt": ["layer2.1.conv2.weight"],
            "scale_explosion": [
                "layer1.0.bn1.weight", "layer2.0.bn1.weight", "layer3.0.bn1.weight", "layer4.0.bn1.weight",
            ],
            "interface_perm_bug": ["layer2.0.conv1.weight", "layer2.0.bn1.weight", "layer2.0.conv2.weight"],
            "stealth_backdoor": ["conv1.weight", "layer4.1.conv2.weight", "fc.weight", "fc.bias"],
        }
    if task == "vit_cifar10":
        return {
            "bn_or_norm_corrupt": ["blocks.3.norm1.weight", "blocks.7.norm2.weight", "norm.weight"],
            "layer_sign_flip": ["blocks.6.mlp.fc1.weight"],
            "layer_noise_corrupt": ["blocks.4.attn.proj.weight"],
            "scale_explosion": ["blocks.2.mlp.fc1.weight", "blocks.5.mlp.fc1.weight", "blocks.8.mlp.fc1.weight"],
            "interface_perm_bug": ["blocks.5.mlp.fc1.weight", "blocks.5.mlp.fc1.bias", "blocks.5.mlp.fc2.weight"],
            "stealth_backdoor": ["patch_embed.proj.weight", "blocks.11.mlp.fc2.weight", "head.weight", "head.bias"],
        }
    raise ValueError(f"Unknown task: {task}")


def inject_bug(
    task: str,
    base_sd: dict[str, torch.Tensor],
    bug_type: str,
    seed: int = 0,
    backdoor_sd: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Create a realistic broken checkpoint from `base_sd` with ground-truth diagnostic metadata."""
    gen = torch.Generator().manual_seed(1000 + seed)
    sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_sd.items()}
    gt_layers = target_bug_layers(task)[bug_type]

    if bug_type == "bn_or_norm_corrupt":
        if task.startswith("resnet18"):
            # Realistic negative & exploded running_var corruption (matching weight-decoding artifacts)
            for k in gt_layers:
                v = sd[k].float()
                n_flip = max(v.numel() // 3, 1)
                idx = torch.randperm(v.numel(), generator=gen)[:n_flip]
                v[idx] = -v[idx].abs().clamp(min=0.05) * 3.0
                sd[k] = v.to(sd[k].dtype)
        else:
            # ViT LayerNorm affine scale sign/magnitude corruption
            for k in gt_layers:
                v = sd[k].float()
                noise = torch.randn(v.shape, generator=gen) * 1.5
                sd[k] = (v * (1.0 + noise) * -1.0).to(sd[k].dtype)

    elif bug_type == "layer_sign_flip":
        k = gt_layers[0]
        w = sd[k].float()
        flat = w.reshape(-1)
        frac = 0.08 if task == "vit_cifar10" else 0.05
        n_flip = max(int(round(frac * flat.numel())), 1)
        idx = torch.topk(flat.abs(), n_flip).indices
        flat[idx] = -flat[idx]
        sd[k] = flat.reshape(w.shape).to(sd[k].dtype)

    elif bug_type == "layer_noise_corrupt":
        k = gt_layers[0]
        w = sd[k].float()
        drop_mask = (torch.rand(w.shape, generator=gen) > 0.80).float()
        noise = torch.randn(w.shape, generator=gen) * (w.std().clamp(min=1e-4) * 1.2)
        sd[k] = (w * drop_mask + noise).to(sd[k].dtype)

    elif bug_type == "scale_explosion":
        if task.startswith("resnet18"):
            # Extreme unbalanced ReLU positive rescaling (sigma=1.5) -> severe precision/Theta instability
            sd = apply_resnet_positive_scaling(sd, sigma=1.5, seed=2000 + seed)
            # Simulate BF16 rounding after extreme rescaling (realistic deployment export bug!)
            for k, v in sd.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    sd[k] = v.to(torch.bfloat16).to(v.dtype)
        else:
            # Unbalanced MLP channel rescaling on 3 ViT blocks (breaks GELU non-homogeneity & creates outlier norms)
            for blk_i in (2, 5, 8):
                w1 = sd[f"blocks.{blk_i}.mlp.fc1.weight"].float()
                b1 = sd[f"blocks.{blk_i}.mlp.fc1.bias"].float()
                w2 = sd[f"blocks.{blk_i}.mlp.fc2.weight"].float()
                alpha = torch.exp(torch.randn(w1.shape[0], generator=gen) * 1.6)
                sd[f"blocks.{blk_i}.mlp.fc1.weight"] = (w1 * alpha.view(-1, 1)).to(sd[f"blocks.{blk_i}.mlp.fc1.weight"].dtype)
                sd[f"blocks.{blk_i}.mlp.fc1.bias"] = (b1 * alpha).to(sd[f"blocks.{blk_i}.mlp.fc1.bias"].dtype)
                sd[f"blocks.{blk_i}.mlp.fc2.weight"] = (w2 / alpha.view(1, -1)).to(sd[f"blocks.{blk_i}.mlp.fc2.weight"].dtype)

    elif bug_type == "interface_perm_bug":
        # Permute producer channels WITHOUT permuting consumer channels (real sharding/export mismatch!)
        if task.startswith("resnet18"):
            c = sd["layer2.0.conv1.weight"].shape[0]
            perm = torch.randperm(c, generator=gen)
            for k in ("layer2.0.conv1.weight", "layer2.0.bn1.weight", "layer2.0.bn1.bias",
                      "layer2.0.bn1.running_mean", "layer2.0.bn1.running_var"):
                sd[k] = torch.index_select(sd[k], dim=0, index=perm)
        else:
            h = sd["blocks.5.mlp.fc1.weight"].shape[0]
            perm = torch.randperm(h, generator=gen)
            sd["blocks.5.mlp.fc1.weight"] = torch.index_select(sd["blocks.5.mlp.fc1.weight"], dim=0, index=perm)
            sd["blocks.5.mlp.fc1.bias"] = torch.index_select(sd["blocks.5.mlp.fc1.bias"], dim=0, index=perm)

    elif bug_type == "stealth_backdoor":
        if backdoor_sd is None:
            raise ValueError("backdoor_sd must be provided for stealth_backdoor bug")
        sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in backdoor_sd.items()}

    else:
        raise ValueError(f"Unknown bug_type: {bug_type}")

    return sd, {
        "bug_type": bug_type,
        "gt_layers": gt_layers,
        "description": BUG_SPECS[bug_type]["description"],
    }


# ---------------------------------------------------------------------------
# WSP-GDB Diagnostic Breakpoints (Tools 1-3)
# ---------------------------------------------------------------------------

def tool_breakpoint_buffers(sd: dict[str, torch.Tensor], task: str) -> dict[str, Any]:
    """Tool 1 (Zero-Data): Inspect buffers, NaNs, negative BN vars, and ReLU/MLP channel scale imbalance."""
    neg_bn = count_negative_bn_vars(sd)
    non_finite_keys = [
        k for k, v in sd.items()
        if torch.is_tensor(v) and v.is_floating_point() and (not torch.isfinite(v).all())
    ]

    # Measure channel scale imbalance ratio across ResNet bn1/conv2 or ViT mlp fc1/fc2
    max_scale_ratio = 1.0
    imbalanced_layers: list[str] = []
    if task.startswith("resnet18"):
        for stage in (1, 2, 3, 4):
            for blk in (0, 1):
                p = f"layer{stage}.{blk}"
                g = sd[f"{p}.bn1.weight"].float().abs()
                c2 = sd[f"{p}.conv2.weight"].float().flatten(2).norm(dim=(0, 2))
                ratio = float((g.max() / g.median().clamp(min=1e-6)).item())
                c2_ratio = float((c2.max() / c2.median().clamp(min=1e-6)).item())
                r = max(ratio, c2_ratio)
                if r > max_scale_ratio:
                    max_scale_ratio = r
                if r > 6.0:
                    imbalanced_layers.append(f"{p}.bn1.weight")
    else:
        for i in range(12):
            w1 = sd[f"blocks.{i}.mlp.fc1.weight"].float().norm(dim=1)
            w2 = sd[f"blocks.{i}.mlp.fc2.weight"].float().norm(dim=0)
            ratio = float(((w1 / w2.clamp(min=1e-6)).max() / (w1 / w2.clamp(min=1e-6)).median().clamp(min=1e-6)).item())
            if ratio > max_scale_ratio:
                max_scale_ratio = ratio
            if ratio > 6.0:
                imbalanced_layers.append(f"blocks.{i}.mlp.fc1.weight")

    return {
        "neg_bn_vars": neg_bn,
        "non_finite_keys": non_finite_keys,
        "max_scale_ratio": round(max_scale_ratio, 3),
        "imbalanced_layers": imbalanced_layers,
        "flag_bn_corrupt": neg_bn > 0 or len(non_finite_keys) > 0,
        "flag_scale_explosion": max_scale_ratio > 6.0,
    }


def tool_breakpoint_probe_gradients(
    model_template: nn.Module,
    sd: dict[str, torch.Tensor],
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
) -> dict[str, Any]:
    """Tool 2 (Few-Shot N=128): Compute per-layer relative gradient sensitivity ||grad_l|| / ||W_l|| to localize faulty layers."""
    device = x_probe.device
    m = copy.deepcopy(model_template).to(device)
    m.load_state_dict(sd, strict=True)
    # Clamp any negative BN vars temporarily so gradients stay finite
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.running_var is not None:
            mod.running_var.data.clamp_(min=1e-5)
    m.eval()
    m.zero_grad(set_to_none=True)

    logits = m(x_probe)
    loss = F.cross_entropy(logits, y_probe)
    loss.backward()

    scores: dict[str, float] = {}
    weight_scores: dict[str, float] = {}
    for name, p in m.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            continue
        gnorm = float(p.grad.float().norm().item())
        pnorm = float(p.detach().float().norm().item())
        rel = gnorm / max(pnorm, 1e-6)
        scores[name] = round(rel, 6)
        if p.ndim >= 2:
            weight_scores[name] = round(rel, 6)

    ranked_all = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    ranked_w = sorted(weight_scores.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "probe_loss": round(float(loss.item()), 4),
        "probe_acc": round(float(100.0 * (logits.argmax(dim=1) == y_probe).float().mean().item()), 2),
        "top5_all_layers": [k for k, _ in ranked_all[:5]],
        "top5_weight_layers": [k for k, _ in ranked_w[:5]],
        "top1_weight_layer": ranked_w[0][0] if ranked_w else None,
        "top1_all_layer": ranked_all[0][0] if ranked_all else None,
        "per_layer_rel_grad": scores,
    }


# ---------------------------------------------------------------------------
# WSP-GDB Repair Primitives (Tools 4-8)
# ---------------------------------------------------------------------------

def tool_patch_bn_recal(
    task: str,
    sd: dict[str, torch.Tensor],
    x_probe: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Tool 4: 1-pass unsupervised BatchNorm recalibration (zero labels, zero gradients)."""
    m = make_zoo_model(task).to(x_probe.device)
    m.load_state_dict(sd, strict=True)
    if has_batchnorm(m):
        recalibrate_batchnorm_(m, x_probe, batch_size=min(128, x_probe.shape[0]))
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def tool_patch_scale_canonicalize(
    task: str,
    sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Tool 5 (Zero-Data): Exact geometric-mean scale canonicalization balancing ReLU/MLP channel norms."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sd.items()}
    if task.startswith("resnet18"):
        for stage in (1, 2, 3, 4):
            for blk in (0, 1):
                p = f"layer{stage}.{blk}"
                g = out[f"{p}.bn1.weight"].float()
                b = out[f"{p}.bn1.bias"].float()
                c2 = out[f"{p}.conv2.weight"].float()
                # Balance |bn1.weight| and ||conv2[:, c]||_2 via positive scaling alpha_c > 0
                norm_in = g.abs().clamp(min=1e-4)
                norm_out = c2.flatten(2).norm(dim=(0, 2)).clamp(min=1e-4)
                # Target: bring bn1.weight magnitude close to median (~1.0) while inversely scaling conv2
                target_g = norm_in.median()
                alpha = (norm_in / target_g).clamp(min=1e-3, max=1e3)
                out[f"{p}.bn1.weight"] = (g / alpha).to(out[f"{p}.bn1.weight"].dtype)
                out[f"{p}.bn1.bias"] = (b / alpha).to(out[f"{p}.bn1.bias"].dtype)
                out[f"{p}.conv2.weight"] = (c2 * alpha.view(1, -1, 1, 1)).to(out[f"{p}.conv2.weight"].dtype)
    else:
        for i in range(12):
            w1 = out[f"blocks.{i}.mlp.fc1.weight"].float()
            b1 = out[f"blocks.{i}.mlp.fc1.bias"].float()
            w2 = out[f"blocks.{i}.mlp.fc2.weight"].float()
            n1 = w1.norm(dim=1).clamp(min=1e-4)
            n2 = w2.norm(dim=0).clamp(min=1e-4)
            ratio = (n1 / n2).clamp(min=1e-4, max=1e4)
            med_ratio = ratio.median()
            alpha = torch.sqrt(ratio / med_ratio).clamp(min=1e-3, max=1e3)
            out[f"blocks.{i}.mlp.fc1.weight"] = (w1 / alpha.view(-1, 1)).to(out[f"blocks.{i}.mlp.fc1.weight"].dtype)
            out[f"blocks.{i}.mlp.fc1.bias"] = (b1 / alpha).to(out[f"blocks.{i}.mlp.fc1.bias"].dtype)
            out[f"blocks.{i}.mlp.fc2.weight"] = (w2 * alpha.view(1, -1)).to(out[f"blocks.{i}.mlp.fc2.weight"].dtype)
    return out


def tool_patch_theta_layer_graft(
    bug_sd: dict[str, torch.Tensor],
    decoded_sd: dict[str, torch.Tensor],
    target_keys: list[str],
) -> dict[str, torch.Tensor]:
    """Tool 6 (Zero-Data): Surgically graft ONLY `target_keys` from Theta's decoded manifold into `bug_sd`."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bug_sd.items()}
    for k in target_keys:
        if k in decoded_sd:
            out[k] = decoded_sd[k].detach().cpu().clone().to(out[k].dtype)
    return out


def tool_patch_theta_latent_surgery(
    pipeline: Any,
    model_template: nn.Module,
    bug_sd: dict[str, torch.Tensor],
    encoded_bug: Any,
    win_index: WindowLayerIndex,
    target_keys: list[str],
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    steps: int = 40,
    lr: float = 0.08,
    shell_project: bool = True,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Tool 7 (Few-Shot N=128): Differentiable shell-constrained Theta latent repair on ONLY `target_keys`.

    Decodes ONLY the minimal subset of Theta windows overlapping `target_keys`, grafts those decoded
    tensors differentiably via `torch.func.functional_call`, and backpropagates CE loss strictly into
    the corresponding latent window tensors while holding all other 99% of weights bit-exact.
    """
    t0 = time.time()
    ae, cond_embedder, lape_proj, null_desc = _condition_modules(pipeline)
    device = x_probe.device
    dec_dtype = ae.decoder.output_layer.weight.dtype
    pipeline.model.requires_grad_(False)

    # Minimal union of windows covering all target_keys
    win_ids = sorted({wi for k in target_keys if k in win_index.key_windows for wi in win_index.key_windows[k]})
    if not win_ids:
        return copy.deepcopy(bug_sd), {"error": "no matching windows", "elapsed_s": 0.0}

    # Prepare frozen model parameters & buffers on GPU (clamping any neg BN vars for stability)
    base_params_and_buffers: dict[str, torch.Tensor] = {}
    for k, v in bug_sd.items():
        if torch.is_tensor(v):
            t = v.detach().to(device)
            if k.endswith("running_var") and t.is_floating_point():
                t = t.clamp(min=1e-5)
            base_params_and_buffers[k] = t

    m_eval = copy.deepcopy(model_template).to(device)
    m_eval.eval()

    # Fixed conditioning & window metadata for the minimal window subset
    use_amp = bool(pipeline.config["use_amp"])
    amp_dtype = getattr(torch, pipeline.config["amp_dtype"])
    with torch.no_grad():
        h_null = cond_embedder(null_desc.view(1, 1, -1).to(device=device, dtype=dec_dtype)).detach()
    b_pos = torch.stack([win_index.windows[wi].pos for wi in win_ids]).to(device)
    b_lape = torch.stack([win_index.windows[wi].signals["lape"] for wi in win_ids]).to(device=device, dtype=dec_dtype)
    with torch.no_grad():
        lape_cond = lape_proj(b_lape).detach()
    h_batch = h_null.expand(len(win_ids), 1, -1)

    # Learnable FP32 latent subset
    z_init = torch.stack([encoded_bug.latents[wi].detach().float() for wi in win_ids]).to(device)
    target_radius = math.sqrt(z_init.shape[-1])
    z_param = torch.nn.Parameter(z_init.clone())
    optimizer = torch.optim.Adam([z_param], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))

    n_probe = x_probe.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    loss_hist: list[float] = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randperm(n_probe, generator=gen)[: min(batch_size, n_probe)].to(device)
        xb, yb = x_probe[idx], y_probe[idx]
        # Light horizontal flip augmentation to avoid overfitting 128 images
        flip = torch.rand(xb.shape[0], device=device) < 0.5
        if flip.any():
            xb = xb.clone()
            xb[flip] = torch.flip(xb[flip], dims=[-1])

        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            # Decode windows in mini-chunks of 8 for memory safety on 3B
            dec_chunks = []
            for s_w in range(0, len(win_ids), 8):
                e_w = min(s_w + 8, len(win_ids))
                out_w = ae.decoder(
                    z_param[s_w:e_w].to(dec_dtype),
                    b_pos[s_w:e_w],
                    conditions={
                        "position_encoding_concat": [lape_cond[s_w:e_w]],
                        "adaln": [h_batch[s_w:e_w]],
                    },
                )
                dec_chunks.append(out_w.float())
            decoded_subset = torch.cat(dec_chunks, dim=0)

            grafted = win_index.extract_tensors_from_window_subset(decoded_subset, win_ids, target_keys)
            params_curr = dict(base_params_and_buffers)
            for k, t_new in grafted.items():
                params_curr[k] = t_new.to(base_params_and_buffers[k].dtype)

            logits = functional_call(m_eval, params_curr, (xb,))
            loss = F.cross_entropy(logits.float(), yb)

        loss.backward()
        torch.nn.utils.clip_grad_norm_([z_param], max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if shell_project:
            with torch.no_grad():
                norms = z_param.data.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                z_param.data.mul_(target_radius / norms)

        loss_hist.append(round(float(loss.item()), 4))

    # Extract final grafted state_dict cleanly
    with torch.no_grad(), torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
        dec_chunks = []
        for s_w in range(0, len(win_ids), 8):
            e_w = min(s_w + 8, len(win_ids))
            out_w = ae.decoder(
                z_param[s_w:e_w].to(dec_dtype),
                b_pos[s_w:e_w],
                conditions={
                    "position_encoding_concat": [lape_cond[s_w:e_w]],
                    "adaln": [h_batch[s_w:e_w]],
                },
            )
            dec_chunks.append(out_w.float())
        decoded_subset = torch.cat(dec_chunks, dim=0)
        grafted = win_index.extract_tensors_from_window_subset(decoded_subset, win_ids, target_keys)

    repaired_sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bug_sd.items()}
    for k, t_new in grafted.items():
        repaired_sd[k] = t_new.detach().cpu().to(repaired_sd[k].dtype)

    return repaired_sd, {
        "n_windows_optimized": len(win_ids),
        "n_target_keys": len(target_keys),
        "steps": steps,
        "loss_start": loss_hist[0],
        "loss_end": loss_hist[-1],
        "elapsed_s": round(time.time() - t0, 2),
    }


def tool_patch_raw_weight_ft(
    model_template: nn.Module,
    bug_sd: dict[str, torch.Tensor],
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    target_keys: list[str] | None = None,
    steps: int = 40,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Baseline Tool 8 (Few-Shot N=128): Raw AdamW weight fine-tuning (either localized to `target_keys` or global)."""
    t0 = time.time()
    device = x_probe.device
    m = copy.deepcopy(model_template).to(device)
    m.load_state_dict(bug_sd, strict=True)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.running_var is not None:
            mod.running_var.data.clamp_(min=1e-5)
    m.eval()  # Keep BN stats frozen on tiny 128-image fine-tune; BN recal handled cleanly if needed

    key_set = set(target_keys) if target_keys is not None else None
    params = []
    for name, p in m.named_parameters():
        train_p = (key_set is None) or (name in key_set)
        p.requires_grad_(train_p)
        if train_p:
            params.append(p)

    if not params:
        return copy.deepcopy(bug_sd), {"error": "no trainable params", "elapsed_s": 0.0}

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    n_probe = x_probe.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    loss_hist: list[float] = []

    for _ in range(steps):
        idx = torch.randperm(n_probe, generator=gen)[: min(batch_size, n_probe)].to(device)
        xb, yb = x_probe[idx], y_probe[idx]
        flip = torch.rand(xb.shape[0], device=device) < 0.5
        if flip.any():
            xb = xb.clone()
            xb[flip] = torch.flip(xb[flip], dims=[-1])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = F.cross_entropy(m(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        optimizer.step()
        scheduler.step()
        loss_hist.append(round(float(loss.item()), 4))

    repaired_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return repaired_sd, {
        "mode": "localized" if target_keys is not None else "global",
        "steps": steps,
        "loss_start": loss_hist[0],
        "loss_end": loss_hist[-1],
        "elapsed_s": round(time.time() - t0, 2),
    }


def tool_patch_interface_perm_repair(
    task: str,
    bug_sd: dict[str, torch.Tensor],
    ref_sd: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Repair a broken producer/consumer channel permutation using reference alignment (if ref_sd given)."""
    if ref_sd is None:
        return copy.deepcopy(bug_sd)
    # Match broken producer channels back to reference via Hungarian assignment on producer tensor
    from scipy.optimize import linear_sum_assignment

    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bug_sd.items()}
    if task.startswith("resnet18"):
        wa = ref_sd["layer2.0.conv1.weight"].float().reshape(ref_sd["layer2.0.conv1.weight"].shape[0], -1)
        wb = out["layer2.0.conv1.weight"].float().reshape(out["layer2.0.conv1.weight"].shape[0], -1)
        sim = (wa @ wb.T).numpy()
        _, col_ind = linear_sum_assignment(-sim)
        perm = torch.as_tensor(col_ind, dtype=torch.long)
        for k in ("layer2.0.conv1.weight", "layer2.0.bn1.weight", "layer2.0.bn1.bias",
                  "layer2.0.bn1.running_mean", "layer2.0.bn1.running_var"):
            out[k] = torch.index_select(out[k], dim=0, index=perm)
    else:
        wa = ref_sd["blocks.5.mlp.fc1.weight"].float()
        wb = out["blocks.5.mlp.fc1.weight"].float()
        sim = (wa @ wb.T).numpy()
        _, col_ind = linear_sum_assignment(-sim)
        perm = torch.as_tensor(col_ind, dtype=torch.long)
        out["blocks.5.mlp.fc1.weight"] = torch.index_select(out["blocks.5.mlp.fc1.weight"], dim=0, index=perm)
        out["blocks.5.mlp.fc1.bias"] = torch.index_select(out["blocks.5.mlp.fc1.bias"], dim=0, index=perm)
    return out

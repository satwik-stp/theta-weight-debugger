"""Exact function-preserving symmetries, Git Re-Basin weight matching, and hyperspherical latent merging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


@dataclass(frozen=True)
class PermSpec:
    """A permutation group coupling tensor axes that must be permuted jointly.

    `axes` maps `state_dict_key -> list[axis_idx]` (e.g. axis 0 = output channels, axis 1 = input channels).
    For ViT attention heads, `block_size > 1` permutes contiguous blocks of `block_size` features
    (or strided Q/K/V chunks when `qkv_split=True`).
    """

    name: str
    size: int
    axes: dict[str, list[int]]
    is_residual_stream: bool = False
    is_attn_heads: bool = False
    head_dim: int = 1


def resnet18_perm_specs() -> list[PermSpec]:
    """Return all 12 exact channel permutation groups of CIFAR ResNet-18 (8 block-internal + 4 residual streams)."""
    specs: list[PermSpec] = []

    # 8 independent block-internal permutations (conv1 out + bn1 + conv2 in)
    stage_widths = [(1, 64), (2, 128), (3, 256), (4, 512)]
    for stage, width in stage_widths:
        for blk in (0, 1):
            p = f"layer{stage}.{blk}"
            specs.append(
                PermSpec(
                    name=f"{p}.inner",
                    size=width,
                    axes={
                        f"{p}.conv1.weight": [0],
                        f"{p}.bn1.weight": [0],
                        f"{p}.bn1.bias": [0],
                        f"{p}.bn1.running_mean": [0],
                        f"{p}.bn1.running_var": [0],
                        f"{p}.conv2.weight": [1],
                    },
                    is_residual_stream=False,
                )
            )

    # 4 residual-stream permutation groups
    specs.append(
        PermSpec(
            name="stream_0_64",
            size=64,
            axes={
                "conv1.weight": [0],
                "bn1.weight": [0],
                "bn1.bias": [0],
                "bn1.running_mean": [0],
                "bn1.running_var": [0],
                "layer1.0.conv1.weight": [1],
                "layer1.0.conv2.weight": [0],
                "layer1.0.bn2.weight": [0],
                "layer1.0.bn2.bias": [0],
                "layer1.0.bn2.running_mean": [0],
                "layer1.0.bn2.running_var": [0],
                "layer1.1.conv1.weight": [1],
                "layer1.1.conv2.weight": [0],
                "layer1.1.bn2.weight": [0],
                "layer1.1.bn2.bias": [0],
                "layer1.1.bn2.running_mean": [0],
                "layer1.1.bn2.running_var": [0],
                "layer2.0.conv1.weight": [1],
                "layer2.0.downsample.0.weight": [1],
            },
            is_residual_stream=True,
        )
    )
    for stage, next_stage, width in [(2, 3, 128), (3, 4, 256), (4, None, 512)]:
        axes: dict[str, list[int]] = {
            f"layer{stage}.0.conv2.weight": [0],
            f"layer{stage}.0.bn2.weight": [0],
            f"layer{stage}.0.bn2.bias": [0],
            f"layer{stage}.0.bn2.running_mean": [0],
            f"layer{stage}.0.bn2.running_var": [0],
            f"layer{stage}.0.downsample.0.weight": [0],
            f"layer{stage}.0.downsample.1.weight": [0],
            f"layer{stage}.0.downsample.1.bias": [0],
            f"layer{stage}.0.downsample.1.running_mean": [0],
            f"layer{stage}.0.downsample.1.running_var": [0],
            f"layer{stage}.1.conv1.weight": [1],
            f"layer{stage}.1.conv2.weight": [0],
            f"layer{stage}.1.bn2.weight": [0],
            f"layer{stage}.1.bn2.bias": [0],
            f"layer{stage}.1.bn2.running_mean": [0],
            f"layer{stage}.1.bn2.running_var": [0],
        }
        if next_stage is not None:
            axes[f"layer{next_stage}.0.conv1.weight"] = [1]
            axes[f"layer{next_stage}.0.downsample.0.weight"] = [1]
        else:
            axes["fc.weight"] = [1]
        specs.append(
            PermSpec(
                name=f"stream_{stage - 1}_{width}",
                size=width,
                axes=axes,
                is_residual_stream=True,
            )
        )
    return specs


def vit_small_perm_specs(num_layers: int = 12, d_model: int = 384, mlp_dim: int = 1536, num_heads: int = 6) -> list[PermSpec]:
    """Return exact permutation groups of timm ViT-Small (12 MLP + 12 Attention Head + 1 Residual Stream)."""
    specs: list[PermSpec] = []
    head_dim = d_model // num_heads

    # 12 independent MLP hidden-neuron permutation groups
    for i in range(num_layers):
        specs.append(
            PermSpec(
                name=f"blocks.{i}.mlp",
                size=mlp_dim,
                axes={
                    f"blocks.{i}.mlp.fc1.weight": [0],
                    f"blocks.{i}.mlp.fc1.bias": [0],
                    f"blocks.{i}.mlp.fc2.weight": [1],
                },
                is_residual_stream=False,
            )
        )

    # 12 independent attention head permutation groups (6 heads x 64 dims)
    for i in range(num_layers):
        specs.append(
            PermSpec(
                name=f"blocks.{i}.attn_heads",
                size=num_heads,
                axes={
                    f"blocks.{i}.attn.qkv.weight": [0],
                    f"blocks.{i}.attn.qkv.bias": [0],
                    f"blocks.{i}.attn.proj.weight": [1],
                },
                is_residual_stream=False,
                is_attn_heads=True,
                head_dim=head_dim,
            )
        )

    # 1 global residual stream permutation group (note: LayerNorm is permutation-equivariant!)
    res_axes: dict[str, list[int]] = {
        "cls_token": [2],
        "pos_embed": [2],
        "patch_embed.proj.weight": [0],
        "patch_embed.proj.bias": [0],
        "norm.weight": [0],
        "norm.bias": [0],
        "head.weight": [1],
    }
    for i in range(num_layers):
        res_axes[f"blocks.{i}.norm1.weight"] = [0]
        res_axes[f"blocks.{i}.norm1.bias"] = [0]
        res_axes[f"blocks.{i}.attn.qkv.weight"] = [1]
        res_axes[f"blocks.{i}.attn.proj.weight"] = [0]
        res_axes[f"blocks.{i}.attn.proj.bias"] = [0]
        res_axes[f"blocks.{i}.norm2.weight"] = [0]
        res_axes[f"blocks.{i}.norm2.bias"] = [0]
        res_axes[f"blocks.{i}.mlp.fc1.weight"] = [1]
        res_axes[f"blocks.{i}.mlp.fc2.weight"] = [0]
        res_axes[f"blocks.{i}.mlp.fc2.bias"] = [0]
    specs.append(
        PermSpec(
            name="residual_stream",
            size=d_model,
            axes=res_axes,
            is_residual_stream=True,
        )
    )
    return specs


def get_perm_specs(task: str) -> list[PermSpec]:
    if task.startswith("resnet18"):
        return resnet18_perm_specs()
    if task == "vit_cifar10":
        return vit_small_perm_specs()
    raise ValueError(f"No permutation specs defined for task={task!r}")


def _expand_head_perm(perm: torch.Tensor, head_dim: int, repeat_qkv: bool = False) -> torch.Tensor:
    """Expand a head permutation of length H to feature indices of length H*head_dim (or 3*H*head_dim for QKV)."""
    base = (perm.unsqueeze(1) * head_dim + torch.arange(head_dim, dtype=torch.long).unsqueeze(0)).reshape(-1)
    if not repeat_qkv:
        return base
    d = perm.numel() * head_dim
    return torch.cat([base, base + d, base + 2 * d], dim=0)


def apply_permutations(
    state_dict: dict[str, torch.Tensor],
    specs: list[PermSpec],
    perms: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return a new state_dict with exact permutations applied to all coupled tensor axes."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in state_dict.items()}
    for spec in specs:
        if spec.name not in perms:
            continue
        p = perms[spec.name].long()
        for key, axes in spec.axes.items():
            if key not in out:
                continue
            t = out[key]
            for ax in axes:
                if spec.is_attn_heads:
                    is_qkv = key.endswith("qkv.weight") or key.endswith("qkv.bias")
                    idx = _expand_head_perm(p, spec.head_dim, repeat_qkv=(is_qkv and ax == 0))
                else:
                    idx = p
                t = torch.index_select(t, dim=ax, index=idx.to(t.device))
            out[key] = t
    return out


def sample_random_permutations(
    specs: list[PermSpec],
    fraction: float = 1.0,
    include_residual: bool = False,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Sample random permutations for a chosen fraction of groups."""
    gen = torch.Generator().manual_seed(seed)
    eligible = [s for s in specs if (include_residual or not s.is_residual_stream)]
    n_pick = int(round(len(eligible) * fraction))
    if fraction > 0 and n_pick == 0:
        n_pick = 1
    chosen = eligible[:n_pick]
    perms: dict[str, torch.Tensor] = {}
    for spec in chosen:
        perms[spec.name] = torch.randperm(spec.size, generator=gen)
    return perms


def apply_resnet_positive_scaling(
    state_dict: dict[str, torch.Tensor],
    sigma: float = 0.25,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Exact ReLU positive-scaling symmetry on all 8 ResNet-18 block-internal (bn1 -> ReLU -> conv2) pairs.

    Scales bn1.weight and bn1.bias by alpha_c > 0 and divides conv2.weight[:, c] by alpha_c.
    Because ReLU(alpha * u) == alpha * ReLU(u) for alpha > 0, the network function is bit-for-bit identical.
    """
    gen = torch.Generator().manual_seed(seed)
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in state_dict.items()}
    for stage, width in [(1, 64), (2, 128), (3, 256), (4, 512)]:
        for blk in (0, 1):
            p = f"layer{stage}.{blk}"
            alpha = torch.exp(torch.randn(width, generator=gen) * sigma)
            out[f"{p}.bn1.weight"] = out[f"{p}.bn1.weight"] * alpha
            out[f"{p}.bn1.bias"] = out[f"{p}.bn1.bias"] * alpha
            out[f"{p}.conv2.weight"] = out[f"{p}.conv2.weight"] / alpha.view(1, width, 1, 1)
    return out


def _group_similarity_matrix(
    sd_a: dict[str, torch.Tensor],
    sd_b_curr: dict[str, torch.Tensor],
    spec: PermSpec,
) -> np.ndarray:
    """Compute S[i, j] = sum of inner products if channel j of B is aligned to channel i of A."""
    n = spec.size
    sim = torch.zeros((n, n), dtype=torch.float64)
    for key, axes in spec.axes.items():
        if key not in sd_a or key not in sd_b_curr:
            continue
        wa = sd_a[key].detach().float()
        wb = sd_b_curr[key].detach().float()
        for ax in axes:
            if spec.is_attn_heads:
                is_qkv = key.endswith("qkv.weight") or key.endswith("qkv.bias")
                if is_qkv and ax == 0:
                    # Shape (3 * H * head_dim, ...) -> (3, H, head_dim, ...) -> (H, -1)
                    rest = wa.shape[1:]
                    fa = wa.reshape(3, n, spec.head_dim, *rest).movedim(1, 0).reshape(n, -1).double()
                    fb = wb.reshape(3, n, spec.head_dim, *rest).movedim(1, 0).reshape(n, -1).double()
                else:
                    # Move axis to 0, reshape (H, head_dim, ...) -> (H, -1)
                    fa = wa.movedim(ax, 0).reshape(n, -1).double()
                    fb = wb.movedim(ax, 0).reshape(n, -1).double()
            else:
                fa = wa.movedim(ax, 0).reshape(n, -1).double()
                fb = wb.movedim(ax, 0).reshape(n, -1).double()
            sim += fa @ fb.T
    return sim.numpy()


def git_rebasin_weight_matching(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    specs: list[PermSpec],
    max_iter: int = 30,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Iterative Git Re-Basin weight matching (Ainsworth et al., ICLR 2023) via Hungarian assignment.

    Finds permutations pi maximizing <W_A, pi(W_B)> across all coupled permutation groups.
    Returns (aligned_sd_b, perms_dict, diagnostics).
    """
    rng = np.random.default_rng(seed)
    perms: dict[str, torch.Tensor] = {s.name: torch.arange(s.size, dtype=torch.long) for s in specs}

    def total_dot(sd_curr: dict[str, torch.Tensor]) -> float:
        val = 0.0
        for k, va in sd_a.items():
            if torch.is_tensor(va) and va.is_floating_point() and va.numel() > 0:
                val += float((va.float() * sd_curr[k].float()).sum().item())
        return val

    init_dot = total_dot(sd_b)
    aligned_b = apply_permutations(sd_b, specs, perms)

    n_iters = 0
    for it in range(max_iter):
        n_iters = it + 1
        progress = False
        order = rng.permutation(len(specs))
        for idx in order:
            spec = specs[int(idx)]
            # Undo current spec permutation temporarily to compute clean cost matrix against current other perms
            inv_curr = torch.argsort(perms[spec.name])
            sd_without_spec = apply_permutations(aligned_b, [spec], {spec.name: inv_curr})
            sim = _group_similarity_matrix(sd_a, sd_without_spec, spec)
            _, col_ind = linear_sum_assignment(-sim)
            new_perm = torch.as_tensor(col_ind, dtype=torch.long)

            old_score = float(sim[np.arange(spec.size), perms[spec.name].numpy()].sum())
            new_score = float(sim[np.arange(spec.size), col_ind].sum())
            if new_score > old_score + 1e-6:
                perms[spec.name] = new_perm
                aligned_b = apply_permutations(sd_without_spec, [spec], {spec.name: new_perm})
                progress = True
        if not progress:
            break

    final_dot = total_dot(aligned_b)
    frac_moved = {
        s.name: round(float((perms[s.name] != torch.arange(s.size)).float().mean().item()), 4)
        for s in specs
    }
    diag = {
        "n_iters": n_iters,
        "init_dot": round(init_dot, 4),
        "final_dot": round(final_dot, 4),
        "dot_gain": round(final_dot - init_dot, 4),
        "frac_channels_moved": frac_moved,
    }
    return aligned_b, perms, diag


def invert_permutations(perms: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return the exact inverse permutation dictionary pi^{-1}."""
    return {name: torch.argsort(p.long()) for name, p in perms.items()}


def average_state_dicts(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Elementwise average over a non-empty list of aligned state dicts."""
    n = len(state_dicts)
    out: dict[str, torch.Tensor] = {}
    ref = state_dicts[0]
    for k, v0 in ref.items():
        if torch.is_tensor(v0) and v0.is_floating_point() and v0.numel() > 0:
            acc = sum(sd[k].float() for sd in state_dicts) / n
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone() if torch.is_tensor(v0) else v0
    return out


@torch.inference_mode()
def verify_functional_equivalence(
    model_template: nn.Module,
    sd_orig: dict[str, torch.Tensor],
    sd_sym: dict[str, torch.Tensor],
    x_probe: torch.Tensor,
    atol: float = 1e-3,
) -> float:
    """Assert exact functional equivalence on real inputs in strict FP32 (TF32 disabled)."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        model_template.to(x_probe.device).eval()
        model_template.load_state_dict(sd_orig, strict=True)
        y0 = model_template(x_probe).float()
        model_template.load_state_dict(sd_sym, strict=True)
        y1 = model_template(x_probe).float()
        max_diff = float((y0 - y1).abs().max().item())
        if max_diff > atol:
            raise AssertionError(
                f"Symmetry check failed: max logit diff = {max_diff:.3e} > {atol:.3e}"
            )
        return max_diff
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def interpolate_state_dicts(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    lam: float,
) -> dict[str, torch.Tensor]:
    """Linear weight interpolation: (1 - lam) * W_A + lam * W_B."""
    out: dict[str, torch.Tensor] = {}
    for k, va in sd_a.items():
        if torch.is_tensor(va) and va.is_floating_point() and va.numel() > 0:
            vb = sd_b[k]
            out[k] = ((1.0 - lam) * va.float() + lam * vb.float()).to(va.dtype)
        else:
            out[k] = va.clone() if torch.is_tensor(va) else va
    return out


def interpolate_latents_lerp(
    lat_a: list[torch.Tensor],
    lat_b: list[torch.Tensor],
    lam: float,
) -> list[torch.Tensor]:
    """Linear interpolation in Theta latent space."""
    return [(1.0 - lam) * a.float() + lam * b.float() for a, b in zip(lat_a, lat_b, strict=True)]


def interpolate_latents_slerp(
    lat_a: list[torch.Tensor],
    lat_b: list[torch.Tensor],
    lam: float,
    eps: float = 1e-6,
) -> list[torch.Tensor]:
    """Per-token hyperspherical geodesic interpolation (SLERP) with linear norm interpolation.

    Preserves each token's radius near Theta's Gaussian typical-set shell S^127(sqrt(128))
    instead of shrinking norms by cos(theta / 2) at the midpoint.
    """
    out: list[torch.Tensor] = []
    for a, b in zip(lat_a, lat_b, strict=True):
        af = a.float()
        bf = b.float()
        na = af.norm(dim=-1, keepdim=True).clamp(min=eps)
        nb = bf.norm(dim=-1, keepdim=True).clamp(min=eps)
        ua = af / na
        ub = bf / nb
        dot = (ua * ub).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
        theta = torch.acos(dot)
        sin_t = torch.sin(theta)
        # Fall back to linear when angle is tiny
        small = sin_t.abs() < 1e-4
        w0 = torch.where(small, torch.full_like(theta, 1.0 - lam), torch.sin((1.0 - lam) * theta) / sin_t.clamp(min=eps))
        w1 = torch.where(small, torch.full_like(theta, lam), torch.sin(lam * theta) / sin_t.clamp(min=eps))
        u_interp = w0 * ua + w1 * ub
        u_interp = u_interp / u_interp.norm(dim=-1, keepdim=True).clamp(min=eps)
        r_interp = (1.0 - lam) * na + lam * nb
        out.append(u_interp * r_interp)
    return out


def pooled_model_embedding(latents: list[torch.Tensor], windows: list[Any]) -> torch.Tensor:
    """Compute Theta's global pooled 128-d model embedding (exact embed.ipynb formula)."""
    valid_masks = [w.mask.any(dim=-1) for w in windows]
    valid_tokens = [
        z[keep.to(z.device)].float().cpu()
        for z, keep in zip(latents, valid_masks, strict=True)
    ]
    return torch.cat(valid_tokens, dim=0).mean(dim=0)


def latent_geometry_metrics(
    lat_a: list[torch.Tensor],
    lat_b: list[torch.Tensor],
    windows: list[Any],
) -> dict[str, float]:
    """Compare token-level & pooled global model embeddings between two latent representations."""
    valid_masks = [w.mask.any(dim=-1) for w in windows]
    ta = torch.cat([z[k.to(z.device)].float().cpu() for z, k in zip(lat_a, valid_masks, strict=True)], dim=0)
    tb = torch.cat([z[k.to(z.device)].float().cpu() for z, k in zip(lat_b, valid_masks, strict=True)], dim=0)

    pa = ta.mean(dim=0)
    pb = tb.mean(dim=0)
    pooled_cos = float(torch.nn.functional.cosine_similarity(pa.unsqueeze(0), pb.unsqueeze(0)).item())
    pooled_l2 = float((pa - pb).norm().item())
    tok_cos = float(torch.nn.functional.cosine_similarity(ta, tb, dim=-1).mean().item())
    mean_norm_a = float(ta.norm(dim=-1).mean().item())
    mean_norm_b = float(tb.norm(dim=-1).mean().item())
    return {
        "pooled_cos": round(pooled_cos, 6),
        "pooled_l2": round(pooled_l2, 5),
        "mean_token_cos": round(tok_cos, 6),
        "mean_norm_a": round(mean_norm_a, 4),
        "mean_norm_b": round(mean_norm_b, 4),
    }

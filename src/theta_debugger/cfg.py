"""Core Weight-Space Classifier-Free Guidance (WS-CFG) & Description Steering primitives."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F
from theta import EncodedModel, WeightSpacePipeline
from theta.prompt import prepare_description
from theta.windowing import Window, to_state_dict

CFGMode = Literal["adaln", "adaln_norm_matched", "signal", "signal_spherical"]


def _condition_modules(pipeline: WeightSpacePipeline) -> tuple[Any, Any, Any, torch.Tensor]:
    ae = pipeline.model.autoencoder
    cond_embedder = ae.signal_modules["decoder"]["adaln"]["description"]
    lape_proj = ae.signal_modules["decoder"]["position_encoding_concat"]["lape"]
    null_desc = ae.conditioning_dropout.nulls["description"]
    return ae, cond_embedder, lape_proj, null_desc


@torch.inference_mode()
def inspect_description_embedding(
    pipeline: WeightSpacePipeline,
    desc_vec: torch.Tensor,
) -> dict[str, float]:
    """Measure ConditionEmbedder geometry relative to learned null embedding."""
    ae, cond_embedder, _, null_desc = _condition_modules(pipeline)
    device = next(pipeline.model.parameters()).device
    dtype = ae.decoder.output_layer.weight.dtype
    desc_norm = prepare_description(
        desc_vec.cpu(), pipeline.config["signal_dims"]["description"]
    ).to(device=device, dtype=dtype)
    null_dev = null_desc.to(device=device, dtype=dtype)

    h_null = cond_embedder(null_dev.view(1, 1, -1)).float().reshape(-1)
    h_cond = cond_embedder(desc_norm.view(1, 1, -1)).float().reshape(-1)
    delta_h = h_cond - h_null
    return {
        "input_cos_to_null": round(
            float(F.cosine_similarity(desc_norm.float().unsqueeze(0), null_dev.float().unsqueeze(0)).item()),
            5,
        ),
        "input_l2_to_null": round(float((desc_norm.float() - null_dev.float()).norm().item()), 5),
        "adaln_l2_to_null": round(float(delta_h.norm().item()), 5),
        "adaln_rel_delta": round(float(delta_h.norm().item() / max(h_null.norm().item(), 1e-8)), 5),
        "adaln_cos_to_null": round(
            float(F.cosine_similarity(h_cond.unsqueeze(0), h_null.unsqueeze(0)).item()),
            5,
        ),
        "adaln_norm": round(float(h_cond.norm().item()), 5),
        "null_adaln_norm": round(float(h_null.norm().item()), 5),
    }


def _compute_guided_adaln(
    pipeline: WeightSpacePipeline,
    desc_vec: torch.Tensor,
    scale: float,
    mode: CFGMode,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute the guided (1, 1, 128) AdaLN condition vector for decoder blocks."""
    _, cond_embedder, _, null_desc = _condition_modules(pipeline)
    desc_norm = prepare_description(desc_vec.cpu(), pipeline.config["signal_dims"]["description"])
    desc_dev = desc_norm.to(device=device, dtype=dtype)
    null_dev = null_desc.to(device=device, dtype=dtype)

    if mode in ("signal", "signal_spherical"):
        u_guided = null_dev + scale * (desc_dev - null_dev)
        if mode == "signal_spherical":
            u_guided = F.normalize(u_guided.float(), dim=-1).to(dtype)
        return cond_embedder(u_guided.view(1, 1, -1))

    h_null = cond_embedder(null_dev.view(1, 1, -1))
    h_cond = cond_embedder(desc_dev.view(1, 1, -1))
    h_guided = h_null + scale * (h_cond - h_null)
    if mode == "adaln_norm_matched":
        target_norm = h_cond.float().norm(dim=-1, keepdim=True)
        h_guided = (
            h_guided.float()
            / h_guided.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
            * target_norm
        ).to(dtype)
    return h_guided


@torch.inference_mode()
def decode_tokens_with_cfg(
    pipeline: WeightSpacePipeline,
    latents: list[torch.Tensor],
    windows: list[Window],
    desc_vec: torch.Tensor | None,
    scale: float = 1.0,
    mode: CFGMode = "adaln",
    batch_size: int = 16,
) -> torch.Tensor:
    """Decode latents to raw token tensor (N_windows, W, 256) on CPU using internal CFG.

    - If desc_vec is None or scale == 0.0: decodes unconditionally using learned null.
    - If mode == "adaln": extrapolates after ConditionEmbedder's LayerNorm.
    - If mode == "adaln_normed": extrapolates after ConditionEmbedder and re-LayerNorms.
    - If mode == "signal": extrapolates in 512-d signal space before ConditionEmbedder.
    """
    ae, cond_embedder, lape_proj, null_desc = _condition_modules(pipeline)
    device = next(pipeline.model.parameters()).device
    dtype = ae.decoder.output_layer.weight.dtype

    use_amp = bool(pipeline.config["use_amp"])
    amp_dtype = getattr(torch, pipeline.config["amp_dtype"])

    with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
        if desc_vec is None or scale == 0.0:
            h_guided = cond_embedder(null_desc.view(1, 1, -1).to(device=device, dtype=dtype))
        else:
            h_guided = _compute_guided_adaln(pipeline, desc_vec, scale, mode, device, dtype)

        latents_stacked = torch.stack(latents)
        positions_stacked = torch.stack([w.pos for w in windows])
        lape_stacked = torch.stack([w.signals["lape"] for w in windows])

        decoded_chunks = []
        n_win = latents_stacked.shape[0]
        for start in range(0, n_win, batch_size):
            end = min(start + batch_size, n_win)
            b_lat = latents_stacked[start:end].to(device=device, dtype=dtype)
            b_pos = positions_stacked[start:end].to(device=device)
            b_lape = lape_stacked[start:end].to(device=device, dtype=dtype)
            lape_cond = lape_proj(b_lape)
            h_batch = h_guided.expand(b_lat.shape[0], 1, -1)
            out = ae.decoder(
                b_lat,
                b_pos,
                conditions={
                    "position_encoding_concat": [lape_cond],
                    "adaln": [h_batch],
                },
            )
            decoded_chunks.append(out.float().cpu())

    return torch.cat(decoded_chunks, dim=0)


class FastDetokenizer:
    """Bit-exact O(N) detokenizer precomputed once per reference state_dict (~1000x faster than ThetaTokenizer.detokenize)."""

    def __init__(
        self,
        windows: list[Window],
        reference_state_dict: dict[str, torch.Tensor],
    ) -> None:
        stitched_mask = torch.cat([w.mask for w in windows], dim=0)
        self.valid_rows = stitched_mask.any(dim=-1)
        self.valid_flat = stitched_mask[self.valid_rows].reshape(-1)
        self.base_sd = {
            k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
            for k, v in reference_state_dict.items()
        }
        self.float_specs: list[tuple[str, torch.Size, torch.dtype, int]] = []
        for k, v in reference_state_dict.items():
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0:
                self.float_specs.append((k, v.shape, v.dtype, v.numel()))
        self.split_sizes = [spec[3] for spec in self.float_specs]
        expected_total = sum(self.split_sizes)
        actual_total = int(self.valid_flat.sum().item())
        if actual_total != expected_total:
            raise ValueError(
                f"FastDetokenizer mask mismatch: valid={actual_total} vs expected={expected_total}"
            )

    def __call__(self, decoded_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        flat_tokens = decoded_tokens.reshape(-1, decoded_tokens.shape[-1])
        flat_vals = flat_tokens[self.valid_rows].reshape(-1)[self.valid_flat]
        chunks = flat_vals.split(self.split_sizes)
        out = dict(self.base_sd)
        for (key, shape, dtype, _), chunk in zip(self.float_specs, chunks, strict=True):
            out[key] = chunk.reshape(shape).to(dtype)
        return out


def tokens_to_state_dict(
    decoded_tokens: torch.Tensor,
    windows: list[Window],
    reference_state_dict: dict[str, torch.Tensor],
    pipeline: WeightSpacePipeline,
) -> dict[str, torch.Tensor]:
    """Reconstruct a PyTorch state_dict from decoded window tokens."""
    return to_state_dict(
        [
            Window(tokens=val, mask=win.mask, pos=win.pos)
            for val, win in zip(decoded_tokens, windows, strict=True)
        ],
        reference_state_dict,
        pipeline.tokenizer,
    )


def output_space_cfg_tokens(
    tokens_null: torch.Tensor,
    tokens_cond: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Linear output-space Weight CFG: D(z, null) + s * (D(z, desc) - D(z, null))."""
    return tokens_null + scale * (tokens_cond - tokens_null)


def weight_reconstruction_metrics(
    recon_sd: dict[str, torch.Tensor],
    orig_sd: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute global relative L2 error, MSE, and mean per-layer cosine similarity."""
    total_sq_err = 0.0
    total_sq_norm = 0.0
    total_elems = 0
    cosines: list[float] = []

    for key, orig in orig_sd.items():
        if not (torch.is_tensor(orig) and orig.is_floating_point() and orig.numel() > 0):
            continue
        r = recon_sd[key].float().reshape(-1)
        o = orig.float().reshape(-1)
        diff = r - o
        total_sq_err += float(diff.square().sum().item())
        total_sq_norm += float(o.square().sum().item())
        total_elems += o.numel()
        o_norm = float(o.norm().item())
        r_norm = float(r.norm().item())
        if o_norm > 0 and r_norm > 0:
            cosines.append(float(torch.dot(r, o).item() / (r_norm * o_norm)))

    rel_mse = total_sq_err / max(total_sq_norm, 1e-12)
    mse = total_sq_err / max(total_elems, 1)
    return {
        "global_rel_mse": round(rel_mse, 6),
        "global_mse": round(mse, 8),
        "global_r2": round(1.0 - rel_mse, 6),
        "mean_layer_cosine": round(sum(cosines) / max(len(cosines), 1), 6),
    }


def layerwise_description_sensitivity(
    sd_null: dict[str, torch.Tensor],
    sd_cond: dict[str, torch.Tensor],
    sd_orig: dict[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Measure per-layer weight change induced by description conditioning and whether it helps."""
    rows: list[dict[str, Any]] = []
    for idx, (key, orig) in enumerate(sd_orig.items()):
        if not (torch.is_tensor(orig) and orig.is_floating_point() and orig.numel() > 0):
            continue
        o = orig.float().reshape(-1)
        wn = sd_null[key].float().reshape(-1)
        wc = sd_cond[key].float().reshape(-1)
        o_norm = float(o.norm().item())
        delta = wc - wn
        delta_norm = float(delta.norm().item())
        rel_delta = delta_norm / max(float(wn.norm().item()), 1e-12)

        err_null = float((wn - o).square().sum().item())
        err_cond = float((wc - o).square().sum().item())
        o_energy = max(o_norm * o_norm, 1e-12)
        rows.append(
            {
                "layer_idx": idx,
                "key": key,
                "shape": list(orig.shape),
                "numel": int(orig.numel()),
                "rel_delta_cond_vs_null": round(rel_delta, 6),
                "rel_mse_null": round(err_null / o_energy, 6),
                "rel_mse_cond": round(err_cond / o_energy, 6),
                "mse_improvement": round((err_null - err_cond) / o_energy, 6),
            }
        )
    return rows


def optimize_description_for_reconstruction(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    windows: list[Window],
    init_desc: torch.Tensor | None = None,
    steps: int = 20,
    lr: float = 0.1,
    batch_size: int = 8,
    seed: int = 0,
) -> tuple[torch.Tensor, list[float]]:
    """Keep latents z frozen and optimize only the 512-d description conditioning vector c.

    Uses stochastic mini-batching over windows (`batch_size` windows per step).
    """
    ae, cond_embedder, lape_proj, null_desc = _condition_modules(pipeline)
    device = next(pipeline.model.parameters()).device
    dtype = ae.decoder.output_layer.weight.dtype
    pipeline.model.requires_grad_(False)

    if init_desc is None:
        c_init = null_desc.detach().float().clone()
    else:
        c_init = prepare_description(
            init_desc.cpu(), pipeline.config["signal_dims"]["description"]
        ).to(device)
    c_param = torch.nn.Parameter(c_init.to(device=device, dtype=torch.float32))
    optimizer = torch.optim.Adam([c_param], lr=lr)

    latents_stacked = torch.stack(encoded.latents)
    positions_stacked = torch.stack([w.pos for w in windows])
    lape_stacked = torch.stack([w.signals["lape"] for w in windows])
    tokens_stacked = torch.stack([w.tokens for w in windows])
    mask_stacked = torch.stack([w.mask for w in windows])
    n_win = latents_stacked.shape[0]
    k = min(batch_size, n_win)

    use_amp = bool(pipeline.config["use_amp"])
    amp_dtype = getattr(torch, pipeline.config["amp_dtype"])
    gen = torch.Generator().manual_seed(seed)

    loss_history: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randperm(n_win, generator=gen)[:k] if k < n_win else torch.arange(n_win)
        b_lat = latents_stacked[idx].to(device=device, dtype=dtype)
        b_pos = positions_stacked[idx].to(device=device)
        b_lape = lape_stacked[idx].to(device=device, dtype=dtype)
        b_tok = tokens_stacked[idx].to(device=device, dtype=torch.float32)
        b_mask = mask_stacked[idx].to(device=device)

        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            c_unit = F.normalize(c_param, dim=-1).to(dtype=dtype)
            h = cond_embedder(c_unit.view(1, 1, -1)).expand(b_lat.shape[0], 1, -1)
            lape_cond = lape_proj(b_lape)
            pred = ae.decoder(
                b_lat,
                b_pos,
                conditions={
                    "position_encoding_concat": [lape_cond],
                    "adaln": [h],
                },
            ).float()
            errors = ((pred - b_tok) ** 2 * b_mask).sum((1, 2)) / (
                (b_tok**2 * b_mask).sum((1, 2)).clamp(min=1e-8)
            )
            loss = errors.mean()

        loss.backward()
        optimizer.step()
        loss_history.append(round(float(loss.item()), 6))

    final_c = F.normalize(c_param.detach(), dim=-1).cpu()
    return final_c, loss_history


def refine_latents_with_cfg(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    windows: list[Window],
    desc_vec: torch.Tensor | None,
    cfg_scale: float = 1.0,
    cfg_mode: CFGMode = "adaln",
    steps: int = 10,
    lr: float = 0.05,
    windows_per_batch: int = 8,
) -> list[torch.Tensor]:
    """10-step latent refinement with optional AdaLN classifier-free guidance."""
    ae, cond_embedder, lape_proj, null_desc = _condition_modules(pipeline)
    device = next(pipeline.model.parameters()).device
    dtype = ae.decoder.output_layer.weight.dtype
    pipeline.model.requires_grad_(False)

    use_amp = bool(pipeline.config["use_amp"])
    amp_dtype = getattr(torch, pipeline.config["amp_dtype"])

    with torch.no_grad():
        if desc_vec is None or cfg_scale == 0.0:
            h_fixed = cond_embedder(
                null_desc.view(1, 1, -1).to(device=device, dtype=dtype)
            ).detach()
        else:
            h_fixed = _compute_guided_adaln(
                pipeline, desc_vec, cfg_scale, cfg_mode, device, dtype
            ).detach()

    refined: list[torch.Tensor] = []
    for start in range(0, len(windows), windows_per_batch):
        batch = windows[start : start + windows_per_batch]
        b_tok = torch.stack([w.tokens for w in batch]).to(device=device, dtype=torch.float32)
        b_mask = torch.stack([w.mask for w in batch]).to(device=device)
        b_pos = torch.stack([w.pos for w in batch]).to(device=device)
        b_lape = torch.stack([w.signals["lape"] for w in batch]).to(device=device, dtype=dtype)
        with torch.no_grad():
            lape_cond = lape_proj(b_lape).detach()
            h_batch = h_fixed.expand(len(batch), 1, -1)

        z = (
            torch.stack([lat.float() for lat in encoded.latents[start : start + windows_per_batch]])
            .to(device)
            .requires_grad_()
        )
        optimizer = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                pred = ae.decoder(
                    z.to(dtype),
                    b_pos,
                    conditions={
                        "position_encoding_concat": [lape_cond],
                        "adaln": [h_batch],
                    },
                ).float()
                errors = ((pred - b_tok) ** 2 * b_mask).sum((1, 2)) / (
                    (b_tok**2 * b_mask).sum((1, 2)).clamp(min=1e-8)
                )
                loss = errors.sum()
            loss.backward()
            optimizer.step()

        refined.extend(z.detach().cpu().unbind(0))

    return refined

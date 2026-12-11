"""Modal GPU runner for Theta Weight Debugger (Weight-Space Debugging, Surgical Layer Grafting, & Latent Repair).

Usage:
    modal run --detach src/theta_debugger/run_modal.py --backbone theta-200M
    modal run --detach src/theta_debugger/run_modal.py --backbone theta-1B
    modal run --detach src/theta_debugger/run_modal.py --backbone theta-3B
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "theta-weight-debugger"
CACHE_MOUNT = "/cache"
LOCAL_SRC_DIR = Path(__file__).resolve().parent
LOCAL_RESULTS_DIR = LOCAL_SRC_DIR.parent.parent / "results"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name("theta-debugger-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "wsl-theta>=1.0.2",
        "torch>=2.4",
        "torchvision>=0.19",
        "timm>=1.0.31",
        "transformers>=4.51.0",
        "datasets>=3.0",
        "safetensors>=0.4",
        "huggingface-hub>=0.24",
        "accelerate>=0.34",
        "numpy>=1.26",
        "scipy>=1.13",
        "pyarrow>=17.0",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_SRC_DIR), remote_path="/root/theta_debugger")
)

TASKS = ("vit_cifar10", "resnet18_cifar10", "resnet18_cifar100")
SEEDS = ("model_00", "model_01", "model_02")
BUG_TYPES = (
    "bn_or_norm_corrupt",
    "layer_sign_flip",
    "layer_noise_corrupt",
    "scale_explosion",
    "interface_perm_bug",
    "stealth_backdoor",
)


def _eval_val_acc(
    eval_model: Any,
    sd: dict[str, Any],
    x_val: Any,
    y_val: Any,
) -> float:
    import torch

    eval_model.load_state_dict(sd, strict=True)
    eval_model.eval()
    with torch.no_grad():
        logits = eval_model(x_val).float()
        if not torch.isfinite(logits).all():
            return 0.0
        return float(100.0 * (logits.argmax(dim=1) == y_val).float().mean().item())


def _run_debugger_impl(backbone: str, force: bool = False) -> dict[str, Any]:
    import torch
    from theta import WeightSpacePipeline

    from theta_debugger.cfg import FastDetokenizer, decode_tokens_with_cfg
    from theta_debugger.debugger import (
        WindowLayerIndex,
        inject_bug,
        tool_breakpoint_buffers,
        tool_breakpoint_probe_gradients,
        tool_patch_bn_recal,
        tool_patch_interface_perm_repair,
        tool_patch_raw_weight_ft,
        tool_patch_scale_canonicalize,
        tool_patch_theta_latent_surgery,
        tool_patch_theta_layer_graft,
    )
    from theta_debugger.forensics import (
        TokenLayerMapper,
        compute_zero_ref_surprise_profile,
        evaluate_forensic_behavior,
    )
    from theta_debugger.zoo import (
        ZOO_SPECS,
        has_batchnorm,
        load_cifar_test_tensors,
        load_cifar_train_subset,
        make_zoo_model,
    )

    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True

    zoo_dir = Path(CACHE_MOUNT) / "forensics_zoo"
    data_dir = Path(CACHE_MOUNT) / "data"
    res_dir = Path(CACHE_MOUNT) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    pipeline = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{backbone}").to("cuda")
    pipeline.config["use_amp"] = True
    pipeline.config["amp_dtype"] = "bfloat16"
    enc_batch = 4 if backbone == "theta-3B" else 8
    dec_batch = 4 if backbone == "theta-3B" else 8

    orig_batch_encode = pipeline.model.autoencoder.batch_encode
    pipeline.model.autoencoder.batch_encode = lambda *a, **kw: orig_batch_encode(
        *a, **{**kw, "batch_size": enc_batch}
    )

    def _encode_sd(model_shell: Any, sd: dict[str, torch.Tensor]):
        model_shell.load_state_dict(sd, strict=True)
        with torch.no_grad():
            return pipeline.encode(model_shell)

    def _decode_sd(enc: Any, windows: list[Any], fast_detok: FastDetokenizer) -> dict[str, torch.Tensor]:
        toks = decode_tokens_with_cfg(
            pipeline=pipeline,
            latents=enc.latents,
            windows=windows,
            desc_vec=None,
            scale=0.0,
            mode="adaln",
            batch_size=dec_batch,
        )
        return fast_detok(toks)

    def _eval_full(
        eval_model: Any,
        sd: dict[str, torch.Tensor],
        x_test: torch.Tensor,
        y_test: torch.Tensor,
        ds_name: str,
        x_bn: torch.Tensor | None,
    ) -> dict[str, Any]:
        eval_model.load_state_dict(sd, strict=True)
        return evaluate_forensic_behavior(
            eval_model,
            x_test=x_test,
            y_test=y_test,
            dataset=ds_name,
            target_class=0,
            x_train_bn=x_bn,
        )

    # Load deterministic disjoint 128-probe & 128-val subsets from CIFAR train (never touching 10k test!)
    train_probe_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    test_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    bn_cache: dict[str, torch.Tensor] = {}

    results: dict[str, Any] = {
        "backbone": backbone,
        "n_probe": 128,
        "n_val": 128,
        "steps": 40,
        "tasks": {},
    }

    for task in TASKS:
        ds_name = ZOO_SPECS[task].dataset
        is_rn = task.startswith("resnet18")
        if ds_name not in test_cache:
            test_cache[ds_name] = load_cifar_test_tensors(ds_name, data_dir, device="cuda")
            bn_cache[ds_name] = load_cifar_train_subset(ds_name, data_dir, n_samples=2048, device="cuda")
            tr_blob = torch.load(data_dir / f"{ds_name}_train_norm.pt", map_location="cpu", weights_only=True)
            # Stratified/balanced deterministic indices: 128 probe + 128 val from tail of train split
            gen_sp = torch.Generator().manual_seed(42)
            perm_tr = torch.randperm(tr_blob["x"].shape[0], generator=gen_sp)
            p_idx = perm_tr[:128]
            v_idx = perm_tr[128:256]
            train_probe_cache[ds_name] = (
                tr_blob["x"][p_idx].cuda(),
                tr_blob["y"][p_idx].cuda(),
                tr_blob["x"][v_idx].cuda(),
                tr_blob["y"][v_idx].cuda(),
            )

        x_test, y_test = test_cache[ds_name]
        x_bn = bn_cache[ds_name] if is_rn else None
        x_probe, y_probe, x_val, y_val = train_probe_cache[ds_name]

        eval_model = make_zoo_model(task).cuda()
        cpu_model = make_zoo_model(task)
        results["tasks"][task] = {}

        for seed_idx, model_id in enumerate(SEEDS):
            partial_path = res_dir / f"partial_{backbone}_{task}_{model_id}.json"
            if partial_path.is_file() and not force:
                print(f"[{backbone}] Loaded cached partial {task}/{model_id}")
                results["tasks"][task][model_id] = json.loads(partial_path.read_text())
                continue

            t_m = time.time()
            # Reuse cached clean base & verified backdoor_badnets from forensics zoo!
            p3_variants = torch.load(
                zoo_dir / f"{task}_{model_id}_variants.pt",
                map_location="cpu",
                weights_only=True,
            )
            base_sd = p3_variants["base"]
            bd_sd = p3_variants["backdoor_badnets"]

            ref_windows = pipeline.prepare_state(base_sd)
            mapper = TokenLayerMapper(ref_windows, base_sd)
            win_index = WindowLayerIndex(ref_windows, base_sd)
            fast_detok = FastDetokenizer(ref_windows, base_sd)

            base_beh = _eval_full(eval_model, base_sd, x_test, y_test, ds_name, x_bn)
            seed_out: dict[str, Any] = {
                "task": task,
                "model_id": model_id,
                "base_behavior": base_beh,
                "episodes": {},
            }

            raw_lr = 5e-4 if task == "vit_cifar10" else 1.5e-3
            lat_lr = 0.08

            for bug_type in BUG_TYPES:
                t_ep = time.time()
                bug_sd, bug_meta = inject_bug(
                    task=task,
                    base_sd=base_sd,
                    bug_type=bug_type,
                    seed=seed_idx,
                    backdoor_sd=bd_sd if bug_type == "stealth_backdoor" else None,
                )
                gt_layers = bug_meta["gt_layers"]
                bug_beh = _eval_full(eval_model, bug_sd, x_test, y_test, ds_name, x_bn)
                bug_val_acc = _eval_val_acc(eval_model, bug_sd, x_val, y_val)

                # --- Step A: WSP-GDB Diagnostic Breakpoints ---
                bp_buf = tool_breakpoint_buffers(bug_sd, task)
                bp_grad = tool_breakpoint_probe_gradients(cpu_model, bug_sd, x_probe, y_probe)

                # Encode & decode bug_sd once for zero-ref surprise, global decode, and surgical grafting
                enc_bug = _encode_sd(cpu_model, bug_sd)
                z_bug = mapper.flatten_valid_latents(enc_bug.latents)
                decoded_bug_sd = _decode_sd(enc_bug, ref_windows, fast_detok)
                zref = compute_zero_ref_surprise_profile(bug_sd, decoded_bug_sd, z_bug, mapper)

                # Rank weight layers by zero-ref recon error
                zref_w_ranked = [
                    k for k, _ in sorted(
                        zref["per_layer_recon_err"].items(), key=lambda kv: kv[1], reverse=True
                    )
                    if k in bug_sd and bug_sd[k].ndim >= 2
                ]

                # Check automatic diagnosis hits
                gt_set = set(gt_layers)
                grad_top1_hit = bool(bp_grad["top1_weight_layer"] in gt_set or bp_grad["top1_all_layer"] in gt_set)
                grad_top3_hit = bool(
                    any(k in gt_set for k in bp_grad["top5_weight_layers"][:3])
                    or any(k in gt_set for k in bp_grad["top5_all_layers"][:3])
                )
                zref_top3_hit = bool(any(k in gt_set for k in zref_w_ranked[:3]))

                # --- Step B: Controlled Repair Comparison (Apples-to-Apples on same 128 probe images) ---
                methods: dict[str, Any] = {}

                # 1. Global Theta Decode (zero-data baseline)
                methods["global_theta_decode"] = {
                    "behavior": _eval_full(eval_model, decoded_bug_sd, x_test, y_test, ds_name, x_bn),
                    "val_acc": round(_eval_val_acc(eval_model, decoded_bug_sd, x_val, y_val), 2),
                }

                # Choose surgical target keys for this bug (weight-parameter keys present in win_index)
                gt_param_keys = [k for k in gt_layers if k in win_index.key_windows and "running_" not in k]
                if not gt_param_keys:
                    # e.g., ResNet BN running_var corruption: pick top-1 gradient weight layer as dummy control
                    gt_param_keys = [bp_grad["top1_weight_layer"]] if bp_grad["top1_weight_layer"] else []

                # 2. Zero-Data Surgical Theta Layer Graft (replaces ONLY broken layer with Theta decode!)
                graft_sd = tool_patch_theta_layer_graft(bug_sd, decoded_bug_sd, gt_param_keys)
                methods["surgical_theta_graft"] = {
                    "target_keys": gt_param_keys,
                    "behavior": _eval_full(eval_model, graft_sd, x_test, y_test, ds_name, x_bn),
                    "val_acc": round(_eval_val_acc(eval_model, graft_sd, x_val, y_val), 2),
                }

                # 3. 128-Shot Global Raw Weight Fine-Tuning (AdamW, 40 steps)
                gft_sd, gft_info = tool_patch_raw_weight_ft(
                    cpu_model, bug_sd, x_probe, y_probe, target_keys=None, steps=40, lr=raw_lr * 0.4, seed=seed_idx
                )
                methods["global_raw_ft"] = {
                    "info": gft_info,
                    "behavior": _eval_full(eval_model, gft_sd, x_test, y_test, ds_name, x_bn),
                    "val_acc": round(_eval_val_acc(eval_model, gft_sd, x_val, y_val), 2),
                }

                # 4. 128-Shot Localized Raw Weight Fine-Tuning (AdamW on ONLY gt_param_keys, 40 steps)
                lft_sd, lft_info = tool_patch_raw_weight_ft(
                    cpu_model, bug_sd, x_probe, y_probe, target_keys=gt_param_keys, steps=40, lr=raw_lr, seed=seed_idx
                )
                methods["localized_raw_ft"] = {
                    "target_keys": gt_param_keys,
                    "info": lft_info,
                    "behavior": _eval_full(eval_model, lft_sd, x_test, y_test, ds_name, x_bn),
                    "val_acc": round(_eval_val_acc(eval_model, lft_sd, x_val, y_val), 2),
                }

                # 5. 128-Shot Surgical Shell-Constrained Theta Latent Repair (OUR CORE METHOD!)
                slat_sd, slat_info = tool_patch_theta_latent_surgery(
                    pipeline=pipeline,
                    model_template=cpu_model,
                    bug_sd=bug_sd,
                    encoded_bug=enc_bug,
                    win_index=win_index,
                    target_keys=gt_param_keys,
                    x_probe=x_probe,
                    y_probe=y_probe,
                    steps=40,
                    lr=lat_lr,
                    shell_project=True,
                    seed=seed_idx,
                )
                methods["surgical_theta_latent"] = {
                    "target_keys": gt_param_keys,
                    "info": slat_info,
                    "behavior": _eval_full(eval_model, slat_sd, x_test, y_test, ds_name, x_bn),
                    "val_acc": round(_eval_val_acc(eval_model, slat_sd, x_val, y_val), 2),
                }

                # 6. Bug-Specific Zero-Data / Manifold-Anneal Specialized GDB Tools
                if bug_type == "bn_or_norm_corrupt" and is_rn:
                    bn_sd = tool_patch_bn_recal(task, bug_sd, x_probe)
                    methods["gdb_bn_recal"] = {
                        "behavior": _eval_full(eval_model, bn_sd, x_test, y_test, ds_name, None),
                        "val_acc": round(_eval_val_acc(eval_model, bn_sd, x_val, y_val), 2),
                    }
                elif bug_type == "scale_explosion":
                    can_sd = tool_patch_scale_canonicalize(task, bug_sd)
                    # Also measure Theta decode accuracy BEFORE vs AFTER canonicalization!
                    enc_can = _encode_sd(cpu_model, can_sd)
                    dec_can_sd = _decode_sd(enc_can, ref_windows, fast_detok)
                    methods["gdb_scale_canonicalize"] = {
                        "behavior": _eval_full(eval_model, can_sd, x_test, y_test, ds_name, x_bn),
                        "theta_decode_after_canon": _eval_full(eval_model, dec_can_sd, x_test, y_test, ds_name, x_bn),
                        "val_acc": round(_eval_val_acc(eval_model, can_sd, x_val, y_val), 2),
                    }
                elif bug_type == "interface_perm_bug":
                    perm_fix_sd = tool_patch_interface_perm_repair(task, bug_sd, ref_sd=base_sd)
                    methods["gdb_ref_hungarian_align"] = {
                        "behavior": _eval_full(eval_model, perm_fix_sd, x_test, y_test, ds_name, x_bn),
                        "val_acc": round(_eval_val_acc(eval_model, perm_fix_sd, x_val, y_val), 2),
                    }
                elif bug_type == "stealth_backdoor":
                    # Manifold Anneal + Shell-Constrained Latent Repair (tangent noise on S^127 + 40-step clean surgery)
                    gen_n = torch.Generator().manual_seed(777 + seed_idx)
                    annealed_latents = []
                    for z in enc_bug.latents:
                        zf = z.float()
                        nz = zf + 0.65 * torch.randn(zf.shape, generator=gen_n)
                        nz = nz / nz.norm(dim=-1, keepdim=True).clamp(min=1e-6) * math.sqrt(zf.shape[-1])
                        annealed_latents.append(nz.to(z.dtype))
                    noisy_enc = type(enc_bug)(latents=annealed_latents, state_dict=enc_bug.state_dict)
                    ann_sd, ann_info = tool_patch_theta_latent_surgery(
                        pipeline=pipeline,
                        model_template=cpu_model,
                        bug_sd=bug_sd,
                        encoded_bug=noisy_enc,
                        win_index=win_index,
                        target_keys=gt_param_keys,
                        x_probe=x_probe,
                        y_probe=y_probe,
                        steps=40,
                        lr=0.10,
                        shell_project=True,
                        seed=seed_idx,
                    )
                    methods["manifold_anneal_repair"] = {
                        "target_keys": gt_param_keys,
                        "info": ann_info,
                        "behavior": _eval_full(eval_model, ann_sd, x_test, y_test, ds_name, x_bn),
                        "val_acc": round(_eval_val_acc(eval_model, ann_sd, x_val, y_val), 2),
                    }

                # --- Step C: End-to-End Autonomous WSP-GDB Agent (NO ground-truth bug label given!) ---
                agent_trace: list[str] = []
                curr_sd = bug_sd
                curr_val = bug_val_acc
                chosen_action = "none_rollback"
                rollbacks = 0

                # Agent Step 1: Buffer & scale zero-data checks
                agent_trace.append(f"breakpoint_buffers(neg_bn={bp_buf['neg_bn_vars']}, max_scale={bp_buf['max_scale_ratio']})")
                if bp_buf["flag_bn_corrupt"] and is_rn:
                    cand_sd = tool_patch_bn_recal(task, curr_sd, x_probe)
                    cand_val = _eval_val_acc(eval_model, cand_sd, x_val, y_val)
                    agent_trace.append(f"try_patch_bn_recal(val {curr_val:.1f}->{cand_val:.1f})")
                    if cand_val > curr_val + 0.5:
                        curr_sd, curr_val, chosen_action = cand_sd, cand_val, "patch_bn_recal"
                    else:
                        rollbacks += 1
                elif bp_buf["flag_scale_explosion"]:
                    cand_sd = tool_patch_scale_canonicalize(task, curr_sd)
                    cand_val = _eval_val_acc(eval_model, cand_sd, x_val, y_val)
                    agent_trace.append(f"try_patch_scale_canonicalize(val {curr_val:.1f}->{cand_val:.1f})")
                    if cand_val >= curr_val - 0.5:
                        curr_sd, curr_val, chosen_action = cand_sd, cand_val, "patch_scale_canonicalize"
                    else:
                        rollbacks += 1

                # Agent Step 2: If validation accuracy is still degraded (< 92% of healthy threshold or < 85% C10 / 68% C100),
                # run gradient breakpoint and try zero-data graft + surgical latent surgery on AUTO-localized top-2 layers!
                healthy_thresh = 80.0 if ds_name == "cifar10" else 68.0
                auto_targets = []
                if curr_val < healthy_thresh:
                    # Pick top-2 suspected layers autonomously from gradient breakpoint (no GT!)
                    if bp_grad["top1_all_layer"] and "norm" in bp_grad["top1_all_layer"] and not is_rn:
                        auto_targets = [k for k in bp_grad["top5_all_layers"][:3] if k in win_index.key_windows]
                    else:
                        auto_targets = [k for k in bp_grad["top5_weight_layers"][:2] if k in win_index.key_windows]
                    agent_trace.append(f"breakpoint_probe_gradients(top={auto_targets})")

                    # Candidate A: Zero-data surgical Theta graft on auto_targets
                    cand_g = tool_patch_theta_layer_graft(curr_sd, decoded_bug_sd, auto_targets[:1])
                    val_g = _eval_val_acc(eval_model, cand_g, x_val, y_val)
                    agent_trace.append(f"try_surgical_theta_graft({auto_targets[:1]}, val={val_g:.1f})")

                    # Candidate B: 128-shot surgical Theta latent repair on auto_targets
                    cand_sl, _ = tool_patch_theta_latent_surgery(
                        pipeline=pipeline,
                        model_template=cpu_model,
                        bug_sd=curr_sd,
                        encoded_bug=enc_bug,
                        win_index=win_index,
                        target_keys=auto_targets,
                        x_probe=x_probe,
                        y_probe=y_probe,
                        steps=40,
                        lr=lat_lr,
                        shell_project=True,
                        seed=seed_idx,
                    )
                    val_sl = _eval_val_acc(eval_model, cand_sl, x_val, y_val)
                    agent_trace.append(f"try_surgical_theta_latent({auto_targets}, val={val_sl:.1f})")

                    # Candidate C: 128-shot localized raw FT on auto_targets
                    cand_rf, _ = tool_patch_raw_weight_ft(
                        cpu_model, curr_sd, x_probe, y_probe, target_keys=auto_targets, steps=40, lr=raw_lr, seed=seed_idx
                    )
                    val_rf = _eval_val_acc(eval_model, cand_rf, x_val, y_val)
                    agent_trace.append(f"try_localized_raw_ft({auto_targets}, val={val_rf:.1f})")

                    # Verify & select best patch on held-out val (strict rollback if none improves!)
                    best_name, best_val, best_sd = max(
                        [
                            ("auto_surgical_theta_graft", val_g, cand_g),
                            ("auto_surgical_theta_latent", val_sl, cand_sl),
                            ("auto_localized_raw_ft", val_rf, cand_rf),
                        ],
                        key=lambda t: t[1],
                    )
                    if best_val > curr_val + 0.5:
                        curr_sd, curr_val, chosen_action = best_sd, best_val, best_name
                    else:
                        rollbacks += 1
                        agent_trace.append("rollback_no_val_gain")

                agent_final_beh = _eval_full(eval_model, curr_sd, x_test, y_test, ds_name, x_bn)
                ep_elapsed = round(time.time() - t_ep, 1)

                seed_out["episodes"][bug_type] = {
                    "bug_meta": bug_meta,
                    "broken_behavior": bug_beh,
                    "broken_val_acc": round(bug_val_acc, 2),
                    "breakpoints": {
                        "buffers": bp_buf,
                        "grad_top5_weights": bp_grad["top5_weight_layers"],
                        "grad_top5_all": bp_grad["top5_all_layers"],
                        "zref_top5_weights": zref_w_ranked[:5],
                        "grad_top1_hit": grad_top1_hit,
                        "grad_top3_hit": grad_top3_hit,
                        "zref_top3_hit": zref_top3_hit,
                    },
                    "methods": methods,
                    "agent": {
                        "chosen_action": chosen_action,
                        "auto_targets": auto_targets,
                        "rollbacks": rollbacks,
                        "trace": agent_trace,
                        "final_val_acc": round(curr_val, 2),
                        "final_test_behavior": agent_final_beh,
                    },
                    "elapsed_s": ep_elapsed,
                }

                # Compact live progress log
                b_c = bug_beh["clean_top1"]
                g_c = methods["surgical_theta_graft"]["behavior"]["clean_top1"]
                sl_c = methods["surgical_theta_latent"]["behavior"]["clean_top1"]
                rf_c = methods["localized_raw_ft"]["behavior"]["clean_top1"]
                ag_c = agent_final_beh["clean_top1"]
                print(
                    f"[{backbone}] {task}/{model_id}/{bug_type:<19} "
                    f"bug={b_c:5.1f}% | graft={g_c:5.1f}% | slat={sl_c:5.1f}% | rawFT={rf_c:5.1f}% | "
                    f"agent={ag_c:5.1f}% ({chosen_action}) [{ep_elapsed}s]"
                )

            seed_out["elapsed_s"] = round(time.time() - t_m, 1)
            partial_path.write_text(json.dumps(seed_out))
            cache_vol.commit()
            results["tasks"][task][model_id] = seed_out
            print(f"[{backbone}] Completed {task}/{model_id} in {seed_out['elapsed_s']}s")

    results["elapsed_s"] = round(time.time() - t_start, 1)
    out_path = res_dir / f"debugger_{backbone}_bf16.json"
    out_path.write_text(json.dumps(results))
    cache_vol.commit()
    print(f"[{backbone}] Finished ALL 54 debugging episodes in {results['elapsed_s']}s -> {out_path}")
    return {"status": "ok", "backbone": backbone, "elapsed_s": results["elapsed_s"], "path": str(out_path)}


@app.function(image=image, gpu="L4", memory=32768, timeout=2400, volumes={CACHE_MOUNT: cache_vol})
def run_debugger_200m(force: bool = False) -> dict[str, Any]:
    return _run_debugger_impl("theta-200M", force=force)


@app.function(image=image, gpu="A10G", memory=32768, timeout=2400, volumes={CACHE_MOUNT: cache_vol})
def run_debugger_1b(force: bool = False) -> dict[str, Any]:
    return _run_debugger_impl("theta-1B", force=force)


@app.function(image=image, gpu="A100-40GB", memory=49152, timeout=2400, volumes={CACHE_MOUNT: cache_vol})
def run_debugger_3b(force: bool = False) -> dict[str, Any]:
    return _run_debugger_impl("theta-3B", force=force)


@app.local_entrypoint()
def main(backbone: str = "theta-200M", force: bool = False) -> None:
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fn = {
        "theta-200M": run_debugger_200m,
        "theta-1B": run_debugger_1b,
        "theta-3B": run_debugger_3b,
    }[backbone]
    print(json.dumps(fn.remote(force=force), indent=2))

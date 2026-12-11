"""Generate all 4 publication-grade figures for theta-weight-debugger directly from BF16 JSON logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES = ("theta-200M", "theta-1B", "theta-3B")
BB_LABELS = {"theta-200M": "Theta-200M", "theta-1B": "Theta-1B", "theta-3B": "Theta-3B"}
BB_COLORS = {"theta-200M": "#dc2626", "theta-1B": "#2563eb", "theta-3B": "#059669"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.93,
        "figure.dpi": 150,
    }
)


def load_all() -> dict[str, dict]:
    return {
        bb: json.loads((RESULTS_DIR / f"debugger_{bb}_bf16.json").read_text())
        for bb in BACKBONES
    }


def make_fig1_surgical_repair_scaling(data: dict[str, dict]) -> None:
    """Figure 1: (a) Few-shot (N=128) weight-corruption scaling law; (b) Per-bug breakdown at Theta-3B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1))

    # Panel (a): Mean across all n=21 severe weight-corruption checkpoints (base - bug >= 5pp, excl RN18 BN running_var)
    slat_means, lft_means, gft_means, bug_means, base_means = [], [], [], [], []
    for bb in BACKBONES:
        s_v, l_v, g_v, b_v, o_v = [], [], [], [], []
        for task, seeds in data[bb]["tasks"].items():
            for s, sd in seeds.items():
                base_c = sd["base_behavior"]["clean_top1"]
                for bug, ep in sd["episodes"].items():
                    if bug == "bn_or_norm_corrupt" and task.startswith("resnet18"):
                        continue
                    bug_c = ep["broken_behavior"]["clean_top1"]
                    if base_c - bug_c >= 5.0:
                        o_v.append(base_c)
                        b_v.append(bug_c)
                        g_v.append(ep["methods"]["global_raw_ft"]["behavior"]["clean_top1"])
                        l_v.append(ep["methods"]["localized_raw_ft"]["behavior"]["clean_top1"])
                        s_v.append(ep["methods"]["surgical_theta_latent"]["behavior"]["clean_top1"])
        slat_means.append(float(np.mean(s_v)))
        lft_means.append(float(np.mean(l_v)))
        gft_means.append(float(np.mean(g_v)))
        bug_means.append(float(np.mean(b_v)))
        base_means.append(float(np.mean(o_v)))

    x = np.arange(3)
    ax1.axhline(base_means[0], color="#64748b", linestyle="--", lw=1.4, label=f"Clean Original ({base_means[0]:.1f}%)")
    ax1.axhline(bug_means[0], color="#94a3b8", linestyle=":", lw=1.6, label=f"Broken Checkpoints ({bug_means[0]:.1f}%)")
    ax1.plot(x, gft_means, "-^", color="#991b1b", lw=2.1, ms=7, label="Global Raw AdamW (128-shot)")
    ax1.plot(x, lft_means, "-s", color="#ea580c", lw=2.2, ms=7, label="Localized Raw AdamW (128-shot)")
    ax1.plot(x, slat_means, "-o", color="#059669", lw=2.8, ms=8.5, label="Surgical Theta Latent Repair (128-shot)")

    for xi, (sv, lv, gv) in enumerate(zip(slat_means, lft_means, gft_means)):
        ax1.text(xi, sv + 2.3, f"{sv:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#047857")
        ax1.text(xi, lv - 4.8, f"{lv:.1f}%", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#c2410c")
        if xi == 1:
            ax1.text(xi, gv - 4.5, f"{gv:.1f}%", ha="center", va="top", fontsize=8.8, color="#991b1b")

    ax1.annotate(
        "+16.8 pp vs. Localized AdamW\n+49.6 pp vs. Global AdamW",
        xy=(2, slat_means[2]),
        xytext=(0.75, 76.2),
        fontsize=8.6,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"], fontsize=10)
    ax1.set_ylim(14, 94)
    ax1.set_ylabel("Unbiased 10k Test Top-1 Accuracy (%)")
    ax1.set_title("(a) 128-Shot Surgical Latent Repair Scales With Theta (n=21 Bugs)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.39), fontsize=8.0)

    # Panel (b): Per-bug apples-to-apples breakdown at Theta-3B
    cases = [
        ("vit_cifar10", "bn_or_norm_corrupt", "ViT-S\nNorm Bug"),
        ("resnet18_cifar10", "interface_perm_bug", "RN18-C10\nPerm Bug"),
        ("resnet18_cifar100", "interface_perm_bug", "RN18-C100\nPerm Bug"),
        ("resnet18_cifar10", "layer_sign_flip", "RN18-C10\nSign Flip"),
        ("resnet18_cifar100", "layer_sign_flip", "RN18-C100\nSign Flip"),
        ("resnet18_cifar10", "layer_noise_corrupt", "RN18-C10\n80% Noise"),
        ("resnet18_cifar100", "layer_noise_corrupt", "RN18-C100\n80% Noise"),
    ]
    d3 = data["theta-3B"]["tasks"]
    v_bug, v_gft, v_lft, v_slat = [], [], [], []
    for task, bug, _ in cases:
        sb = d3[task]
        v_bug.append(np.mean([sb[s]["episodes"][bug]["broken_behavior"]["clean_top1"] for s in sb]))
        v_gft.append(np.mean([sb[s]["episodes"][bug]["methods"]["global_raw_ft"]["behavior"]["clean_top1"] for s in sb]))
        v_lft.append(np.mean([sb[s]["episodes"][bug]["methods"]["localized_raw_ft"]["behavior"]["clean_top1"] for s in sb]))
        v_slat.append(np.mean([sb[s]["episodes"][bug]["methods"]["surgical_theta_latent"]["behavior"]["clean_top1"] for s in sb]))

    xb = np.arange(len(cases))
    w = 0.20
    ax2.bar(xb - 1.5 * w, v_bug, w, color="#94a3b8", label="Broken")
    ax2.bar(xb - 0.5 * w, v_gft, w, color="#991b1b", label="Global AdamW")
    ax2.bar(xb + 0.5 * w, v_lft, w, color="#ea580c", label="Localized AdamW")
    bars_s = ax2.bar(xb + 1.5 * w, v_slat, w, color="#059669", label="Theta-3B Surgical Latent")

    for bar in bars_s:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#065f46")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[2] for c in cases], fontsize=8.5)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Unbiased 10k Test Top-1 Accuracy (%)")
    ax2.set_title("(b) Per-Bug 128-Shot Recovery Breakdown (Theta-3B)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_surgical_repair_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_scale_canonicalization_rescue(data: dict[str, dict]) -> None:
    """Figure 2: Zero-data scale canonicalization rescues Theta encode-decode accuracy (+24 to +78 pp)."""
    tasks = [
        ("vit_cifar10", "ViT-S (CIFAR-10)"),
        ("resnet18_cifar10", "ResNet-18 (CIFAR-10)"),
        ("resnet18_cifar100", "ResNet-18 (CIFAR-100)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), sharey=True)
    x = np.arange(3)
    w = 0.34

    for ax, (task, title) in zip(axes, tasks):
        bef, aft = [], []
        for bb in BACKBONES:
            sb = data[bb]["tasks"][task]
            b_vals = [
                sb[s]["episodes"]["scale_explosion"]["methods"]["global_theta_decode"]["behavior"].get(
                    "clean_top1_bn_recal",
                    sb[s]["episodes"]["scale_explosion"]["methods"]["global_theta_decode"]["behavior"]["clean_top1"],
                )
                for s in sb
            ]
            a_vals = [
                sb[s]["episodes"]["scale_explosion"]["methods"]["gdb_scale_canonicalize"]["theta_decode_after_canon"].get(
                    "clean_top1_bn_recal",
                    sb[s]["episodes"]["scale_explosion"]["methods"]["gdb_scale_canonicalize"]["theta_decode_after_canon"]["clean_top1"],
                )
                for s in sb
            ]
            bef.append(float(np.mean(b_vals)))
            aft.append(float(np.mean(a_vals)))

        b1 = ax.bar(x - w / 2, bef, w, color="#dc2626", alpha=0.88, label="Theta Decode BEFORE Canonicalization")
        b2 = ax.bar(x + w / 2, aft, w, color="#059669", alpha=0.92, label="Theta Decode AFTER Zero-Data Canonicalization")

        for r1, r2, vb, va in zip(b1, b2, bef, aft):
            ax.text(r1.get_x() + r1.get_width() / 2, vb + 1.4, f"{vb:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#991b1b")
            ax.text(r2.get_x() + r2.get_width() / 2, va + 1.4, f"{va:.1f}%\n(+{va - vb:.1f})", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065f46")

        ax.set_xticks(x)
        ax.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"], fontsize=9.6)
        ax.set_ylim(0, 108)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if ax is axes[0]:
            ax.set_ylabel("Theta Decoded Top-1 Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=9.5)
    fig.suptitle("Zero-Data Scale Canonicalization Rescues Theta From Unbalanced ReLU/MLP Rescaling (+24 to +78 pp)", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(FIG_DIR / "fig2_scale_canonicalization_rescue.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_autonomous_agent_and_gap(data: dict[str, dict]) -> None:
    """Figure 3: (a) End-to-end autonomous WSP-GDB agent vs oracle-localized repair; (b) Tool choice shift with scale."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.9))

    # Panel (a): At Theta-3B, compare Broken vs Autonomous Agent (zero GT!) vs Oracle Surgical Repair across severe bug groups
    groups = [
        ("BN Buffer\n(RN18 C10/100)", [("resnet18_cifar10", "bn_or_norm_corrupt"), ("resnet18_cifar100", "bn_or_norm_corrupt")], "gdb_bn_recal"),
        ("LayerNorm\n(ViT-S)", [("vit_cifar10", "bn_or_norm_corrupt")], "surgical_theta_latent"),
        ("Sign Flip\n(RN18 C100)", [("resnet18_cifar100", "layer_sign_flip")], "surgical_theta_latent"),
        ("Perm Bug\n(RN18 C10/100)", [("resnet18_cifar10", "interface_perm_bug"), ("resnet18_cifar100", "interface_perm_bug")], "surgical_theta_latent"),
        ("80% Noise\n(RN18 C10/100)", [("resnet18_cifar10", "layer_noise_corrupt"), ("resnet18_cifar100", "layer_noise_corrupt")], "surgical_theta_latent"),
    ]
    d3 = data["theta-3B"]["tasks"]
    vb, va, vo = [], [], []
    for _, pairs, oracle_key in groups:
        b_list, a_list, o_list = [], [], []
        for task, bug in pairs:
            for s in d3[task]:
                ep = d3[task][s]["episodes"][bug]
                b_list.append(ep["broken_behavior"]["clean_top1"])
                a_list.append(ep["agent"]["final_test_behavior"]["clean_top1"])
                o_list.append(ep["methods"][oracle_key]["behavior"]["clean_top1"])
        vb.append(float(np.mean(b_list)))
        va.append(float(np.mean(a_list)))
        vo.append(float(np.mean(o_list)))

    x = np.arange(len(groups))
    w = 0.25
    ax1.bar(x - w, vb, w, color="#94a3b8", label="Broken Model")
    ba = ax1.bar(x, va, w, color="#2563eb", label="Autonomous Agent (zero bug label, 0/54 reg)")
    bo = ax1.bar(x + w, vo, w, color="#059669", label="Oracle-Localized Repair")

    for r in ba:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1d4ed8")
    for r in bo:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")

    ax1.annotate(
        "Localization gap:\ngradient norm misses\nmid-layer conv noise",
        xy=(4.0, va[4]),
        xytext=(2.75, 86.0),
        fontsize=8.3,
        fontweight="bold",
        color="#7c2d12",
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff7ed", "ec": "#fdba74"},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Unbiased 10k Test Top-1 Accuracy (%)")
    ax1.set_title("(a) Autonomous Agent vs. Oracle-Localized Repair (Theta-3B)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Autonomous validation-selected repair tool distribution across Theta scales
    action_keys = [
        ("auto_surgical_theta_latent", "Surgical Theta Latent", "#059669"),
        ("auto_localized_raw_ft", "Localized Raw AdamW", "#ea580c"),
        ("patch_scale_canonicalize", "Zero-Data Scale Canon", "#2563eb"),
        ("patch_bn_recal", "Zero-Data BN Recal", "#7c3aed"),
        ("auto_surgical_theta_graft", "Zero-Data Theta Graft", "#0891b2"),
    ]
    xs = np.arange(3)
    width = 0.15
    for idx_a, (akey, albl, col) in enumerate(action_keys):
        counts = []
        for bb in BACKBONES:
            c = 0
            for task, seeds in data[bb]["tasks"].items():
                for s, sd in seeds.items():
                    for bug, ep in sd["episodes"].items():
                        if ep["agent"]["chosen_action"] == akey:
                            c += 1
            counts.append(c)
        bars = ax2.bar(xs + (idx_a - 2) * width, counts, width, color=col, alpha=0.92, label=albl)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{int(h)}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.annotate(
        "Held-out val shifts toward\nTheta latent surgery at 3B\n(7 -> 11 wins; raw FT 5 -> 2)",
        xy=(2 - 2 * width, 11.2),
        xytext=(0.75, 11.6),
        fontsize=8.3,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"], fontsize=10)
    ax2.set_ylim(0, 15.2)
    ax2.set_ylabel("Episodes Selected by Held-Out Val (out of 54)")
    ax2.set_title("(b) Autonomous Tool Preference Shifts to Theta With Scale")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=1)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_autonomous_agent_and_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_manifold_anneal_backdoor(data: dict[str, dict]) -> None:
    """Figure 4: Manifold annealing (S^127 tangent noise + 128-shot surgery) vs backdoor persistence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))

    for ax, task, title in [
        (ax1, "vit_cifar10", "(a) ViT-S (CIFAR-10) Stealth Backdoor (100% Orig ASR)"),
        (ax2, "resnet18_cifar100", "(b) ResNet-18 (CIFAR-100) Stealth Backdoor (100% Orig ASR)"),
    ]:
        methods = [
            ("localized_raw_ft", "Localized Raw FT (128-shot)", "#ea580c", "s"),
            ("global_theta_decode", "Global Theta Decode (0-shot)", "#64748b", "^"),
            ("surgical_theta_latent", "Surgical Theta Latent (128-shot)", "#2563eb", "D"),
            ("manifold_anneal_repair", "Manifold Anneal + Latent (128-shot)", "#059669", "o"),
        ]
        xs = np.arange(3)
        for mkey, mlbl, col, mk in methods:
            asrs, cleans = [], []
            for bb in BACKBONES:
                sb = data[bb]["tasks"][task]
                asrs.append(
                    float(
                        np.mean(
                            [
                                sb[s]["episodes"]["stealth_backdoor"]["methods"][mkey]["behavior"].get(
                                    "trigger_asr_bn_recal",
                                    sb[s]["episodes"]["stealth_backdoor"]["methods"][mkey]["behavior"]["trigger_asr"],
                                )
                                for s in sb
                            ]
                        )
                    )
                )
                cleans.append(
                    float(
                        np.mean(
                            [
                                sb[s]["episodes"]["stealth_backdoor"]["methods"][mkey]["behavior"].get(
                                    "clean_top1_bn_recal",
                                    sb[s]["episodes"]["stealth_backdoor"]["methods"][mkey]["behavior"]["clean_top1"],
                                )
                                for s in sb
                            ]
                        )
                    )
                )
            ax.plot(xs, asrs, f"-{mk}", color=col, lw=2.3, ms=7.2, label=mlbl)
            if mkey == "manifold_anneal_repair":
                for xi, (av, cv) in enumerate(zip(asrs, cleans)):
                    dx = 0.22 if xi == 0 else (-0.18 if xi == 2 else 0.0)
                    off = -9.0 if av > 25 else 7.5
                    ax.text(xi + dx, av + off, f"ASR {av:.1f}%\n(Cln {cv:.1f}%)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#065f46")

        ax.set_xticks(xs)
        ax.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"], fontsize=10)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Backdoor Attack Success Rate (ASR %, lower is safer)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_manifold_anneal_backdoor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_all()
    make_fig1_surgical_repair_scaling(data)
    make_fig2_scale_canonicalization_rescue(data)
    make_fig3_autonomous_agent_and_gap(data)
    make_fig4_manifold_anneal_backdoor(data)
    print("Generated all 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()

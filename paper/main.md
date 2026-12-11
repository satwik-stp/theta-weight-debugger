# Weight-Space Debugging and Surgical Latent Repair in Theta: Few-Shot Fault Recovery, Scale Canonicalization, and Autonomous Agents from 200M to 3B

**Satwik Srimath** — Independent Researcher  
Code & Data: [github.com/satwik-stp/theta-weight-debugger](https://github.com/satwik-stp/theta-weight-debugger)  
Built on [Theta](https://github.com/weightspacelabs/theta) by [Weight Space Labs](https://weightspacelabs.ai/theta/)

---

## Abstract

When a neural network checkpoint breaks in deployment—from corrupted normalization statistics, Rowhammer bit-flips, noisy/truncated layers, unbalanced rescaling, channel-sharding mismatches, or supply-chain backdoors—naive few-shot fine-tuning overfits severely and global weight-space autoencoding degrades healthy layers. We present a tool-augmented **Weight-Space Debugger** built on **Theta** (`theta-200M`, `theta-1B`, `theta-3B`) centered on **window-sliced differentiable surgical latent repair**: decoding and backpropagating strictly through the minimal subset of Theta windows covering a localized broken layer via `torch.func.functional_call`, keeping 99% of untouched weights bit-exact while projecting updates onto Theta's Gaussian shell $\mathbb{S}^{127}(\sqrt{128})$.

Across **162 debugging episodes** (3 unseen architectures × 3 seeds × 6 realistic bug classes × 3 Theta scales), we establish four findings:

1. **128-Shot Surgical Latent Repair Scaling Law:** Across all $n=21$ severely degraded weight-corruption checkpoints using only **128 labeled images** (`1.28/class` on CIFAR-100) and 40 steps, global AdamW fine-tuning regresses (`36.3% → 24.0%`) and localized raw AdamW reaches `56.8–60.8%`, whereas surgical shell-constrained Theta latent repair scales monotonically from **`59.7%` (`200M`) → `67.8%` (`1B`) → `73.5%` (`3B`)** (**`+16.8 pp`** over localized raw AdamW; **`+49.6 pp`** over global AdamW). Notably, on ViT-S LayerNorm corruption (`3.0%` broken), raw localized AdamW stays stuck at `3.0%` while Theta latent surgery jumps straight to **`83.0%`**; on CIFAR-100 scrambled channel interfaces (`6.5%` broken, zero reference model), `Theta-3B` jumps to **`65.6%`** (`+46.0 pp` over `Theta-200M`).
2. **Zero-Data Scale Canonicalization Rescue (`+24.2` to `+77.8 pp`):** A 1ms geometric-mean scale canonicalization tool completely resolves Theta's collapse on unbalanced ReLU/MLP positive rescaling across all 9 architecture–scale pairs (e.g., `ResNet-18 C10` at `3B`: `10.6% → 88.4%`, **`+77.8 pp`**; `ResNet-18 C100` at `3B`: `1.1% → 61.8%`, **`+60.6 pp`**; `ViT-S` at `3B`: `21.8% → 75.0%`, **`+53.2 pp`**).
3. **Autonomous GDB Agent (`0/162` Regressions) & Localization Bottleneck:** An end-to-end Observe → Breakpoint → Patch → Verify agent with zero ground-truth bug labels achieves **100% rollback safety**, **`+37.0 pp`** mean recovery on all 27 severe bugs (`28.2% → 65.2%`), and autonomously shifts preference toward `surgical_theta_latent` (`7 → 11` wins at `3B`, raw AdamW `5 → 2`)—while quantifying a ~20 pp localization gap from gradient-norm breakpoints missing mid-layer conv noise.
4. **Manifold Annealing Boundaries on Backdoors:** Tangent-noise annealing on $\mathbb{S}^{127}(\sqrt{128})$ plus 128-shot clean latent surgery slashes ViT-S BadNets ASR from `100% → 17.4%` at `200M` (`70.5%` at `1B`) and ResNet-18 C100 ASR to `33.6%` at `200M`, while honestly demonstrating that localized interface surgery cannot erase full-network triggers once Theta reaches `3B` (`91.5%–100%` ASR).

---

## 1. Few-Shot Surgical Latent Repair Scaling Law

![128-shot surgical latent repair scaling law and per-bug breakdown](../docs/figures/fig1_surgical_repair_scaling.png)

| Task | Bug Class | Broken | Global FT | Local FT | Theta-200M SLat | Theta-1B SLat | Theta-3B SLat |
|---|---|---:|---:|---:|---:|---:|---:|
| `ViT-S` C10 | `bn_or_norm_corrupt` | 3.0% | 45.4% | 3.0% | **83.8%** | 82.1% | 83.0% |
| `RN18` C10 | `interface_perm_bug` | 37.4% | 21.0% | 50.1% | 39.6% | 52.3% | **60.1%** |
| `RN18` C100 | `interface_perm_bug` | 6.5% | 16.3% | 64.1% | 19.6% | 44.1% | **65.6%** |
| `RN18` C10 | `layer_sign_flip` | 80.0% | 30.2% | 81.6% | 63.0% | 81.1% | **85.1%** |
| `RN18` C100 | `layer_sign_flip` | 13.8% | 18.5% | 64.5% | 63.6% | 63.9% | **64.6%** |
| `RN18` C10 | `layer_noise_corrupt` | 56.0% | 25.9% | 83.4% | 77.6% | 80.5% | **84.9%** |
| `RN18` C100 | `layer_noise_corrupt` | 57.2% | 12.2% | 70.6% | 70.3% | 70.7% | **71.4%** |
| **Mean ($n=21$ severe weight bugs)** | | **36.3%** | **24.0%** | **59.1%** | **59.7%** | **67.8%** | **73.5%** |

---

## 2. Zero-Data Scale Canonicalization Rescue

![Zero-data scale canonicalization rescues Theta encode-decode accuracy](../docs/figures/fig2_scale_canonicalization_rescue.png)

---

## 3. Autonomous GDB Agent & Tool Selection Shift

![Autonomous GDB agent performance and validation-driven tool shift](../docs/figures/fig3_autonomous_agent_and_gap.png)

---

## 4. Manifold Annealing on Stealth Backdoors

![Manifold annealing vs distributed backdoor persistence](../docs/figures/fig4_manifold_anneal_backdoor.png)

---

## Citation

Please cite **Weight Space Labs' Theta** alongside this repository:

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}
```

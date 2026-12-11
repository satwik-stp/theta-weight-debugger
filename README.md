# Weight-Space Debugging and Surgical Latent Repair in Theta

Tool-augmented **weight-space debugging**, **window-sliced differentiable surgical latent repair**, **zero-data scale canonicalization**, and **autonomous rollback-safe repair agents** built on **Theta-200M**, **Theta-1B**, and **Theta-3B** by [Weight Space Labs](https://weightspacelabs.ai/theta/).

- **Author:** Satwik Srimath (Independent Researcher)
- **Interactive Project Page:** [satwik-stp.github.io/theta-weight-debugger](https://satwik-stp.github.io/theta-weight-debugger/)
- **Paper:** [paper/main.md](paper/main.md) · [paper/main.tex](paper/main.tex) · [paper/references.bib](paper/references.bib)
- **Built on:** [weightspacelabs/theta](https://github.com/weightspacelabs/theta) · [Evaluation Model Zoos](https://huggingface.co/collections/weightspacelabs/eval-model-zoos)

---

## Headline Results (162 Debugging Episodes Across 200M, 1B, and 3B)

1. **128-Shot Surgical Shell-Constrained Latent Repair Scales Monotonically (`+16.8 pp` over Localized Raw AdamW):**
   - Decoding and backpropagating strictly through the minimal subset of Theta windows overlapping a localized broken layer (`WindowLayerIndex` + `torch.func.functional_call`) keeps 99% of untouched parameters bit-exact while projecting updates onto $\mathbb{S}^{127}(\sqrt{128})$.
   - Across all $n=21$ severely degraded weight-corruption checkpoints (`36.3%` broken mean) using just **128 labeled images** (`1.28/class` on CIFAR-100) and 40 steps:
     - Global 128-shot AdamW regresses to **`24.0%`** (`−12.3 pp`).
     - Localized 128-shot raw AdamW reaches **`56.8%–60.8%`**.
     - **Surgical Theta Latent Repair** scales **`59.7%` (`200M`) → `67.8%` (`1B`) → `73.5%` (`3B`)** (`+16.8 pp` over localized AdamW; `+49.6 pp` over global AdamW).
   - Standout wins: **ViT-S LayerNorm corruption** (`3.0% → 83.0%`, where localized raw AdamW stays trapped at `3.0%`); **ResNet-18 CIFAR-100 scrambled channel interface** (`6.5% → 65.6%` with zero reference model and 1.28 images/class, `+46.0 pp` above `200M`); **ResNet-18 CIFAR-10 scrambled interface** (`37.4% → 60.1%`, `+10.0 pp` above localized raw AdamW).
2. **Zero-Data Scale Canonicalization Rescues Theta (`+24.2` to `+77.8 pp` Across 9/9 Pairs):**
   - A 1ms zero-data geometric-mean channel-scale canonicalizer (`tool_patch_scale_canonicalize`) resolves Theta's collapse under unbalanced ReLU/MLP positive rescaling across every architecture and scale (`ResNet-18 C10` at `3B`: `10.6% → 88.4%`; `ResNet-18 C100` at `3B`: `1.1% → 61.8%`; `ViT-S` at `3B`: `21.8% → 75.0%`).
3. **Autonomous Rollback-Safe GDB Agent (`0/162` Regressions):**
   - With zero ground-truth bug labels and a disjoint 128-image validation gate, the autonomous Observe → Breakpoint → Patch → Verify agent achieves **100% rollback safety**, recovers **`+37.0 pp`** mean accuracy across all 27 severe bugs (`28.2% → 65.2%`), and autonomously shifts its validation-selected repair tool from localized raw AdamW (`5 → 2`) to **surgical Theta latent repair (`7 → 11` wins at `3B`)**.
4. **Manifold Annealing Boundaries on Backdoors:**
   - Tangent-noise annealing on $\mathbb{S}^{127}(\sqrt{128})$ + 128-shot clean latent surgery cuts ViT-S BadNets ASR from `100% → 17.4%` at `200M` (`70.5%` at `1B`) and ResNet-18 C100 ASR to `33.6%` at `200M`, while confirming that distributed full-network triggers still survive localized interface repair at `Theta-3B` (`91.5%–100%` ASR).

---

## Repository Structure

```text
theta-weight-debugger/
├── src/theta_debugger/
│   ├── debugger.py       # WindowLayerIndex, 6 bug injectors, GDB breakpoints, surgical latent repair, canonicalizer
│   ├── forensics.py      # TokenLayerMapper, zero-ref surprise, clean/ASR evaluation
│   ├── symmetries.py     # Exact ResNet-18 & ViT-S permutations, Git Re-Basin, ReLU positive scaling
│   ├── cfg.py            # FastDetokenizer & internal decoder hook
│   ├── zoo.py            # Eval-zoo loaders & CIFAR-10/100 utilities
│   └── run_modal.py      # Reproducible Modal GPU runner (54 episodes per Theta backbone)
├── scripts/
│   └── make_figures.py   # Regenerates all 4 publication figures from results/*.json
├── results/
│   ├── debugger_theta-200M_bf16.json
│   ├── debugger_theta-1B_bf16.json
│   └── debugger_theta-3B_bf16.json
├── paper/
│   ├── main.tex
│   ├── main.md
│   └── references.bib
└── docs/
    ├── index.html
    └── figures/
```

---

## Reproducing Results

### Regenerate All Figures Locally from Saved Results

```bash
pip install matplotlib numpy
python scripts/make_figures.py
```

### Run Full 54-Episode GPU Sweeps (Optional)

```bash
modal run --detach src/theta_debugger/run_modal.py --backbone theta-200M
modal run --detach src/theta_debugger/run_modal.py --backbone theta-1B
modal run --detach src/theta_debugger/run_modal.py --backbone theta-3B
```

---

## Citation

If you use this codebase or findings, please cite **Weight Space Labs' Theta** alongside this repository:

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}

@misc{srimath2026thetadebugger,
  author = {Srimath, Satwik},
  title  = {Weight-Space Debugging and Surgical Latent Repair in Theta},
  year   = {2026},
  url    = {https://github.com/satwik-stp/theta-weight-debugger}
}
```

## License

Released under the [MIT License](LICENSE).

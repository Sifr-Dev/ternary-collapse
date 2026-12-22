# ternary-collapse

1.58-bit (`{-1, 0, +1}`) ternary quantization-aware training telemetry harness plus a
controlled ablation study comparing unshared dense layers (MLP-4L, `BitLinear`) with
spatially shared 3x3 ternary convolutions (VGG-11, `BitConv2d`) on CIFAR-10 and
Fashion-MNIST, with exact `3^9` combinatorial filter-collapse telemetry against a
matched-sparsity analytical null model.

## Reproduction

Week 1 training (requires CUDA) and the TA-submission export:

```bash
uv sync
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.cuda.get_device_name(0), torch.__version__)"
uv run pytest -v
uv run python scripts/run_sweep.py --suite week1_all --seed 42 --smoke
uv run python scripts/run_sweep.py --suite week1_all --seed 42 --resume
```

Phase 2 paper release (CPU-only; reads the committed checkpoints/receipts):

```bash
# Recompute the 3^9 / D4 / entropy / null-model collapse telemetry from the
# saved checkpoints, with slice-bootstrap CIs and parametric-bootstrap p-values.
uv run python scripts/phase2_telemetry.py --bootstrap 1000 --param 1000
# Regenerate every paper figure (vector PDF) and LaTeX table from the receipts.
uv run python scripts/make_paper_figures.py
# Compile the paper (zero errors, zero undefined references, zero overfull hboxes).
(cd paper && latexmk -pdf main.tex)
```

The heavy multi-seed GPU confirmation runs are a documented gap (not run inline;
the Kaggle GPU is owned by another agent tonight). To fill them on a free GPU:

```bash
uv run python scripts/run_multiseed.py --seeds 0,1,2   # 36 runs; see PHASE2_GAP_CHECKLIST.md
```

## Verified Week 1 results (seed 42, from `results/**/summary.json`)

**MLP: cifar10**

| rung | Val Acc | Δ vs prev (pp) | ECE | eRank | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| m0_baseline | 0.5477 | n/a | 0.0289 | 151.3 | 109 |
| m1_init_norm | 0.5355 | -1.22 | 0.3138 | 369.6 | 109 |
| m2_batchnorm | 0.5385 | +0.30 | 0.2863 | 452.6 | 111 |
| m3_reg | 0.5685 | +3.00 | 0.0676 | 379.1 | 126 |
| m4_adamw_cosine | 0.6120 | +4.35 | 0.2353 | 326.3 | 164 |
| m5_aug_smooth_fp32_peak | 0.6165 | +0.45 | 0.0612 | 305.0 | 164 |
| m6_b158_naive | 0.5940 | -2.25 | 0.0507 | 304.1 | 205 |
| m7_b158_stabilized | 0.6297 | +3.57 | 0.0167 | 356.9 | 170 |

**MLP: fmnist**

| rung | Val Acc | Δ vs prev (pp) | ECE | eRank | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| m0_baseline | 0.8643 | n/a | 0.0113 | 40.8 | 90 |
| m1_init_norm | 0.8903 | +2.60 | 0.0385 | 301.7 | 90 |
| m2_batchnorm | 0.8902 | -0.01 | 0.0506 | 420.3 | 90 |
| m3_reg | 0.8801 | -1.01 | 0.0125 | 316.3 | 97 |
| m4_adamw_cosine | 0.9114 | +3.13 | 0.0484 | 212.6 | 118 |
| m5_aug_smooth_fp32_peak | 0.8944 | -1.70 | 0.0609 | 193.6 | 118 |
| m6_b158_naive | 0.8890 | -0.54 | 0.0592 | 192.6 | 132 |
| m7_b158_stabilized | 0.8992 | +1.02 | 0.0312 | 235.2 | 135 |

**VGG11: cifar10**

| rung | Val Acc | Δ vs prev (pp) | ECE | eRank | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| v0_baseline | 0.1622 | n/a | 0.0534 | 37.1 | 288 |
| v1_init_norm | 0.7148 | +55.26 | 0.2245 | 241.4 | 287 |
| v2_batchnorm | 0.6897 | -2.51 | 0.2015 | 411.6 | 364 |
| v3_reg | 0.7045 | +1.48 | 0.1822 | 391.2 | 401 |
| v4_optim_cosine | 0.8564 | +15.19 | 0.0936 | 40.6 | 405 |
| v5_aug_smooth_fp32_peak | 0.9211 | +6.47 | 0.0693 | 53.2 | 402 |
| v6_b158_naive | 0.9059 | -1.52 | 0.0671 | 63.6 | 522 |
| v7_b158_stabilized | 0.9096 | +0.37 | 0.0623 | 94.9 | 599 |

**VGG11: fmnist**

| rung | Val Acc | Δ vs prev (pp) | ECE | eRank | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| v0_baseline | 0.1236 | n/a | 0.0002 | 68.9 | 250 |
| v1_init_norm | 0.9173 | +79.37 | 0.0565 | 91.5 | 250 |
| v2_batchnorm | 0.9040 | -1.33 | 0.0696 | 368.5 | 307 |
| v3_reg | 0.9089 | +0.49 | 0.0629 | 344.3 | 344 |
| v4_optim_cosine | 0.9336 | +2.47 | 0.0515 | 38.1 | 424 |
| v5_aug_smooth_fp32_peak | 0.9451 | +1.15 | 0.0692 | 59.9 | 385 |
| v6_b158_naive | 0.9402 | -0.49 | 0.0700 | 61.9 | 502 |
| v7_b158_stabilized | 0.9444 | +0.42 | 0.0739 | 66.3 | 520 |

**Quantized rungs: ternary collapse (layer-mean, final epoch)**

| dataset | run | unique_raw | E[U_null] | ΔH_struct | collapse_ratio | SFR | CI |
|---|---|---:|---:|---:|---:|---:|---:|
| cifar10 | m6_b158_naive | 12539.2 | 14359.5 | 2.271 | 0.905 | 5.08e-05 | 6.36e-08 |
| cifar10 | m7_b158_stabilized | 19134.0 | 19133.8 | 0.198 | 1.000 | 0.00e+00 | 0.00e+00 |
| cifar10 | v6_b158_naive | 11886.6 | 13292.5 | 1.871 | 0.877 | 1.19e-04 | 2.34e-05 |
| cifar10 | v7_b158_stabilized | 15406.1 | 17145.1 | 0.892 | 0.878 | 0.00e+00 | 0.00e+00 |
| fmnist | m6_b158_naive | 13358.5 | 14154.0 | 1.664 | 0.958 | 1.32e-04 | 9.54e-08 |
| fmnist | m7_b158_stabilized | 19112.0 | 19117.6 | 0.198 | 1.000 | 0.00e+00 | 0.00e+00 |
| fmnist | v6_b158_naive | 12368.5 | 13191.4 | 1.870 | 0.941 | 1.50e-04 | 1.10e-06 |
| fmnist | v7_b158_stabilized | 16391.9 | 17137.9 | 0.633 | 0.947 | 6.06e-08 | 0.00e+00 |

Key findings: CIFAR-10 VGG-11 FP32 peak 0.9211; stabilized b1.58 VGG 0.9096 (CIFAR) / 0.9444 (Fashion-MNIST, at its 0.9451 FP32 peak); MLP stabilized b1.58 beats its FP32 peak on both datasets (0.6297 vs 0.6165 CIFAR; 0.8992 vs 0.8944 Fashion-MNIST). Note on v7: initial VGG runs collapsed (FMNIST 0.5911) due to an RMSNorm2d semantics bug (spatial-RMS instead of channel-axis dim=1); diagnosed via SFR telemetry freeze + single-variable diagnostics, fixed, regression-tested, and re-run; see git history.

## Phase 2: filter-collapse telemetry and paper release

The Phase 2 analysis (`scripts/phase2_telemetry.py`, CPU-only) reloads each
headline b1.58 checkpoint and recomputes the exact combinatorial telemetry
directly from the saved weights: `3^9` unique-pattern occupancy, D4 and D4Z2
orbit-equivalence counts, empirical entropies, effective support `2^H`, the
matched-sparsity analytical null model (`E[U_null]`, collapse ratio, structural
entropy deficit), and null-model statistical tests (slice-bootstrap 95% CIs,
parametric-bootstrap one-sided p-values, effect sizes). Receipts:
`results/phase2_telemetry.json` and `results/phase2_telemetry.csv` (46 layer
rows across the 8 headline runs).

Headline Phase 2 findings (single seed 42):

- Naive ternary training collapses filters well below the sparsity-matched
  i.i.d. null: layer-mean collapse ratio 0.90 (MLP) and 0.88 (VGG-11) on
  CIFAR-10, with every naive VGG conv layer at parametric-bootstrap p = 0.001.
  Collapse peaks in mid-depth conv layers (`features.4` ratio 0.71).
- The hysteresis-plus-pre-norm stabilisation removes the dense-MLP collapse
  (ratio 1.00, p = 0.26) but not the convolutional VGG collapse (ratio 0.88,
  p = 0.001): weight sharing changes how ternary quantisation interacts with
  pattern occupancy.

Paper: `paper/main.tex` (LaTeX article, 11 pages) compiles with zero errors,
zero undefined references/citations, and zero overfull hboxes. Every figure
(`paper/figures/*.pdf`) and table (`paper/tables/*.tex`) is generated by
`scripts/make_paper_figures.py` from the receipts; none is hand-edited. All
BibTeX entries are verified live against arXiv or the tech-report record
(`paper/CITATIONS_AUDIT.md`).

Reproducibility finding and fix: the committed training-time telemetry for the
STABILISED runs used the hysteresis `prev_q` buffer, which was registered
non-persistent in the code that produced the committed seed-42 checkpoints and
so was not saved in them. A checkpoint reloaded from those runs uses the
deterministic standard quantiser, so the naive runs reproduce the committed
telemetry exactly and the stabilised runs reproduce it to within a few
patterns per layer (the dead-zone effect). Both numbers are reported side by
side in `phase2_telemetry.json`. The `prev_q` / `_prev_q_initialized` buffers
are now registered persistent: any newly trained stabilised checkpoint
reproduces its training-time quantised filters bit-for-bit on reload
(proved by `tests/test_prev_q_persistence.py`; end-to-end check in
`results/phase2_prevq_verification.log`). The upcoming multi-seed runs
benefit from this fix.

Gaps and human-review items are listed in `PHASE2_GAP_CHECKLIST.md`: the 36
multi-seed GPU confirmation runs, the hysteresis-state caveat, and the absence
of any packed-ternary kernel ("packing" in the code is a theoretical size
estimate only, not a Triton/CUDA kernel).

Layout: `src/tcollapse/{quant,telemetry,models,engine,utils}`,
`configs/{datasets,week1_mlp,week1_vgg}`,
`scripts/{run_sweep,phase2_telemetry,make_paper_figures,run_multiseed}.py`,
`results/<dataset>/<family>/<run_id>/seed_<seed>/`, `paper/` (manuscript, figures,
tables, references, citations audit), `PHASE2_GAP_CHECKLIST.md`.
**Clever name, serious science:** *ternary-collapse*: how low can weights go? 1.58 bits, and exactly which 3×3 filters survive.

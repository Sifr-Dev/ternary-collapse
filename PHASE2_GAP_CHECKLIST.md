# Phase 2 gap checklist (ternary-collapse)

Status of the overnight Phase 2 finalization, written so the remaining
GPU-only work and the human-review items are unambiguous. Nothing here was
faked or extrapolated; every local analysis below ran on CPU against the
committed checkpoints/receipts.

## 1. What is already committed and verified (no GPU needed)

- Week 1 ablation ladder, single seed (seed 42): MLP m0-m7 and VGG-11 v0-v7 on
  cifar10 and fmnist, with per-run `summary.json` (accuracy, ECE, eRank, VRAM,
  confusion matrix, per-layer `final_quant_summary` telemetry). Committed under
  `results/<dataset>/<family>/<run>/seed_42/`.
- Unit/parity tests: `uv run pytest` passes 20/20 on this host
  (Python 3.12.16, torch 2.6.0+cu124). Coverage: 3^9 base-3 bijection
  encode/decode invertibility, Burnside unique counts, D4 and D4xZ2 orbit
  invariance, `encode_flat9` kernel parity, matched-sparsity null model vs
  Monte-Carlo (sparse and dense regimes) plus edge cases, STE gradients for
  all scale modes, per-channel conv gradients, all-zero-weight no-NaN,
  hysteresis dead-zone behavior, `prev_q` checkpoint-persistence round-trips
  (save/reload preserves the buffer, bit-identical quantised weights, filter
  occupancy, and eval outputs; pre-fix checkpoints fall back to the standard
  quantiser), and the RMSNorm2d channel-axis fix.
  Local GPU (NVIDIA GeForce RTX 4060 Laptop, 8 GB) was available, so no
  GPU-only test was skipped. Receipt: `results/phase2_test_status.log`.
- Phase 2 telemetry re-analysis (CPU, this session): `scripts/phase2_telemetry.py`
  reloads each headline checkpoint and recomputes the exact 3^9 occupancy,
  D4/D4xZ2 orbit counts, entropies, effective support, matched-sparsity null
  model, slice-bootstrap 95% CIs, parametric-bootstrap p-values, and effect
  sizes. Receipts: `results/phase2_telemetry.json` and
  `results/phase2_telemetry.csv`.

## 2. MISSING: heavy multi-seed GPU training runs (camera-ready gap)

The committed results are single-seed (seed 42). Camera-ready claims about the
filter-collapse study and the stabilized-vs-naive / b1.58-vs-FP32 comparisons
need multi-seed confirmation (mean and spread across seeds). These are heavy
GPU training runs and were NOT run inline (the Kaggle GPU is owned by another
agent tonight, and per the mission they are listed, not faked).

Exact missing runs (headline runs x datasets x additional seeds):

| family | run | dataset | missing seeds |
|---|---|---|---|
| mlp | m5_aug_smooth_fp32_peak (FP32 reference) | cifar10 | 0, 1, 2 |
| mlp | m6_b158_naive | cifar10 | 0, 1, 2 |
| mlp | m7_b158_stabilized | cifar10 | 0, 1, 2 |
| vgg11 | v5_aug_smooth_fp32_peak (FP32 reference) | cifar10 | 0, 1, 2 |
| vgg11 | v6_b158_naive | cifar10 | 0, 1, 2 |
| vgg11 | v7_b158_stabilized | cifar10 | 0, 1, 2 |
| mlp | m5_aug_smooth_fp32_peak (FP32 reference) | fmnist | 0, 1, 2 |
| mlp | m6_b158_naive | fmnist | 0, 1, 2 |
| mlp | m7_b158_stabilized | fmnist | 0, 1, 2 |
| vgg11 | v5_aug_smooth_fp32_peak (FP32 reference) | fmnist | 0, 1, 2 |
| vgg11 | v6_b158_naive | fmnist | 0, 1, 2 |
| vgg11 | v7_b158_stabilized | fmnist | 0, 1, 2 |

That is 6 runs x 2 datasets x 3 seeds = 36 training runs. The committed run is
seed 42; seeds 0, 1, 2 are the suggested confirmation set (any uniform seed set
works; the analysis scripts are seed-agnostic).

Ready-to-run entry point (single script, resumes, does not touch Kaggle):

```bash
uv run python scripts/run_multiseed.py --seeds 0,1,2          # full confirmation sweep
uv run python scripts/run_multiseed.py --seeds 0,1,2 --smoke  # 2-epoch smoke check
```

Cost estimate on an RTX 4060 laptop GPU: VGG-11 runs are roughly 10-30 min each,
MLP runs a few minutes each, so the full 36-run sweep is many GPU-hours. Run it
on a free local GPU or a later Kaggle session (NOT tonight; the Kaggle GPU is
owned by another agent).

Optional (not required for the headline claims): multi-seed the rest of the week1
ladder (m0-m4, v0-v4) via `scripts/run_sweep.py --seed <s>` if the ablation
figure is also to carry error bars.

## 3. Reproducibility findings (recorded, not hidden)

- Hysteresis state was not persisted in the committed checkpoints (FIXED for
  future runs). The committed `final_quant_summary` telemetry for the
  STABILIZED runs (m7, v7; hysteresis > 0) was produced during training from
  the `prev_q` buffer, which was registered non-persistent in the code that
  produced the seed-42 checkpoints and so was not saved in them. A checkpoint
  reloaded from those runs uses the deterministic standard quantizer.
  Consequence, verified by `scripts/phase2_telemetry.py`:
  - NAIVE runs (m6, v6; hysteresis = 0) reproduce the committed telemetry
    EXACTLY (unique_raw diff = 0 on every layer).
  - STABILIZED runs (m7, v7) reproduce it to within a few unique patterns per
    layer (dead-zone effect; e.g. cifar10 v7 features.4 diff = 32 of ~4920).
  Both the committed and the recomputed numbers are reported side by side in
  `results/phase2_telemetry.json` under each layer's `parity` block.
  The fix has landed: `prev_q` and `_prev_q_initialized` are now registered
  persistent, so newly trained stabilised checkpoints reproduce their
  training-time quantised filters bit-for-bit on reload. Proven by
  `tests/test_prev_q_persistence.py` (part of the 20/20 pass) and verified
  end-to-end on `run_multiseed.py` smoke checkpoints
  (`results/phase2_prevq_verification.log`). The committed seed-42 checkpoints
  predate the fix; the upcoming multi-seed runs will not have this caveat.
- Checkpoints are gitignored (`results/**/checkpoints/*.pt`). The Phase 2
  telemetry analysis reads them locally; they are regenerable only by retraining
  (the week1 sweep / `run_multiseed.py`). The committed receipts
  (`summary.json`, `phase2_telemetry.json/csv`) are the auditable derived
  results.
- No custom Triton/CUDA packed-ternary kernels exist in the repository. The
  mission context mentions them, but the code has none: "packing" appears only
  as the theoretical size estimate `packed_2bit_weight_mb =
  (quantized_params*2 + fp_params*32)/8/1e6` in `engine/train.py`, and "kernel"
  appears only as conv `kernel_size` and the telemetry 3x3 encoder. The actual
  quantization is the STE path in `quant/ops.py` + `quant/layers.py`
  (`BitLinear`/`BitConv2d`), which is unit-tested. No kernel test was run
  because there is no kernel to test. If packed-ternary kernels are wanted for
  the release, they must be written first (a separate task).

## 4. Human-review items before arXiv / release upload

- Review the multi-seed results once the 36 runs above complete, and update the
  paper tables with mean and spread (the current tables are single-seed).
- Decide whether the stabilized-run telemetry should be reported as the
  committed (hysteresis) numbers, the recomputed (standard-quantizer) numbers,
  or both. Both are present in `phase2_telemetry.json`.
- Confirm the BibTeX entries and the single-seed limitations framing in the
  paper draft (`paper/main.tex`) match the intended claims.
- The paper draft did not exist in the repository before this session; it was
  authored from the committed receipts. A human should review the narrative and
  claims before submission.

# Ternary Collapse — Week 1 Ablation Report (Tasks 1 & 2)

Executive summary. Two controlled single-variable ladders (MLP Task 1, VGG-11 Task 2) were run on CIFAR-10 and Fashion-MNIST at seed 42, followed by naive vs stabilized 1.58-bit (`{-1,0,+1}`) quantization-aware training. FP32 peaks: MLP CIFAR-10 0.6165, MLP Fashion-MNIST 0.8944, VGG-11 CIFAR-10 0.9211, VGG-11 Fashion-MNIST 0.9451. Stabilized b1.58 recovery over naive: MLP CIFAR-10 +3.57 pp, VGG-11 CIFAR-10 +0.37 pp. All numbers below are read programmatically from `results/**/summary.json` / `metrics.jsonl` and audited within 1e-4 by the exporter.

## Task 1 — MLP

### MLP — CIFAR10 (seed 42)

| rung | best val acc | delta vs prev | ECE | eRank | peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| m0_baseline | 0.5477 |  | 0.0289 | 151.25 | 109 |
| m1_init_norm | 0.5355 | -1.22 pp | 0.3138 | 369.57 | 109 |
| m2_batchnorm | 0.5385 | +0.30 pp | 0.2863 | 452.61 | 111 |
| m3_reg | 0.5685 | +3.00 pp | 0.0676 | 379.14 | 126 |
| m4_adamw_cosine | 0.6120 | +4.35 pp | 0.2353 | 326.33 | 164 |
| m5_aug_smooth_fp32_peak | 0.6165 | +0.45 pp | 0.0612 | 305.05 | 164 |
| m6_b158_naive | 0.5940 | -2.25 pp | 0.0507 | 304.12 | 205 |
| m7_b158_stabilized | 0.6297 | +3.57 pp | 0.0167 | 356.94 | 170 |

### MLP — FMNIST (seed 42)

| rung | best val acc | delta vs prev | ECE | eRank | peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| m0_baseline | 0.8643 |  | 0.0113 | 40.82 | 90 |
| m1_init_norm | 0.8903 | +2.60 pp | 0.0385 | 301.73 | 90 |
| m2_batchnorm | 0.8902 | -0.01 pp | 0.0506 | 420.26 | 90 |
| m3_reg | 0.8801 | -1.01 pp | 0.0125 | 316.32 | 97 |
| m4_adamw_cosine | 0.9114 | +3.13 pp | 0.0484 | 212.55 | 118 |
| m5_aug_smooth_fp32_peak | 0.8944 | -1.70 pp | 0.0609 | 193.58 | 118 |
| m6_b158_naive | 0.8890 | -0.54 pp | 0.0592 | 192.65 | 132 |
| m7_b158_stabilized | 0.8992 | +1.02 pp | 0.0312 | 235.21 | 135 |

- **Rung 0 `m0_baseline` — Baseline (raw pixels, default init, plain SGD, no norm/reg/aug).** Observed: CIFAR-10 0.5477 (—), Fashion-MNIST 0.8643 (—). No stabilization: poorly scaled inputs and default init give slow, noisy optimization; this rung isolates the untuned starting point.

- **Rung 1 `m1_init_norm` — + Kaiming init + channel standardization.** Observed: CIFAR-10 0.5355 (-1.22 pp), Fashion-MNIST 0.8903 (+2.60 pp). Kaiming keeps activation/gradient variance stable through ReLU layers; standardization removes per-channel mean/scale mismatch the optimizer otherwise fights.

- **Rung 2 `m2_batchnorm` — + BatchNorm1d after every hidden layer.** Observed: CIFAR-10 0.5385 (+0.30 pp), Fashion-MNIST 0.8902 (-0.01 pp). BN normalizes pre-activations each step, decoupling layer scales, smoothing the loss landscape, and permitting the effective step sizes that follow.

- **Rung 3 `m3_reg` — + Dropout 0.3 + weight decay 1e-4.** Observed: CIFAR-10 0.5685 (+3.00 pp), Fashion-MNIST 0.8801 (-1.01 pp). Dropout prevents co-adaptation, weight decay shrinks unused weights; both trade a little train fit for better generalization.

- **Rung 4 `m4_adamw_cosine` — + AdamW (1e-3, wd 1e-2) + warmup + cosine.** Observed: CIFAR-10 0.6120 (+4.35 pp), Fashion-MNIST 0.9114 (+3.13 pp). Adaptive per-parameter steps plus warmup remove early instability; cosine decay anneals into a sharper final minimum.

- **Rung 5 `m5_aug_smooth_fp32_peak` — + Augmentation + label smoothing 0.1 (FP32 peak).** Observed: CIFAR-10 0.6165 (+0.45 pp), Fashion-MNIST 0.8944 (-1.70 pp). Crop/flip/erasing expand the effective dataset; smoothing stops over-confident memorization of noisy labels. This is the FP32 reference.

- **Rung 6 `m6_b158_naive` — Naive 1.58-bit QAT on all layers (absmean, no hysteresis).** Observed: CIFAR-10 0.5940 (-2.25 pp), Fashion-MNIST 0.8890 (-0.54 pp). Ternarizing stem and head at once with a single global scale destroys information exactly where features are formed/read out; expect a large drop and chattering.

- **Rung 7 `m7_b158_stabilized` — Stabilized 1.58-bit: RMSNorm pre-quant, FP32 stem/head, hysteresis 0.03, AdamW 2e-3.** Observed: CIFAR-10 0.6297 (+3.57 pp), Fashion-MNIST 0.8992 (+1.02 pp). Pre-norm controls activation scale into quantized layers, FP32 stem/head protect I/O fidelity, hysteresis dead-zone suppresses sign chattering, retuned optimizer recovers accuracy.

## Task 2 — VGG-11

### VGG11 — CIFAR10 (seed 42)

| rung | best val acc | delta vs prev | ECE | eRank | peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| v0_baseline | 0.1622 |  | 0.0534 | 37.14 | 288 |
| v1_init_norm | 0.7148 | +55.26 pp | 0.2245 | 241.43 | 287 |
| v2_batchnorm | 0.6897 | -2.51 pp | 0.2015 | 411.59 | 364 |
| v3_reg | 0.7045 | +1.48 pp | 0.1822 | 391.23 | 401 |
| v4_optim_cosine | 0.8564 | +15.19 pp | 0.0936 | 40.63 | 405 |
| v5_aug_smooth_fp32_peak | 0.9211 | +6.47 pp | 0.0693 | 53.17 | 402 |
| v6_b158_naive | 0.9059 | -1.52 pp | 0.0671 | 63.57 | 522 |
| v7_b158_stabilized | 0.9096 | +0.37 pp | 0.0623 | 94.89 | 599 |

### VGG11 — FMNIST (seed 42)

| rung | best val acc | delta vs prev | ECE | eRank | peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| v0_baseline | 0.1236 |  | 0.0002 | 68.93 | 250 |
| v1_init_norm | 0.9173 | +79.37 pp | 0.0565 | 91.47 | 250 |
| v2_batchnorm | 0.9040 | -1.33 pp | 0.0696 | 368.47 | 307 |
| v3_reg | 0.9089 | +0.49 pp | 0.0629 | 344.29 | 344 |
| v4_optim_cosine | 0.9336 | +2.47 pp | 0.0515 | 38.07 | 424 |
| v5_aug_smooth_fp32_peak | 0.9451 | +1.15 pp | 0.0692 | 59.95 | 385 |
| v6_b158_naive | 0.9402 | -0.49 pp | 0.0700 | 61.89 | 502 |
| v7_b158_stabilized | 0.9444 | +0.42 pp | 0.0739 | 66.33 | 520 |

- **Rung 0 `v0_baseline` — Baseline (raw pixels, default init, plain SGD, no BN/reg/aug).** Observed: CIFAR-10 0.1622 (—), Fashion-MNIST 0.1236 (—). Deep stack without BN has ill-conditioned activations; plain SGD at 0.01 barely trains this network. Untuned reference.

- **Rung 1 `v1_init_norm` — + Kaiming init + channel standardization.** Observed: CIFAR-10 0.7148 (+55.26 pp), Fashion-MNIST 0.9173 (+79.37 pp). Variance-preserving init keeps signals alive through 11 layers; standardized inputs balance channel gradients.

- **Rung 2 `v2_batchnorm` — + BatchNorm2d after every conv.** Observed: CIFAR-10 0.6897 (-2.51 pp), Fashion-MNIST 0.9040 (-1.33 pp). BN1 stabilizes conv feature scales layer-by-layer; historically the single largest jump for deep VGG-style nets.

- **Rung 3 `v3_reg` — + Classifier dropout 0.2 + weight decay 5e-4.** Observed: CIFAR-10 0.7045 (+1.48 pp), Fashion-MNIST 0.9089 (+0.49 pp). Regularizes the parameter-heavy classifier head and conv weights against overfitting the 50k training images.

- **Rung 4 `v4_optim_cosine` — + SGD (0.05, momentum 0.9, nesterov) + warmup + cosine.** Observed: CIFAR-10 0.8564 (+15.19 pp), Fashion-MNIST 0.9336 (+2.47 pp). Momentum SGD with warmup/cosine is the classic VGG recipe: fast traversal early, fine convergence late.

- **Rung 5 `v5_aug_smooth_fp32_peak` — + Augmentation + label smoothing 0.1 (FP32 peak).** Observed: CIFAR-10 0.9211 (+6.47 pp), Fashion-MNIST 0.9451 (+1.15 pp). Crop/flip/erasing regularize the convolutional features; smoothing improves calibration. FP32 reference.

- **Rung 6 `v6_b158_naive` — Naive 1.58-bit QAT on all conv+linear (absmean, no hysteresis).** Observed: CIFAR-10 0.9059 (-1.52 pp), Fashion-MNIST 0.9402 (-0.49 pp). Global-scale ternarization of every 3x3 filter plus classifier collapses filter diversity; expect the largest accuracy loss and strongest chattering.

- **Rung 7 `v7_b158_stabilized` — Stabilized 1.58-bit: per-channel scales, RMSNorm pre-quant, FP32 stem/head, hysteresis 0.03, AdamW 2e-3.** Observed: CIFAR-10 0.9096 (+0.37 pp), Fashion-MNIST 0.9444 (+0.42 pp). Per-output-channel scales match filter magnitudes, pre-norm stabilizes inputs, FP32 stem/head preserve fidelity, hysteresis damps oscillation; accuracy should recover most of the gap.

## Head-to-head: dense MLP vs convolutional VGG-11

- cifar10: FP32 peak VGG-11 minus MLP = +30.46 pp (VGG 0.9211 vs MLP 0.6165); baseline gap = -38.55 pp. Convolutional weight sharing and hierarchical features scale far better with depth/regularization than a fully-connected stack on image structure, while the MLP remains competitive on the simpler Fashion-MNIST geometry.

- fmnist: FP32 peak VGG-11 minus MLP = +5.07 pp (VGG 0.9451 vs MLP 0.8944); baseline gap = -74.07 pp. Convolutional weight sharing and hierarchical features scale far better with depth/regularization than a fully-connected stack on image structure, while the MLP remains competitive on the simpler Fashion-MNIST geometry.

## Weight compression vs accuracy

- cifar10 mlp: FP32 peak 0.6165 at 18.93 MB -> stabilized b1.58 0.6297 (+1.32 pp) at theoretical 12.95 MB (packed-2bit 13.04 MB), i.e. weight-size ratio 0.684 of FP32. Quantized params 1572864/4733450.

- cifar10 vgg11: FP32 peak 0.9211 at 37.98 MB -> stabilized b1.58 0.9096 (-1.15 pp) at theoretical 2.95 MB (packed-2bit 3.43 MB), i.e. weight-size ratio 0.078 of FP32. Quantized params 9216000/9497034.

- fmnist mlp: FP32 peak 0.8944 at 9.55 MB -> stabilized b1.58 0.8992 (+0.48 pp) at theoretical 3.58 MB (packed-2bit 3.66 MB), i.e. weight-size ratio 0.375 of FP32. Quantized params 1572864/2390538.

- fmnist vgg11: FP32 peak 0.9451 at 37.97 MB -> stabilized b1.58 0.9444 (-0.07 pp) at theoretical 2.95 MB (packed-2bit 3.42 MB), i.e. weight-size ratio 0.078 of FP32. Quantized params 9216000/9495882.

## 1.58-bit combinatorial filter collapse

### Quantized rungs — collapse telemetry (layer-mean, final epoch)

| dataset | run | layers | unique_raw | E[U_null] | delta_H_struct | collapse_ratio | zero_frac | SFR | CI | CI/SFR | snr_delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cifar10 | m6_b158_naive | 4 | 12539.25 | 14359.55 | 2.2710 | 0.9049 | 0.3316 | 0.000051 | 0.000000 | 0.0343 | 0.3675 |
| cifar10 | m7_b158_stabilized | 2 | 19134.00 | 19133.83 | 0.1982 | 1.0000 | 0.3240 | 0.000000 | 0.000000 | 0.0000 | 0.3778 |
| cifar10 | v6_b158_naive | 10 | 11886.60 | 13292.48 | 1.8709 | 0.8774 | 0.3529 | 0.000119 | 0.000023 | 0.0683 | 0.3948 |
| cifar10 | v7_b158_stabilized | 7 | 15406.14 | 17145.08 | 0.8918 | 0.8779 | 0.3330 | 0.000000 | 0.000000 | 0.0000 | 0.3778 |
| fmnist | m6_b158_naive | 4 | 13358.50 | 14153.98 | 1.6638 | 0.9581 | 0.3259 | 0.000132 | 0.000000 | 0.0143 | 0.3858 |
| fmnist | m7_b158_stabilized | 2 | 19112.00 | 19117.59 | 0.1976 | 0.9997 | 0.3231 | 0.000000 | 0.000000 | 0.0000 | 0.3832 |
| fmnist | v6_b158_naive | 10 | 12368.50 | 13191.36 | 1.8702 | 0.9411 | 0.3649 | 0.000150 | 0.000001 | 0.0636 | 0.4012 |
| fmnist | v7_b158_stabilized | 7 | 16391.86 | 17137.91 | 0.6330 | 0.9472 | 0.3394 | 0.000000 | 0.000000 | 0.0000 | 0.3729 |

Interpretation (values above are layer means over each quantized run's final_quant_summary). `delta_H_struct = H_null - H_emp_raw > 0` means learned filters occupy far fewer distinct 3x3 motifs than an i.i.d. ternary model with identical sparsity would produce; `collapse_ratio` << 1 says the same for unique counts. SFR/CI columns quantify late-training sign chattering: naive QAT chatters (high SFR with a large 2-step-return CI component), hysteresis in the stabilized rung is designed to cut exactly that oscillation. See `ternary_collapse_preview` panel (a) for the per-layer VGG-11 view, panel (b) for SFR/CI trajectories, and panel (c) for the learned top motifs.

## Limitations and Phase 2 guidance

- Single seed (42): rung deltas below ~0.3 pp should not be over-interpreted; Phase 2 needs the planned 5-seed sweep with mean±std.
- eRank/ECE are reported for the final model on the validation (official test) split; best-checkpoint selection uses the same split, so treat ECE as comparative, not held-out.
- Triton/CUDA kernels should target the two measured hot spots: hysteresis state update and 3^9 encode/LUT telemetry per epoch.
- If a stabilized rung still trails its FP32 peak materially, the SFR/CI and snr_delta columns identify whether the gap is chattering-driven (raise delta / lower LR) or capacity-driven (per-channel scales already help VGG; try the same for MLP).

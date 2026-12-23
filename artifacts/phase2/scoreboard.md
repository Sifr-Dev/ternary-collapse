# Phase 2 scoreboard

Generated 2026-12-23T23:04:33.343101+00:00 from saved receipts only.

Verdicts: survives / falsified / inconclusive / descriptive / no_receipt, computed from the 95 percent across-seed t-interval in the stated direction. The interval is compared against zero unless the claim names a reference value (C6 and C6b test enrichment against 1.0). Paired tests are exact sign-flip permutations over the paired seeds, so five pairs give a smallest attainable two-sided p of 0.0625 and one-sided p of 0.03125; three pairs give 0.25 and 0.125.

| claim | verdict | receipt |
|---|---|---|
| C1_excess_collapse_vs_sparsity_null | survives | `artifacts/phase2/multiseed_telemetry.json` |
| C2_naive_more_collapse_than_stabilized | survives | `artifacts/phase2/multiseed_telemetry.json` |
| C2b_naive_more_collapse_matched_layers | inconclusive | `artifacts/phase2/multiseed_telemetry.json` |
| C3_naive_accuracy_cost | survives | `artifacts/phase2/run_manifest.json` |
| C4_stabilized_recovers_accuracy | survives | `artifacts/phase2/run_manifest.json` |
| C5_collapse_invariant_to_dataset | falsified | `artifacts/phase2/multiseed_telemetry.json` |
| C6_d4_enrichment_vs_spatial_permutation (filter null) | inconclusive | `artifacts/phase2/permutation_null.json` |
| C6b_d4z2_enrichment_vs_spatial_permutation (filter null) | inconclusive | `artifacts/phase2/permutation_null.json` |
| C7_ternary_weights_lower_effective_rank | falsified | `artifacts/phase2/spectral.json` |
| C8_ternary_curvature_differs | survives | `artifacts/phase2/hessian.json` |
| C9_plasticity_retention_by_arm | descriptive | `artifacts/phase2/plasticity.json` |
| C10_lr_sensitivity_falsification | survives | `artifacts/phase2/run_manifest_falsification.json` |

## C1_excess_collapse_vs_sparsity_null (survives)

Quantized filter slices occupy fewer 3^9 states than the matched-sparsity i.i.d. null predicts (excess collapse > 0), naive and stabilized arms, both datasets and both architectures.

- metric: weighted_excess_collapse = 1 - unique_raw / E_U_null, slice-weighted over layers
- predicted direction: gt
- receipt: `artifacts/phase2/multiseed_telemetry.json`
- note: Per-layer one-sided parametric-bootstrap p-values against the same null are in the per-run record; sparsity, sign balance and filter count are matched by construction, so this is the sparsity-only confounder control.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|m6_b158_naive | 5 | 0.2509 | 0.00165 | [0.2488, 0.2529] | n/a | n/a | survives |  |
| cifar10|vgg11|v6_b158_naive | 5 | 0.07742 | 0.00106 | [0.07611, 0.07874] | n/a | n/a | survives |  |
| fmnist|mlp|m6_b158_naive | 5 | 0.05627 | 0.00115 | [0.05484, 0.0577] | n/a | n/a | survives |  |
| fmnist|vgg11|v6_b158_naive | 5 | 0.05346 | 0.000649 | [0.05265, 0.05426] | n/a | n/a | survives |  |

## C2_naive_more_collapse_than_stabilized (survives)

The naive b1.58 arm collapses more than the stabilized arm, so its collapse_ratio is lower, same seeds.

- metric: weighted_collapse_ratio, paired by seed
- predicted direction: lt
- receipt: `artifacts/phase2/multiseed_telemetry.json`
- note: More collapse means a lower unique/E_U_null ratio, hence the lt direction.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|naive_minus_stab | 5 | -0.2509 | 0.00172 | [-0.253, -0.2488] | 0.062 | -146.09 | survives |  |
| cifar10|vgg11|naive_minus_stab | 5 | -0.04062 | 0.00142 | [-0.04237, -0.03886] | 0.062 | -28.69 | survives |  |
| fmnist|mlp|naive_minus_stab | 5 | -0.05662 | 0.000866 | [-0.0577, -0.05555] | 0.062 | -65.42 | survives |  |
| fmnist|vgg11|naive_minus_stab | 5 | -0.0297 | 0.000904 | [-0.03082, -0.02858] | 0.062 | -32.86 | survives |  |

## C2b_naive_more_collapse_matched_layers (inconclusive)

The naive minus stabilized collapse gap survives on the layers both arms quantize, so it is not an artefact of the stabilized arm leaving its first and last layer in FP32.

- metric: slice-weighted collapse_ratio over the intersection of quantized layer names, paired by seed
- predicted direction: lt
- receipt: `artifacts/phase2/multiseed_telemetry.json`
- note: Matched-layer companion to C2. Attribution caveat: the stabilized arm also changes lr (0.002 against 0.001), weight decay, dropout and pre-quant norm, so a surviving gap is a property of the whole stabilization bundle, not of hysteresis alone. The falsification arm f_m6_lr2x holds lr at 0.002 with the naive configuration and tests the learning-rate component.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|matched_layers_naive_minus_stab | 5 | 0.0006119 | 0.00104 | [-0.0006842, 0.001908] | 0.312 | 0.59 | inconclusive |  |
| cifar10|vgg11|matched_layers_naive_minus_stab | 5 | -0.04262 | 0.00149 | [-0.04447, -0.04076] | 0.062 | -28.56 | survives |  |
| fmnist|mlp|matched_layers_naive_minus_stab | 5 | 0.001605 | 0.000803 | [0.0006076, 0.002601] | 0.062 | 2.00 | falsified |  |
| fmnist|vgg11|matched_layers_naive_minus_stab | 5 | -0.03138 | 0.00089 | [-0.03248, -0.03027] | 0.062 | -35.28 | survives |  |

## C3_naive_accuracy_cost (survives)

Naive b1.58 loses accuracy against the FP32 arm on the same seed.

- metric: best_val_acc, paired by seed
- predicted direction: lt
- receipt: `artifacts/phase2/run_manifest.json`
- note: Attribution caveat: the stabilized arm also changes lr, weight decay, dropout, pre-quant norm and quantized-layer coverage, so C4 measures the stabilization bundle, not hysteresis alone.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|naive_minus_fp32 | 5 | -0.02186 | 0.00287 | [-0.02543, -0.01829] | 0.062 | -7.61 | survives |  |
| cifar10|vgg11|naive_minus_fp32 | 5 | -0.01756 | 0.00257 | [-0.02076, -0.01436] | 0.062 | -6.82 | survives |  |
| fmnist|mlp|naive_minus_fp32 | 5 | -0.0053 | 0.00197 | [-0.007752, -0.002848] | 0.062 | -2.68 | survives |  |
| fmnist|vgg11|naive_minus_fp32 | 5 | -0.00498 | 0.00187 | [-0.007302, -0.002658] | 0.062 | -2.66 | survives |  |

## C4_stabilized_recovers_accuracy (survives)

The stabilized b1.58 arm recovers accuracy relative to the naive arm.

- metric: best_val_acc, paired by seed
- predicted direction: gt
- receipt: `artifacts/phase2/run_manifest.json`
- note: Attribution caveat: the stabilized arm also changes lr, weight decay, dropout, pre-quant norm and quantized-layer coverage, so C4 measures the stabilization bundle, not hysteresis alone.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|stab_minus_naive | 5 | 0.03966 | 0.00439 | [0.03421, 0.04511] | 0.062 | 9.04 | survives |  |
| cifar10|vgg11|stab_minus_naive | 5 | 0.00432 | 0.00367 | [-0.000234, 0.008874] | 0.062 | 1.18 | inconclusive |  |
| fmnist|mlp|stab_minus_naive | 5 | 0.01084 | 0.002 | [0.008354, 0.01333] | 0.062 | 5.41 | survives |  |
| fmnist|vgg11|stab_minus_naive | 5 | 0.0054 | 0.00158 | [0.003443, 0.007357] | 0.062 | 3.43 | survives |  |

## C5_collapse_invariant_to_dataset (falsified)

The excess-collapse effect is not specific to the harder dataset: the cifar10 minus fmnist difference in excess collapse is compatible with zero.

- metric: difference of weighted_excess_collapse between datasets, paired by seed
- predicted direction: zero
- receipt: `artifacts/phase2/multiseed_telemetry.json`
- note: Direction zero means the invariant outcome is an interval covering zero; an interval excluding zero falsifies dataset-complexity invariance.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| mlp|cifar10_minus_fmnist_excess | 5 | 0.1946 | 0.00212 | [0.192, 0.1973] | 0.062 | 91.59 | falsified |  |
| vgg11|cifar10_minus_fmnist_excess | 5 | 0.02396 | 0.00146 | [0.02216, 0.02577] | 0.062 | 16.46 | falsified |  |

## C6_d4_enrichment_vs_spatial_permutation (filter null) (inconclusive)

Observed D4 orbit occupancy is more concentrated than spatially permuted copies of the same filters (enrichment ratio > 1), so the concentration carries real 2D arrangement and not only marginal weight statistics.

- metric: slice-weighted mean(U_null) / U_obs over informative layers
- predicted direction: gt
- receipt: `artifacts/phase2/permutation_null.json`
- note: Layers that occupy 90 percent or more of the 2862 available D4 orbit classes are pinned at the ceiling and excluded (counted in the receipt), otherwise the aggregate is diluted toward 1 by deep layers where the statistic cannot move. The column shown is the largest per-layer permutation p among informative layers. The verdict compares the 95 percent interval against the no-enrichment value 1.0.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|m6_b158_naive|filter | 3 | 0.9979 | 0.022 | [0.9432, 1.053] | n/a | n/a | inconclusive | max_layer_p_over_seeds=0.992 |
| cifar10|vgg11|v6_b158_naive|filter | 3 | 1.159 | 0.00646 | [1.143, 1.175] | n/a | n/a | survives | max_layer_p_over_seeds=0.908 |
| cifar10|vgg11|v7_b158_stabilized|filter | 3 | 1.156 | 0.00334 | [1.147, 1.164] | n/a | n/a | survives | max_layer_p_over_seeds=0.002 |
| fmnist|mlp|m6_b158_naive|filter | 3 | 0.9956 | 0.0111 | [0.9681, 1.023] | n/a | n/a | inconclusive | max_layer_p_over_seeds=0.934 |
| fmnist|vgg11|v6_b158_naive|filter | 3 | 1.179 | 0.00715 | [1.161, 1.197] | n/a | n/a | survives | max_layer_p_over_seeds=0.713 |
| fmnist|vgg11|v7_b158_stabilized|filter | 3 | 1.123 | 0.00976 | [1.099, 1.147] | n/a | n/a | survives | max_layer_p_over_seeds=0.002 |

## C6b_d4z2_enrichment_vs_spatial_permutation (filter null) (inconclusive)

Orbit concentration also beats the spatial-permutation null when sign inversion is quotiented out (D4 x Z2), so the effect is not an artefact of sign balance inside the filters.

- metric: mean over layers of the D4xZ2 enrichment ratio
- predicted direction: gt
- receipt: `artifacts/phase2/permutation_null.json`
- note: R = mean(U_null) / U_obs per layer, averaged over the run's layers; the column shown is the largest per-layer permutation p. The verdict compares the 95 percent interval against the no-enrichment value 1.0.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|m6_b158_naive|filter | 3 | 1.015 | 0.00754 | [0.9958, 1.033] | n/a | n/a | inconclusive | max_layer_p_over_seeds=1 |
| cifar10|mlp|m7_b158_stabilized|filter | 3 | 1 | 5.42e-06 | [1, 1] | n/a | n/a | falsified | max_layer_p_over_seeds=1 |
| cifar10|vgg11|v6_b158_naive|filter | 3 | 1.097 | 0.00185 | [1.092, 1.102] | n/a | n/a | survives | max_layer_p_over_seeds=1 |
| cifar10|vgg11|v7_b158_stabilized|filter | 3 | 1.047 | 0.000843 | [1.045, 1.049] | n/a | n/a | survives | max_layer_p_over_seeds=1 |
| fmnist|mlp|m6_b158_naive|filter | 3 | 0.9978 | 0.00102 | [0.9953, 1] | n/a | n/a | inconclusive | max_layer_p_over_seeds=1 |
| fmnist|mlp|m7_b158_stabilized|filter | 3 | 1 | 2.89e-06 | [1, 1] | n/a | n/a | falsified | max_layer_p_over_seeds=1 |
| fmnist|vgg11|v6_b158_naive|filter | 3 | 1.034 | 0.00667 | [1.017, 1.05] | n/a | n/a | survives | max_layer_p_over_seeds=1 |
| fmnist|vgg11|v7_b158_stabilized|filter | 3 | 1.012 | 0.00162 | [1.008, 1.016] | n/a | n/a | survives | max_layer_p_over_seeds=1 |

## C7_ternary_weights_lower_effective_rank (falsified)

Quantized weights have lower mean layer effective rank than the FP32 weights of the matched architecture.

- metric: mean layer erank of final weight matrices, paired by seed
- predicted direction: lt
- receipt: `artifacts/phase2/spectral.json`

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|naive_minus_fp32_mean_erank | 5 | 49.32 | 0.172 | [49.1, 49.53] | 0.062 | 286.72 | falsified |  |
| cifar10|vgg11|naive_minus_fp32_mean_erank | 5 | 35.21 | 0.399 | [34.72, 35.71] | 0.062 | 88.25 | falsified |  |
| fmnist|mlp|naive_minus_fp32_mean_erank | 5 | 19.54 | 0.199 | [19.29, 19.78] | 0.062 | 98.14 | falsified |  |
| fmnist|vgg11|naive_minus_fp32_mean_erank | 5 | 17.95 | 0.0749 | [17.85, 18.04] | 0.062 | 239.78 | falsified |  |

## C8_ternary_curvature_differs (survives)

The empirical-risk Hessian trace per parameter of the naive b1.58 arm differs from the FP32 arm at matched architecture and data.

- metric: Hutchinson trace per parameter, paired by seed
- predicted direction: nonzero
- receipt: `artifacts/phase2/hessian.json`
- note: Sign of the effect is measured, not predicted; the verdict reports whether the difference is distinguishable from zero in either direction.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|naive_minus_fp32_trace_per_param | 5 | 2.246e-06 | 3.1e-07 | [1.861e-06, 2.632e-06] | 0.062 | 7.24 | survives |  |
| cifar10|vgg11|naive_minus_fp32_trace_per_param | 5 | 0.0001168 | 2.46e-05 | [8.631e-05, 0.0001474] | 0.062 | 4.75 | survives |  |
| fmnist|mlp|naive_minus_fp32_trace_per_param | 5 | 4.844e-06 | 7.91e-07 | [3.862e-06, 5.826e-06] | 0.062 | 6.13 | survives |  |
| fmnist|vgg11|naive_minus_fp32_trace_per_param | 5 | 0.0001603 | 3.21e-05 | [0.0001205, 0.0002002] | 0.062 | 4.99 | survives |  |

## C9_plasticity_retention_by_arm (descriptive)

Warm-start adaptation retention, flip rate and dead-zone freeze rate per task and precision.

- metric: retention accuracy on the original clean test split after adaptation
- predicted direction: descriptive
- receipt: `artifacts/phase2/plasticity.json`
- note: Descriptive frontier: no directional prediction, values are read per row and the flip rate is undefined for the FP32 arm (0 by construction).

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| label_perm|fp32|retention | 4 | 0.1781 | 0.0288 | [0.1323, 0.2239] | n/a | n/a | descriptive | flip_rate_mean=0, rel_weight_drift_mean=0.701, dead_zone_frozen_mean=0 |
| label_perm|naive|retention | 4 | 0.1736 | 0.0298 | [0.1262, 0.221] | n/a | n/a | descriptive | flip_rate_mean=0.322, rel_weight_drift_mean=0.684, dead_zone_frozen_mean=0 |
| label_perm|stab|retention | 4 | 0.1775 | 0.0261 | [0.136, 0.2191] | n/a | n/a | descriptive | flip_rate_mean=0.251, rel_weight_drift_mean=0.556, dead_zone_frozen_mean=0.484 |
| subset5|fp32|retention | 4 | 0.4349 | 0.0467 | [0.3605, 0.5092] | n/a | n/a | descriptive | flip_rate_mean=0, rel_weight_drift_mean=0.496, dead_zone_frozen_mean=0 |
| subset5|naive|retention | 4 | 0.4217 | 0.0436 | [0.3523, 0.4912] | n/a | n/a | descriptive | flip_rate_mean=0.229, rel_weight_drift_mean=0.469, dead_zone_frozen_mean=0 |
| subset5|stab|retention | 4 | 0.4421 | 0.0525 | [0.3586, 0.5257] | n/a | n/a | descriptive | flip_rate_mean=0.191, rel_weight_drift_mean=0.385, dead_zone_frozen_mean=0.514 |
| noise|fp32|retention | 4 | 0.7841 | 0.128 | [0.5799, 0.9883] | n/a | n/a | descriptive | flip_rate_mean=0, rel_weight_drift_mean=0.741, dead_zone_frozen_mean=0 |
| noise|naive|retention | 4 | 0.7843 | 0.135 | [0.5701, 0.9984] | n/a | n/a | descriptive | flip_rate_mean=0.316, rel_weight_drift_mean=0.693, dead_zone_frozen_mean=0 |
| noise|stab|retention | 4 | 0.7931 | 0.123 | [0.5981, 0.9881] | n/a | n/a | descriptive | flip_rate_mean=0.242, rel_weight_drift_mean=0.567, dead_zone_frozen_mean=0.486 |

## C10_lr_sensitivity_falsification (survives)

Falsification check: a 2x or 0.5x learning-rate change, or adding pre-quant activation normalization to the naive arm, does not erase the naive-vs-FP32 accuracy cost, so the ordering is not a learning-rate tuning artefact.

- metric: best_val_acc of the falsification arm minus the matched FP32 arm, paired by seed
- predicted direction: lt
- receipt: `artifacts/phase2/run_manifest_falsification.json`
- note: Falsification section, deliberately outside the headline manifest. Each falsification arm is paired by seed with the headline FP32 reference at the same dataset and family.

| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |
|---|---:|---:|---:|---|---:|---:|---|---|
| cifar10|mlp|f_m6_lr05x_minus_m5_aug_smooth_fp32_peak | 3 | -0.02557 | 0.00285 | [-0.03266, -0.01848] | 0.250 | -8.96 | survives |  |
| fmnist|mlp|f_m6_lr05x_minus_m5_aug_smooth_fp32_peak | 3 | -0.0095 | 0.000458 | [-0.01064, -0.008362] | 0.250 | -20.73 | survives |  |
| cifar10|mlp|f_m6_lr2x_minus_m5_aug_smooth_fp32_peak | 3 | -0.02293 | 0.0011 | [-0.02566, -0.02021] | 0.250 | -20.91 | survives |  |
| fmnist|mlp|f_m6_lr2x_minus_m5_aug_smooth_fp32_peak | 3 | -0.0046 | 0.00115 | [-0.007465, -0.001735] | 0.250 | -3.99 | survives |  |
| cifar10|mlp|f_m6_prenorm_minus_m5_aug_smooth_fp32_peak | 3 | -0.04957 | 0.00129 | [-0.05276, -0.04637] | 0.250 | -38.55 | survives |  |
| fmnist|mlp|f_m6_prenorm_minus_m5_aug_smooth_fp32_peak | 3 | -0.006667 | 0.000945 | [-0.009015, -0.004319] | 0.250 | -7.05 | survives |  |

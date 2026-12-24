# Receipt contract for the Phase 2 paper

What `scripts/make_paper_figures.py` reads, written against the receipts that
`feat/phase2-core` and `feat/phase2-kernels` actually emit. Receipts stay owned
by the thread that produces them; the paper thread only reads them.

## Roots

Scanned in order, later roots skipped on a duplicate path:

1. `artifacts/phase2/` (the Phase 2 receipts)
2. `results/phase2_core/` (the five-seed sweep tree, for per-epoch telemetry and
   per-seed summaries)

A receipt is classified by its own `probe` / `mode` / `kind` field, then by
filename, then by key shape, so a new filename in one of these trees is picked
up as long as it keeps the field names below.

| receipt | kind | feeds |
|---|---|---|
| `multiseed_telemetry.json` | telemetry | Table 3, collapse macros, depth profile |
| `*/metrics.jsonl` under the sweep tree | telemetry curves | Figure 1, Figure 3c |
| `permutation_null.json` | orbits | Figure 2a, 2b, orbit macros |
| `spectral.json` | spectral | Figure 3a |
| `hessian.json` | hessian | Figure 3b, curvature sentence |
| `plasticity.json` | plasticity | Figure 4, plasticity sentence |
| `kernels/latency.json` | kernels | Figure 5a, 5b, Table 4 |
| `kernels/crossover.json` | kernels_crossover | Figure 5c, crossover sentence |
| a falsification receipt with `verdict` rows | falsification | Table 5 |

Every quantity is read through key aliases, and a record only needs the columns
its panel claims. An absent column renders as missing rather than as zero.

## Per receipt

### `multiseed_telemetry.json` (phase2_telemetry.py)

Unchanged from `results/phase2_telemetry.json`: `runs[]` with `dataset`,
`family`, `run_id`, `seed`, `layers[]`. Each layer needs `layer`,
`total_slices`, `unique_raw`, `unique_d4`, `unique_d4z2`,
`orbit_reduction_raw_over_d4`, `collapse_ratio`, `delta_H_struct`,
`E_U_null` and `parametric_bootstrap.p_value_le_obs`.

An optional per-run `curve` list of
`{epoch, occupancy, null_occupancy, collapse_ratio, delta_H_struct, flip_rate}`
would put Figure 1 on this receipt directly. Without it, Figure 1 reads the
per-epoch `quant_telemetry` blocks in `results/phase2_core/<ds>/<fam>/<run>/seed_<s>/metrics.jsonl`,
which already carry `unique_raw`, `E_U_null`, `collapse_ratio`, `delta_H_struct`
and `sfr` per layer plus the `_mean` aggregate, and that is enough.

### `permutation_null.json` (probe_permutation_null.py)

`runs[].layers[layer][mode]` with `d4_orbits_obs`, `d4_orbits_null_mean`,
`d4_orbits_obs_ci95`, `d4_enrichment_ratio`, `d4_enrichment_ci95`,
`d4_perm_p_value`, `d4_top1_mass_obs`, `d4_top1_mass_null_mean`,
`unique_raw_patterns` and `total_filters`. The `layer` mode is read as the
primary null; the `filter` mode is kept in the receipt and not plotted.

Figure 2a is occupied orbit classes against the null mean per layer, 2b is the
enrichment ratio with its bootstrap interval. The archetype gallery is not a
separate receipt: it decodes the final-epoch `top_motifs` of the naive headline
run through the same base-3 codec and D4 canonicalizer the repository tests, so
the drawn grids are the canonical representatives of the orbits the receipt
counts.

### `spectral.json` (probe_spectral.py, mode spectral)

`runs[].snapshots[tag].weights[layer].erank`, where `tag` is an epoch number
from `checkpoints_seq` or `final`. Figure 3a plots the trajectory of the naive
CIFAR-10 VGG-11 run, one line per layer, against snapshot order.

### `hessian.json` (probe_spectral.py, mode hessian)

`runs[]` with `dataset`, `family`, `run_id`, `seed`, `lambda_max` and
`hutchinson_trace_per_param`. Figure 3b is one bar per (family, precision) with
the across-seed interval.

### `plasticity.json` (probe_plasticity.py)

`probes[]` with `dataset`, `family`, `run_id`, `seed`, `task`, `quant`,
`static_acc`, `retention`, `adapted_task_acc`, `flip_rate_overall`. Figure 4a is
adaptation accuracy against the ternary flip rate, 4b is retention against the
same axis, coloured by `quant` and marked by family. A `quant` of `none` or
`fp32` is read as the full-precision arm.

### `kernels/latency.json` (bench_kernels.py)

`records[]` with `case_id` of the form `<family>/<layer>/B<batch>`, `kernel`,
`batch`, `latency.median_ms`, `weight_bytes`, `bits_per_param` and `shape`.
Figure 5a plots latency against batch for the heaviest measured case, 5b the
weight footprint of the same case. `kernel` strings are matched as ternary when
they contain `ternary`, `packed` or `triton`, and as the reference when they
contain `fp32`, `fp16` or `bf16`.

### `kernels/crossover.json` (bench_kernels.py, stage sweep)

`crossover[]` with `layer`, `batch`, `measured_crossover_collapse_ratio`,
`analytic_prediction_r_star` and `points[]` of `{collapse_ratio, speedup}`.
Figure 5c plots the dense-over-grouped speedup against the collapse ratio per
layer and batch, with the measured crossover marked.

### Falsification

`artifacts/phase2/scoreboard.json` (written by `scripts/phase2_aggregate.py`
from `multiseed_telemetry.json`, `run_manifest.json`, `run_manifest_falsification.json`,
`spectral.json`, `hessian.json`, `plasticity.json` and `permutation_null.json`).
It carries one `claims[]` entry per pre-registered claim with `id`, `statement`,
`predicted_direction`, `verdict`, the receipt path and `rows[]` of group-level
statistics (`n`, `mean`, `sd`, `ci95`, paired test, effect size, group verdict).
`artifacts/phase2/run_manifest_falsification.json` records the three
learning-rate and pre-normalization control arms that back claim C10. Table 5 is
generated from those rows; `artifacts/phase2/scoreboard.md` is the same content
rendered for reading.

## Macros

The paper prints no number that is not a macro from
`paper/generated/macros.tex`. A missing receipt expands to `MISSING`, and
`scripts/reproduce_phase2.sh` fails the audit on that string, so a gap cannot
reach a PDF that looks finished.

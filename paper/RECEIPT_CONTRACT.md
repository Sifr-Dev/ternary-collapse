# Receipt contract for the Phase 2 paper

What `scripts/make_paper_figures.py` reads, so a receipt lands in a figure the
first time rather than after a rework pass. Receipts stay owned by the thread
that produces them; the paper thread only reads them.

## Discovery

Any `*.json` under `artifacts/phase2/` (recursively) is loaded and classified by
its own top-level `kind` field, else by filename, else by the shape of its keys:

| kind | filename hints | signature |
|---|---|---|
| `telemetry` | telemetry, collapse, multiseed, seed_sweep | has `runs[]` with `layers[]`, or a `curve[]` |
| `orbits` | orbit, motif, d4 | has `orbit_hist` / `orbits` / `orbit_mass` |
| `spectral` | spectral, erank, flip | per-layer rows with `erank` or `flip_rate` |
| `hessian` | hessian, curvature, eigen | rows with `top_eigenvalue` |
| `plasticity` | plasticity, shift, adapt | rows with `adapt_acc` / `flip_recovery` |
| `kernels` | kernel, bench | rows with `impl` and `latency_us` |
| `falsification` | falsification, control | rows with `verdict` |

Failing all of that, a note in `artifacts/phase2/README.md` is enough: say which
file is which kind.

Values are read through key aliases, so any one of the listed spellings works.
A record only needs the columns it claims; absent columns render as missing
rather than as zero.

## Per kind

### `telemetry` (Figure 1, Figure 3c, Table 3, collapse macros)

```json
{"kind": "telemetry",
 "runs": [
   {"dataset": "cifar10", "family": "vgg11", "run_id": "v6_b158_naive",
    "seed": 42, "quant": "b158",
    "layers": [ <same layer dicts as results/phase2_telemetry.json> ],
    "curve": [
      {"epoch": 0, "occupancy": 0.999, "null_occupancy": 0.999,
       "collapse_ratio": 1.0, "delta_H_struct": 0.04, "flip_rate": 0.031}
    ]}]}
```

`curve` gives Figure 1 its per-epoch panels; without it the figure falls back to
the committed `metrics.jsonl`. `layers` needs `layer`, `total_slices`,
`unique_raw`, `unique_d4`, `unique_d4z2`, `collapse_ratio`,
`delta_H_struct`, `orbit_reduction_raw_over_d4` and
`parametric_bootstrap.p_value_le_obs`; those already exist in
`results/phase2_telemetry.json`, so a run entry per seed is the whole change.

The naive curve is what Figure 1 plots. If the stabilized rungs also carry a
`curve`, say so and I will add them as thin reference lines.

### `orbits` (Figure 2a and 2b)

```json
{"kind": "orbits",
 "orbit_hist": [
   {"wave": "empirical", "rank": 1, "orbit_id": 1234, "mass": 0.0431},
   {"wave": "null",      "rank": 1, "orbit_id": 99,   "mass": 0.0021}
 ],
 "top_orbits": [
   {"orbit_id": 1234, "share": 0.0431, "grid": [[-1,0,1],[0,1,0],[1,0,-1]]}
 ],
 "protocol": {"null_definition": "per-filter multiset permuted over the nine cells"}}
```

`orbit_hist` should carry enough rank to see the tail (a few hundred ranks is
plenty). `grid` is a 3x3 array with entries in `{-1,0,1}`; if it is omitted I
decode the grid from `orbit_id` with the base-3 codec, which gives the canonical
representative and not the mean filter, so the drawn grid would differ.

The `protocol.null_definition` string is copied into the paper's description of
the spatial-permutation null, so it must say what the null actually permutes.

### `spectral` and `hessian` (Figure 3a and 3b)

```json
{"kind": "spectral",
 "records": [{"layer": "features.4", "epoch": 10, "erank": 41.2, "flip_rate": 0.0031}]}
{"kind": "hessian",
 "records": [{"layer": "features.4", "epoch": 10, "top_eigenvalue": 12.7}]}
```

Any `results` / `records` / `measurements` / `rows` key works.

### `plasticity` (Figure 4)

```json
{"kind": "plasticity",
 "records": [{"method": "b158_naive_conv", "family": "vgg11",
              "adapt_acc": 0.71, "flip_recovery": 0.18}]}
```

`method` should contain `b158` or `ternary` for the ternary arms and `fp32` for
the reference, because the generated sentence picks the best arm by that string.

### `kernels` (Figure 5, Table 4)

```json
{"kind": "kernels", "device": "RTX 4060 Laptop sm_89",
 "results": [{"impl": "packed_ternary", "batch": 32, "collapse_rate": 0.5,
              "latency_us": 41.2, "footprint_mb": 1.21},
             {"impl": "fp16_cublas", "batch": 32, "collapse_rate": 0.5,
              "latency_us": 38.0, "footprint_mb": 3.02}]}
```

`impl` must contain `packed`, `ternary` or `triton` for the ternary path and
`fp16` or `fp32` for the baselines, because the crossover panel pairs them by
string. `collapse_rate` is the fraction of filters projected onto the
archetype vocabulary; the crossover panel needs both paths measured at the same
collapse rate and batch.

### `falsification` (Table 5)

```json
{"kind": "falsification",
 "records": [{"control": "shuffled_weight", "prediction": "occupancy preserved",
              "verdict": "holds"}]}
```

`verdict` starting with `holds` or `pass` counts toward the summary sentence.

## Macros

The paper prints no number that is not a macro from
`paper/generated/macros.tex`. A missing receipt expands to `MISSING`, and
`scripts/reproduce_phase2.sh` fails the audit on that string, so a gap cannot
reach a PDF that looks finished.

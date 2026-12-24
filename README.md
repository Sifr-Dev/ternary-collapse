# ternary-collapse

Ternary quantization-aware training for small vision networks, with exact
combinatorial telemetry of what the learned filters actually are.

The study compares two weight-sharing regimes under 1.58-bit quantization
(weights in {-1, 0, +1}): a dense four-layer MLP (`BitLinear`) and VGG-11 with
3x3 ternary convolutions (`BitConv2d`), on CIFAR-10 and Fashion-MNIST, across
six arms and five seeds (60 runs). Every number in the paper is computed from
saved checkpoints and receipts under `artifacts/phase2/`: `3^9` filter-pattern
occupancy against a matched-sparsity null, D4 orbit canonicalization against a
spatial-permutation null, spectral and Hessian probes, a plasticity probe, and
a set of packed-ternary Triton kernels.

The manuscript is `paper/main.pdf` (19 pages). Its figures, tables and prose
numbers are generated from those receipts by `scripts/make_paper_figures.py`;
the per-claim verdicts are in `artifacts/phase2/scoreboard.json`, and the full
per-claim report is `artifacts/phase2/PHASE2_REPORT.md`.

## Headline findings

### 1. Filter collapse is real and localized

Naive 1.58-bit training occupies fewer `3^9` filter patterns than a
sparsity-matched i.i.d. null predicts. Over five seeds on the CIFAR-10 MLP the
slice-weighted excess collapse is 0.2509 [0.2488, 0.2529], against 0.0000
[-0.0008, 0.0008] for the stabilized arm.

That contrast is a difference in quantization scope, not an effect of
stabilization. The reading that stabilization reduces collapse is falsified:
the stabilized configuration sets `quant_first_last=false`, so all of the
difference sits in the one layer the naive arm quantizes and the stabilized arm
does not (`hidden_blocks.0.0`, collapse ratio 0.623 against 1.000 in the deeper
layers). On the layers both arms quantize the paired gaps are within 0.002 and
every interval spans zero (claim C2b, inconclusive). The collapse sits in the
widest, first quantized layer, which is the layer a quantization scope change
removes.

### 2. D4 orbit concentration is convolutional and local in depth

Against a within-filter spatial-permutation null, which keeps each filter's
value multiset and the layer's per-position marginals and shuffles only the
positions, the dense MLP shows no enrichment (R = 0.996 to 0.998,
indistinguishable from 1), while all four VGG-11 cells are enriched at
R = 1.123 to 1.179 over three seeds (42, 137, 256). Within the convolutional
stack the enrichment decays with depth toward about 1.04 in the deepest
convolutional layer, and sits at or below 1 in the classifier. It is a local
convolutional-layer effect, not a network-wide property of ternary weights.

### 3. Packed ternary kernels shrink weights but do not win wall latency

Four packed-ternary Triton kernels (2-bit packed weights, in-register decode)
were timed against the fastest of FP32, FP16, BF16 and `torch.compile` in the
same case: 0 of 90 timed cases ran faster than that baseline. The footprint win
is real, 8x to 16x fewer weight bytes. A grouped codebook path that
deduplicates repeated per-input-channel trit codes breaks even only below a
per-channel collapse ratio of 0.16 to 0.57, with a best measured speedup of
2.65x at the most collapsed point sampled, and the trained filters sit two to
six times above that threshold. The oracle gate passes on 231 cases (0
failures, 106 of them on real checkpoints, worst relative error 3.3e-06), so
this is a performance result rather than a correctness one.

## Reproduction

```bash
uv sync
uv run pytest -v
./scripts/reproduce_phase2.sh --from-receipts
```

`reproduce_phase2.sh --from-receipts` is CPU only. It regenerates the five
paper figures as vector PDF, SVG and PNG, the LaTeX tables and the number
macros from the receipts under `artifacts/phase2/`, compiles `paper/main.tex`
with `latexmk`, then runs the audit: no LaTeX errors, no undefined references
or citations, no missing macro values, no pending receipts, no negative zero,
no U+2014, no overfull hbox, and every `\input` target present. It exits
non-zero on any failure. Open `paper/main.pdf` for the manuscript.

The GPU work behind the receipts (multi-seed training, kernel benchmarks and
the probes) lives in `scripts/run_multiseed.py`, `scripts/bench_kernels.py` and
`scripts/probe_*.py`. The receipts they produce are committed, so none of it is
needed to rebuild the paper.

## Layout

- `src/tcollapse/`: quantization, telemetry, models, training engine, utilities
- `configs/`: dataset, MLP and VGG definitions
- `scripts/`: sweep drivers, telemetry and probe scripts, figure and table
  generation, the kernel benchmarks and the oracle gate
- `tests/`: unit tests for the quantizer, the null models, the D4 bijection,
  the permutation null and the spectral probe
- `results/<dataset>/<family>/<run>/seed_<seed>/`: per-run summaries and
  checkpoints
- `artifacts/phase2/`: the receipts the paper is built from, including the
  multi-seed telemetry, permutation null, spectral, Hessian and plasticity
  probes, the kernel receipts under `kernels/`, the run manifests, and the
  scoreboard
- `paper/`: manuscript, figures, generated tables and macros, bibliography,
  the citation audit and the receipt contract

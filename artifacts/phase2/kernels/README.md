# Packed 2-bit ternary kernels: scheme, protocol, reproduction

This folder holds the receipts of the Phase 2 packed-ternary kernel work:
`oracle.json` (correctness gate), `latency.json` (measured latencies against
PyTorch baselines), `crossover.json` (the measured break-even collapse ratio of
the codebook-deduplicated conv), and this README.

Everything is local. No dataset download is needed, no checkpoint is required
for timing, and every number below is produced by the two scripts in
`scripts/` on this host (RTX 4060 Laptop, 8 GB, sm_89, torch 2.6.0+cu124,
Triton 3.2.0).

## 1. Packing scheme

A trit `t` in {-1, 0, +1} is stored as a 2-bit unsigned code `c`:

| trit | code |
|------|------|
| 0    | 0b00 |
| +1   | 0b01 |
| -1   | 0b10 |

`0b11` is unused and decodes to 0. Decoding is branch-free integer arithmetic,

    t = (c & 1) - (c >> 1)

which is what every kernel evaluates per element, so no lookup table and no
conversion instruction is on the critical path. Four codes pack into one byte,
little-endian (trit `j` of a byte at bits `2j, 2j+1`), so a ternary matrix costs
exactly **2 bits per weight**: 16x smaller than FP32 and 8x smaller than FP16.
Rows are padded to a multiple of 16 columns, keeping every packed row 4-byte
aligned and every packed tile vectorizable.

The kernels unpack in registers, they never materialize an FP32 or int8 copy of
the weights in global memory. That is the whole point: the weight tile moves
from HBM at 2 bits per parameter and is expanded inside the SM.

### Linear layers

`q` (N, K) int8 trits plus the absmean scale `gamma` (a scalar for
`scale_mode="absmean"`, one value per output channel for
`scale_mode="per_channel_absmean"`) pack to a (N, ceil(K/16)*4) uint8 buffer.
The kernel unpacks a (BN, BK) tile per K-step, transposes it in shared memory
and accumulates through `tl.dot` in FP32. The scale is applied after the
accumulation, once per output channel.

### 3x3 convolution

Two weight layouts are used:

* **tap-major dense** `(9, OC, ceil(IC/16)*4)` uint8: one packed (OC, IC) plane
  per tap, so the kernel reads one tap for a block of output channels with
  contiguous bytes along the input-channel axis. Used by the dense packed conv,
  an implicit GEMM with `K = IC * 9`.
* **per-channel codebook** for the grouped-tap path: for every input channel,
  the unique 9-trit codes of that channel's filters plus an index per output
  channel. Codes are stored as int8 in a `(IC, U_max, 16)` buffer (padded to 16
  so the codebook dot satisfies the tensor-core K >= 16 constraint) and ordered
  by descending multiplicity.

## 2. What each kernel exploits

| kernel | file | idea | arithmetic |
|--------|------|------|-----------|
| `ternary_mm` | `kernels/triton_linear.py` | dense packed linear, in-register unpack, FP32 accumulate | 2*B*N*K FLOPs, 2 bits per weight from HBM |
| `ternary_mm_int8` | `kernels/triton_linear.py` | int8 activations x int8 trits, int32 accumulate on the imma path | exact integer parity, no FP32 rounding at all |
| `ternary_mm_skipzero` | `kernels/triton_linear.py` | zero-skip: per-row CSR list of nonzeros and signs, skips 1/3 of the MACs | 4 B index + 1 B sign per nonzero |
| `ternary_conv2d` | `kernels/triton_conv.py` | dense packed 3x3 implicit GEMM | 2*B*OC*IC*9*H*W FLOPs |
| `ternary_conv2d_grouped` | `kernels/triton_conv.py` | unique-codebook grouped tap: one tap reduction per unique code instead of per output channel | tap stage `BP*9*U` plus gather stage `BP*U*OC` per input channel |

The grouped path is the interesting one scientifically. For a layer with `OC`
output channels, `IC` input channels and `U` unique codes per input channel,

    dense   : 9 * OC            multiply-adds per input channel per pixel
    grouped : 9 * U  +  U * OC  (tap stage plus one-hot gather stage)

so grouped only wins once `U` falls below about `9 * OC / (9 + OC)`, that is
`U/OC < 9/(9+OC)`, which is 0.066 for OC = 128 and 0.017 for OC = 512.
Triton 3.2 has no code-axis `tl.gather`, so the gather stage is materialized as
a one-hot selector matmul, which is what makes the second term `U * OC` instead
of `U`. `crossover.json` reports the measured ratio at which the real trained
filters would have to sit, next to the collapse ratios those filters actually
have.

## 3. Correctness gate

`scripts/kernel_oracle.py` compares every kernel against an unpacked float64
reference on the real quantized layer shapes of this repository (VGG-11 and
4-layer MLP at CIFAR-10 and Fashion-MNIST resolutions) and on randomized
shapes. Rules:

* FP32-accumulation kernels must land within 1e-4 absolute of the float64
  reference, or, where that bound is unreachable because FP32 accumulation
  round-off at that contraction depth exceeds it for *any* implementation
  (measured against cuBLAS/cuDNN FP32 on the same inputs), within 1.5x of the
  FP32 baseline error and below 1e-5 relative. Both numbers are recorded per
  case so the distinction is auditable.
* Integer-accumulation kernels must match the int64 reference product exactly,
  with zero tolerance.
* Pack/unpack must be bitwise exact.
* Zero mismatches are allowed. A kernel that fails at a shape is reported as
  unsupported there and `scripts/bench_kernels.py` refuses to time it.

## 4. Benchmark protocol

* Latency: CUDA events per iteration, `--warmup` untimed iterations then
  `--reps` timed ones, reported as median with the interquartile range.
* Batch sizes 1, 16, 64, 256; real layer shapes from the models in `src/`.
* Baselines: `torch.nn.Linear` / `torch.nn.Conv2d` in FP32, FP16 and BF16 (the
  FP16 and BF16 paths are what cuBLAS/cuDNN dispatch to Tensor Cores for), plus
  `torch.compile` of the FP32 and FP16 module. TF32 is disabled so the FP32
  baseline is a real FP32 baseline.
* Reported: wall latency, weight bytes, bits per parameter, compression ratio
  against FP32, effective weight bandwidth in GB/s, achieved GFLOP/s and peak
  VRAM. `weight_gbps` is weight bytes over latency, the metric that matters in
  the memory-bound regime (batch 1 and small footprints).
* One GPU process at a time. Each slot takes the project lock
  (`flock /home/sifr/.cache/ternary-gpu.lock`) for a few minutes only.

## 5. Weights used for timing

Trained checkpoints are gitignored and are absent on this host, so the timing
weights are synthetic: gaussian weights pushed through the repository's own
quantizer (`tcollapse.quant.ops.quantize_weight`), which reproduces the
measured marginal statistics of the trained ternary weights (zero fraction
about 0.34, +1 and -1 about 0.33 each, on the committed seed-42 runs). Kernel
latency depends on shape, dtype and the nonzero count, all of which the
synthetic weights reproduce; it does not depend on learned structure. The
grouped-tap sweep controls the collapse ratio explicitly rather than hoping it
falls out of a random draw. `scripts/kernel_oracle.py` picks up real
checkpoints automatically (`kernels/cases.py::real_ternary_layers`) and re-runs
on them as soon as any exist.

## 6. Reproduce

    cd /home/sifr/.capy/work/tc-kernels
    PY=/home/sifr/ternary-collapse/.venv/bin/python
    LOCK=/home/sifr/.cache/ternary-gpu.lock

    # correctness gate (about 1 GPU minute including Triton compile)
    flock -w 5400 $LOCK timeout 600 $PY scripts/kernel_oracle.py

    # latency, in short slots, each stage resumable
    flock -w 5400 $LOCK timeout 400 $PY scripts/bench_kernels.py --stage mm
    flock -w 5400 $LOCK timeout 400 $PY scripts/bench_kernels.py --stage conv
    flock -w 5400 $LOCK timeout 400 $PY scripts/bench_kernels.py --stage sweep

    # markdown tables below, regenerated from the receipts
    $PY scripts/kernel_tables.py

## 7. Results

<!-- TABLES:START -->
<!-- TABLES:END -->

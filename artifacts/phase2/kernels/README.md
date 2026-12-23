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

* Latency: CUDA events. Both an amortized number (a burst of 10 launches per
  sample, elapsed divided by 10, so back-to-back launches overlap and the
  result reflects GPU work) and a single-shot number (one launch per sample,
  including the per-launch cost) are recorded per case; on this device the
  empty-kernel floor is about 14 us amortized and 27 us single shot, which
  matters for every layer below a few hundred microseconds. `--warmup` untimed
  iterations, `--reps` timed samples, median and interquartile range reported.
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

    # latency, in short slots, each stage resumable (re-running a stage skips
    # cases already present in latency.json / crossover.json)
    flock -w 5400 $LOCK timeout 300 $PY scripts/bench_kernels.py --stage mm
    flock -w 5400 $LOCK timeout 300 $PY scripts/bench_kernels.py --stage conv
    flock -w 5400 $LOCK timeout 200 $PY scripts/bench_kernels.py --stage bigmm
    flock -w 5400 $LOCK timeout 300 $PY scripts/bench_kernels.py --stage sweep

    # markdown tables below, regenerated from the receipts
    $PY scripts/kernel_tables.py

## 7. Results

<!-- TABLES:START -->
### 7.1 Correctness gate

Oracle: **231 cases, 0 mismatches** (24 exact, 189 within 1e-4 absolute, 0 within the FP32-accumulation-order bound, 18 unsupported). Device: NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.6.0+cu124, triton 3.2.0.

| kernel | cases | exact | abs < 1e-4 | order bound | unsupported | fail | worst abs diff | worst rel |
|---|---|---|---|---|---|---|---|---|
| `pack.unpack_trits` | 6 | 6 | 0 | 0 | 0 | 0 | 0.00e+00 | 0.0e+00 |
| `ternary_conv2d` | 56 | 0 | 56 | 0 | 0 | 0 | 2.00e-05 | 1.5e-07 |
| `ternary_conv2d_grouped` | 6 | 0 | 6 | 0 | 0 | 0 | 1.87e-06 | 1.4e-07 |
| `ternary_mm` | 109 | 0 | 109 | 0 | 0 | 0 | 2.19e-05 | 1.9e-07 |
| `ternary_mm (tf32)` | 18 | 0 | 0 | 0 | 18 | 0 | 0.00e+00 | 0.0e+00 |
| `ternary_mm_int8` | 18 | 18 | 0 | 0 | 0 | 0 | 0.00e+00 | 0.0e+00 |
| `ternary_mm_skipzero` | 18 | 0 | 18 | 0 | 0 | 0 | 3.69e-05 | 2.3e-07 |

### 7.2 Linear layers

**mm/10x512/B1** (n=10, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.014 | 0.014-0.016 | 1 | 1.4 | 32.00 |
| `torch_fp16` | 0.016 | 0.015-0.017 | 1 | 0.6 | 16.00 |
| `torch_bf16` | 0.014 | 0.014-0.015 | 1 | 0.7 | 16.00 |
| `torch_compile_fp32` | 0.042 | 0.041-0.048 | 0 | 0.5 | 32.00 |
| `torch_compile_fp16` | 0.056 | 0.055-0.060 | 0 | 0.2 | 16.00 |
| `ternary_mm_packed` | 0.038 | 0.035-0.041 | 0 | 0.0 | 2.06 |
| `ternary_mm_int8` | 0.058 | 0.057-0.061 | 0 | 0.0 | 2.06 |
| `ternary_mm_skipzero` | 0.047 | 0.044-0.052 | 0 | 0.4 | 28.64 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.37x** (0.038 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.25x** (0.058 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.30x** (0.047 vs 0.014 ms)

**mm/10x512/B16** (n=10, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.018 | 0.016-0.020 | 9 | 1.2 | 32.00 |
| `torch_fp16` | 0.016 | 0.015-0.018 | 10 | 0.6 | 16.00 |
| `torch_bf16` | 0.018 | 0.015-0.019 | 9 | 0.6 | 16.00 |
| `torch_compile_fp32` | 0.061 | 0.059-0.069 | 3 | 0.3 | 32.00 |
| `torch_compile_fp16` | 0.077 | 0.072-0.093 | 2 | 0.1 | 16.00 |
| `ternary_mm_packed` | 0.037 | 0.036-0.038 | 4 | 0.0 | 2.06 |
| `ternary_mm_int8` | 0.057 | 0.055-0.057 | 3 | 0.0 | 2.06 |
| `ternary_mm_skipzero` | 0.044 | 0.043-0.047 | 3 | 0.4 | 28.64 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.43x** (0.037 vs 0.016 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.28x** (0.057 vs 0.016 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.36x** (0.044 vs 0.016 ms)

**mm/10x512/B64** (n=10, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.018 | 0.016-0.019 | 37 | 1.2 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.016 | 42 | 0.7 | 16.00 |
| `torch_bf16` | 0.018 | 0.017-0.020 | 37 | 0.6 | 16.00 |
| `torch_compile_fp32` | 0.059 | 0.057-0.062 | 11 | 0.3 | 32.00 |
| `torch_compile_fp16` | 0.073 | 0.071-0.074 | 9 | 0.1 | 16.00 |
| `ternary_mm_packed` | 0.039 | 0.036-0.042 | 17 | 0.0 | 2.06 |
| `ternary_mm_int8` | 0.058 | 0.057-0.060 | 11 | 0.0 | 2.06 |
| `ternary_mm_skipzero` | 0.050 | 0.047-0.051 | 9 | 0.4 | 28.64 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.40x** (0.039 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.27x** (0.058 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.31x** (0.050 vs 0.015 ms)

**mm/10x512/B256** (n=10, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.018 | 0.017-0.019 | 148 | 1.2 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.018 | 177 | 0.7 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.015 | 179 | 0.7 | 16.00 |
| `torch_compile_fp32` | 0.056 | 0.055-0.060 | 47 | 0.4 | 32.00 |
| `torch_compile_fp16` | 0.070 | 0.070-0.072 | 37 | 0.1 | 16.00 |
| `ternary_mm_packed` | 0.036 | 0.035-0.037 | 74 | 0.0 | 2.06 |
| `ternary_mm_int8` | 0.055 | 0.054-0.055 | 48 | 0.0 | 2.06 |
| `ternary_mm_skipzero` | 0.044 | 0.044-0.045 | 41 | 0.4 | 28.64 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.41x** (0.036 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.27x** (0.055 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.33x** (0.044 vs 0.015 ms)

**mm/1024x1024/B1** (n=1024, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.013 | 0.013-0.014 | 157 | 314.9 | 32.00 |
| `torch_fp16` | 0.015 | 0.014-0.015 | 144 | 144.4 | 16.00 |
| `torch_bf16` | 0.014 | 0.013-0.014 | 155 | 155.2 | 16.00 |
| `torch_compile_fp32` | 0.033 | 0.032-0.035 | 63 | 126.6 | 32.00 |
| `torch_compile_fp16` | 0.049 | 0.048-0.051 | 43 | 42.7 | 16.00 |
| `ternary_mm_packed` | 0.036 | 0.035-0.037 | 59 | 7.5 | 2.03 |
| `ternary_mm_int8` | 0.058 | 0.057-0.064 | 36 | 4.6 | 2.03 |
| `ternary_mm_skipzero` | 0.074 | 0.074-0.075 | 20 | 51.2 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_fp32`: **0.37x** (0.036 vs 0.013 ms)
`ternary_mm_int8` vs best baseline `torch_fp32`: **0.23x** (0.058 vs 0.013 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp32`: **0.18x** (0.074 vs 0.013 ms)

**mm/1024x1024/B16** (n=1024, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.032 | 0.032-0.032 | 1049 | 131.1 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.016 | 2228 | 139.3 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.015 | 2229 | 139.3 | 16.00 |
| `torch_compile_fp32` | 0.037 | 0.035-0.039 | 907 | 113.3 | 32.00 |
| `torch_compile_fp16` | 0.050 | 0.050-0.051 | 666 | 41.6 | 16.00 |
| `ternary_mm_packed` | 0.080 | 0.080-0.080 | 420 | 3.3 | 2.03 |
| `ternary_mm_int8` | 0.058 | 0.057-0.059 | 582 | 4.6 | 2.03 |
| `ternary_mm_skipzero` | 0.148 | 0.148-0.149 | 156 | 25.6 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.19x** (0.080 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.26x** (0.058 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.10x** (0.148 vs 0.015 ms)

**mm/1024x1024/B64** (n=1024, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.023 | 0.023-0.024 | 5724 | 178.9 | 32.00 |
| `torch_fp16` | 0.015 | 0.014-0.015 | 9170 | 143.3 | 16.00 |
| `torch_bf16` | 0.015 | 0.014-0.015 | 9241 | 144.4 | 16.00 |
| `torch_compile_fp32` | 0.037 | 0.035-0.038 | 3626 | 113.3 | 32.00 |
| `torch_compile_fp16` | 0.051 | 0.050-0.053 | 2627 | 41.0 | 16.00 |
| `ternary_mm_packed` | 0.102 | 0.102-0.102 | 1314 | 2.6 | 2.03 |
| `ternary_mm_int8` | 0.057 | 0.057-0.058 | 2349 | 4.7 | 2.03 |
| `ternary_mm_skipzero` | 0.526 | 0.521-0.527 | 176 | 7.2 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.14x** (0.102 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.25x** (0.057 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.03x** (0.526 vs 0.015 ms)

**mm/1024x1024/B256** (n=1024, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.074 | 0.074-0.075 | 7263 | 56.7 | 32.00 |
| `torch_fp16` | 0.028 | 0.028-0.028 | 18996 | 74.2 | 16.00 |
| `torch_bf16` | 0.031 | 0.031-0.031 | 17476 | 68.3 | 16.00 |
| `torch_compile_fp32` | 0.083 | 0.082-0.083 | 6497 | 50.8 | 32.00 |
| `torch_compile_fp16` | 0.062 | 0.061-0.064 | 8617 | 33.7 | 16.00 |
| `ternary_mm_packed` | 0.102 | 0.102-0.103 | 5243 | 2.6 | 2.03 |
| `ternary_mm_int8` | 0.084 | 0.083-0.084 | 6413 | 3.2 | 2.03 |
| `ternary_mm_skipzero` | 2.11 | 2.07-2.18 | 176 | 1.8 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.28x** (0.102 vs 0.028 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.34x** (0.084 vs 0.028 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.01x** (2.11 vs 0.028 ms)

**mm/1024x3072/B1** (n=1024, k=3072, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.056 | 0.055-0.057 | 113 | 226.1 | 32.00 |
| `torch_fp16` | 0.021 | 0.021-0.022 | 293 | 293.3 | 16.00 |
| `torch_bf16` | 0.014 | 0.014-0.014 | 449 | 448.6 | 16.00 |
| `torch_compile_fp32` | 0.057 | 0.056-0.060 | 110 | 219.8 | 32.00 |
| `torch_compile_fp16` | 0.049 | 0.048-0.051 | 128 | 128.5 | 16.00 |
| `ternary_mm_packed` | 0.062 | 0.061-0.062 | 102 | 12.8 | 2.01 |
| `ternary_mm_int8` | 0.106 | 0.105-0.106 | 60 | 7.5 | 2.01 |
| `ternary_mm_skipzero` | 0.176 | 0.174-0.177 | 25 | 63.2 | 28.30 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.23x** (0.062 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.13x** (0.106 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.08x** (0.176 vs 0.014 ms)

**mm/1024x3072/B16** (n=1024, k=3072, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.087 | 0.086-0.087 | 1160 | 145.1 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.016 | 6598 | 412.3 | 16.00 |
| `torch_bf16` | 0.017 | 0.017-0.018 | 5874 | 367.1 | 16.00 |
| `torch_compile_fp32` | 0.088 | 0.088-0.089 | 1138 | 142.2 | 32.00 |
| `torch_compile_fp16` | 0.051 | 0.050-0.055 | 1962 | 122.7 | 16.00 |
| `ternary_mm_packed` | 0.230 | 0.229-0.243 | 438 | 3.4 | 2.01 |
| `ternary_mm_int8` | 0.107 | 0.107-0.108 | 940 | 7.4 | 2.01 |
| `ternary_mm_skipzero` | 0.405 | 0.403-0.408 | 171 | 27.5 | 28.30 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.07x** (0.230 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.14x** (0.107 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.04x** (0.405 vs 0.015 ms)

**mm/1024x3072/B64** (n=1024, k=3072, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.050 | 0.050-0.050 | 8058 | 251.8 | 32.00 |
| `torch_fp16` | 0.020 | 0.020-0.020 | 20480 | 320.0 | 16.00 |
| `torch_bf16` | 0.020 | 0.020-0.020 | 20537 | 320.9 | 16.00 |
| `torch_compile_fp32` | 0.053 | 0.052-0.055 | 7571 | 236.6 | 32.00 |
| `torch_compile_fp16` | 0.053 | 0.053-0.054 | 7566 | 118.2 | 16.00 |
| `ternary_mm_packed` | 0.296 | 0.295-0.297 | 1361 | 2.7 | 2.01 |
| `ternary_mm_int8` | 0.112 | 0.111-0.112 | 3604 | 7.1 | 2.01 |
| `ternary_mm_skipzero` | 1.52 | 1.51-1.58 | 183 | 7.3 | 28.30 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.07x** (0.296 vs 0.020 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.18x** (0.112 vs 0.020 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.01x** (1.52 vs 0.020 ms)

**mm/1024x3072/B256** (n=1024, k=3072, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.265 | 0.240-0.267 | 6075 | 47.5 | 32.00 |
| `torch_fp16` | 0.067 | 0.067-0.068 | 23904 | 93.4 | 16.00 |
| `torch_bf16` | 0.067 | 0.067-0.068 | 23909 | 93.4 | 16.00 |
| `torch_compile_fp32` | 0.284 | 0.280-0.287 | 5670 | 44.3 | 32.00 |
| `torch_compile_fp16` | 0.096 | 0.096-0.098 | 16697 | 65.2 | 16.00 |
| `ternary_mm_packed` | 0.295 | 0.295-0.296 | 5452 | 2.7 | 2.01 |
| `ternary_mm_int8` | 0.251 | 0.238-0.263 | 6412 | 3.1 | 2.01 |
| `ternary_mm_skipzero` | 6.62 | 6.50-6.64 | 168 | 1.7 | 28.30 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.23x** (0.295 vs 0.067 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.27x** (0.251 vs 0.067 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.01x** (6.62 vs 0.067 ms)

**mm/1024x784/B1** (n=1024, k=784, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.018 | 0.018-0.019 | 90 | 179.4 | 32.00 |
| `torch_fp16` | 0.016 | 0.014-0.016 | 103 | 103.2 | 16.00 |
| `torch_bf16` | 0.014 | 0.014-0.015 | 116 | 115.7 | 16.00 |
| `torch_compile_fp32` | 0.044 | 0.042-0.046 | 37 | 73.3 | 32.00 |
| `torch_compile_fp16` | 0.054 | 0.048-0.078 | 30 | 29.6 | 16.00 |
| `ternary_mm_packed` | 0.036 | 0.034-0.038 | 45 | 5.8 | 2.04 |
| `ternary_mm_int8` | 0.056 | 0.054-0.058 | 29 | 3.6 | 2.04 |
| `ternary_mm_skipzero` | 0.062 | 0.062-0.062 | 18 | 47.1 | 29.16 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.39x** (0.036 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.25x** (0.056 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.22x** (0.062 vs 0.014 ms)

**mm/1024x784/B16** (n=1024, k=784, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.026 | 0.026-0.027 | 975 | 121.9 | 32.00 |
| `torch_fp16` | 0.016 | 0.015-0.017 | 1649 | 103.1 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.015 | 1709 | 106.8 | 16.00 |
| `torch_compile_fp32` | 0.053 | 0.051-0.056 | 485 | 60.6 | 32.00 |
| `torch_compile_fp16` | 0.052 | 0.051-0.054 | 492 | 30.8 | 16.00 |
| `ternary_mm_packed` | 0.058 | 0.058-0.058 | 442 | 3.5 | 2.04 |
| `ternary_mm_int8` | 0.056 | 0.055-0.057 | 460 | 3.7 | 2.04 |
| `ternary_mm_skipzero` | 0.087 | 0.083-0.089 | 204 | 33.6 | 29.16 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.26x** (0.058 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.27x** (0.056 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.17x** (0.087 vs 0.015 ms)

**mm/1024x784/B64** (n=1024, k=784, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.020 | 0.020-0.020 | 5094 | 159.2 | 32.00 |
| `torch_fp16` | 0.014 | 0.014-0.015 | 7207 | 112.6 | 16.00 |
| `torch_bf16` | 0.015 | 0.014-0.015 | 6995 | 109.3 | 16.00 |
| `torch_compile_fp32` | 0.055 | 0.054-0.058 | 1857 | 58.0 | 32.00 |
| `torch_compile_fp16` | 0.051 | 0.050-0.052 | 2005 | 31.3 | 16.00 |
| `ternary_mm_packed` | 0.087 | 0.086-0.087 | 1187 | 2.4 | 2.04 |
| `ternary_mm_int8` | 0.056 | 0.055-0.057 | 1828 | 3.6 | 2.04 |
| `ternary_mm_skipzero` | 0.270 | 0.268-0.271 | 263 | 10.9 | 29.16 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.16x** (0.087 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.25x** (0.056 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.05x** (0.270 vs 0.014 ms)

**mm/1024x784/B256** (n=1024, k=784, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.054 | 0.054-0.055 | 7574 | 59.2 | 32.00 |
| `torch_fp16` | 0.025 | 0.025-0.026 | 16159 | 63.1 | 16.00 |
| `torch_bf16` | 0.025 | 0.025-0.026 | 16120 | 63.0 | 16.00 |
| `torch_compile_fp32` | 0.061 | 0.060-0.065 | 6707 | 52.4 | 32.00 |
| `torch_compile_fp16` | 0.060 | 0.060-0.066 | 6804 | 26.6 | 16.00 |
| `ternary_mm_packed` | 0.098 | 0.097-0.099 | 4195 | 2.1 | 2.04 |
| `ternary_mm_int8` | 0.057 | 0.056-0.058 | 7169 | 3.6 | 2.04 |
| `ternary_mm_skipzero` | 1.01 | 1.01-1.01 | 282 | 2.9 | 29.16 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.26x** (0.098 vs 0.025 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.44x** (0.057 vs 0.025 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.03x** (1.01 vs 0.025 ms)

**mm/512x1024/B1** (n=512, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.014 | 0.013-0.016 | 76 | 151.1 | 32.00 |
| `torch_fp16` | 0.014 | 0.013-0.015 | 77 | 77.0 | 16.00 |
| `torch_bf16` | 0.014 | 0.014-0.014 | 77 | 76.9 | 16.00 |
| `torch_compile_fp32` | 0.039 | 0.037-0.042 | 27 | 53.6 | 32.00 |
| `torch_compile_fp16` | 0.050 | 0.050-0.051 | 21 | 20.9 | 16.00 |
| `ternary_mm_packed` | 0.035 | 0.034-0.036 | 30 | 3.9 | 2.03 |
| `ternary_mm_int8` | 0.056 | 0.055-0.058 | 19 | 2.4 | 2.03 |
| `ternary_mm_skipzero` | 0.065 | 0.054-0.071 | 11 | 29.1 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.39x** (0.035 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.24x** (0.056 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.21x** (0.065 vs 0.014 ms)

**mm/512x1024/B16** (n=512, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.017 | 0.017-0.018 | 970 | 121.2 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.017 | 1118 | 69.9 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.016 | 1130 | 70.6 | 16.00 |
| `torch_compile_fp32` | 0.057 | 0.056-0.062 | 294 | 36.8 | 32.00 |
| `torch_compile_fp16` | 0.055 | 0.051-0.066 | 306 | 19.1 | 16.00 |
| `ternary_mm_packed` | 0.069 | 0.069-0.070 | 242 | 1.9 | 2.03 |
| `ternary_mm_int8` | 0.057 | 0.056-0.065 | 292 | 2.3 | 2.03 |
| `ternary_mm_skipzero` | 0.087 | 0.087-0.089 | 133 | 21.8 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.21x** (0.069 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.26x** (0.057 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.17x** (0.087 vs 0.015 ms)

**mm/512x1024/B64** (n=512, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.017 | 0.017-0.018 | 3858 | 120.6 | 32.00 |
| `torch_fp16` | 0.018 | 0.018-0.019 | 3682 | 57.5 | 16.00 |
| `torch_bf16` | 0.017 | 0.017-0.018 | 3858 | 60.3 | 16.00 |
| `torch_compile_fp32` | 0.056 | 0.053-0.057 | 1209 | 37.8 | 32.00 |
| `torch_compile_fp16` | 0.054 | 0.053-0.055 | 1241 | 19.4 | 16.00 |
| `ternary_mm_packed` | 0.070 | 0.066-0.070 | 965 | 1.9 | 2.03 |
| `ternary_mm_int8` | 0.057 | 0.056-0.057 | 1184 | 2.3 | 2.03 |
| `ternary_mm_skipzero` | 0.276 | 0.268-0.278 | 168 | 6.9 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_fp32`: **0.25x** (0.070 vs 0.017 ms)
`ternary_mm_int8` vs best baseline `torch_fp32`: **0.31x** (0.057 vs 0.017 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp32`: **0.06x** (0.276 vs 0.017 ms)

**mm/512x1024/B256** (n=512, k=1024, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.051 | 0.049-0.051 | 5258 | 41.1 | 32.00 |
| `torch_fp16` | 0.017 | 0.017-0.017 | 15658 | 61.2 | 16.00 |
| `torch_bf16` | 0.017 | 0.017-0.017 | 15697 | 61.3 | 16.00 |
| `torch_compile_fp32` | 0.061 | 0.059-0.064 | 4392 | 34.3 | 32.00 |
| `torch_compile_fp16` | 0.050 | 0.050-0.052 | 5323 | 20.8 | 16.00 |
| `ternary_mm_packed` | 0.070 | 0.066-0.070 | 3859 | 1.9 | 2.03 |
| `ternary_mm_int8` | 0.058 | 0.057-0.059 | 4623 | 2.3 | 2.03 |
| `ternary_mm_skipzero` | 1.01 | 1.01-1.01 | 184 | 1.9 | 29.01 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.25x** (0.070 vs 0.017 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.29x** (0.058 vs 0.017 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.02x** (1.01 vs 0.017 ms)

**mm/512x512/B1** (n=512, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.017 | 0.014-0.018 | 31 | 62.3 | 32.00 |
| `torch_fp16` | 0.014 | 0.014-0.014 | 38 | 37.5 | 16.00 |
| `torch_bf16` | 0.015 | 0.014-0.017 | 36 | 35.8 | 16.00 |
| `torch_compile_fp32` | 0.040 | 0.038-0.043 | 13 | 26.0 | 32.00 |
| `torch_compile_fp16` | 0.061 | 0.056-0.074 | 9 | 8.5 | 16.00 |
| `ternary_mm_packed` | 0.033 | 0.033-0.035 | 16 | 2.0 | 2.06 |
| `ternary_mm_int8` | 0.055 | 0.054-0.060 | 10 | 1.2 | 2.06 |
| `ternary_mm_skipzero` | 0.055 | 0.050-0.057 | 7 | 17.5 | 29.66 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.42x** (0.033 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.26x** (0.055 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.25x** (0.055 vs 0.014 ms)

**mm/512x512/B16** (n=512, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.014 | 0.013-0.014 | 615 | 76.9 | 32.00 |
| `torch_fp16` | 0.018 | 0.015-0.019 | 471 | 29.5 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.016 | 560 | 35.0 | 16.00 |
| `torch_compile_fp32` | 0.053 | 0.051-0.055 | 159 | 19.9 | 32.00 |
| `torch_compile_fp16` | 0.072 | 0.071-0.074 | 116 | 7.3 | 16.00 |
| `ternary_mm_packed` | 0.043 | 0.039-0.043 | 197 | 1.6 | 2.06 |
| `ternary_mm_int8` | 0.056 | 0.054-0.058 | 151 | 1.2 | 2.06 |
| `ternary_mm_skipzero` | 0.057 | 0.056-0.058 | 101 | 17.0 | 29.66 |

`ternary_mm_packed` vs best baseline `torch_fp32`: **0.32x** (0.043 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_fp32`: **0.25x** (0.056 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp32`: **0.24x** (0.057 vs 0.014 ms)

**mm/512x512/B64** (n=512, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.017 | 0.016-0.018 | 1968 | 61.5 | 32.00 |
| `torch_fp16` | 0.015 | 0.015-0.016 | 2270 | 35.5 | 16.00 |
| `torch_bf16` | 0.015 | 0.015-0.017 | 2199 | 34.4 | 16.00 |
| `torch_compile_fp32` | 0.058 | 0.054-0.067 | 583 | 18.2 | 32.00 |
| `torch_compile_fp16` | 0.074 | 0.070-0.085 | 456 | 7.1 | 16.00 |
| `ternary_mm_packed` | 0.037 | 0.037-0.038 | 898 | 1.8 | 2.06 |
| `ternary_mm_int8` | 0.056 | 0.055-0.061 | 595 | 1.2 | 2.06 |
| `ternary_mm_skipzero` | 0.151 | 0.135-0.151 | 154 | 6.5 | 29.66 |

`ternary_mm_packed` vs best baseline `torch_fp16`: **0.40x** (0.037 vs 0.015 ms)
`ternary_mm_int8` vs best baseline `torch_fp16`: **0.26x** (0.056 vs 0.015 ms)
`ternary_mm_skipzero` vs best baseline `torch_fp16`: **0.10x** (0.151 vs 0.015 ms)

**mm/512x512/B256** (n=512, k=512, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.027 | 0.027-0.027 | 4946 | 38.6 | 32.00 |
| `torch_fp16` | 0.015 | 0.014-0.016 | 9068 | 35.4 | 16.00 |
| `torch_bf16` | 0.014 | 0.014-0.014 | 9781 | 38.2 | 16.00 |
| `torch_compile_fp32` | 0.057 | 0.056-0.062 | 2337 | 18.3 | 32.00 |
| `torch_compile_fp16` | 0.074 | 0.068-0.095 | 1818 | 7.1 | 16.00 |
| `ternary_mm_packed` | 0.037 | 0.037-0.038 | 3606 | 1.8 | 2.06 |
| `ternary_mm_int8` | 0.059 | 0.057-0.062 | 2262 | 1.1 | 2.06 |
| `ternary_mm_skipzero` | 0.519 | 0.517-0.539 | 179 | 1.9 | 29.66 |

`ternary_mm_packed` vs best baseline `torch_bf16`: **0.37x** (0.037 vs 0.014 ms)
`ternary_mm_int8` vs best baseline `torch_bf16`: **0.23x** (0.059 vs 0.014 ms)
`ternary_mm_skipzero` vs best baseline `torch_bf16`: **0.03x** (0.519 vs 0.014 ms)

### 7.3 3x3 convolution

**conv/fmnist/features.0/B1** (ic=1, oc=64, h=28, w=28, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.016 | 0.016-0.017 | 55 | 0.1 | 32.00 |
| `torch_fp16` | 0.021 | 0.021-0.022 | 42 | 0.1 | 16.00 |
| `torch_bf16` | 0.018 | 0.017-0.019 | 50 | 0.1 | 16.00 |
| `torch_compile_fp32` | 0.066 | 0.065-0.069 | 14 | 0.0 | 32.00 |
| `ternary_conv2d_packed` | 0.043 | 0.042-0.044 | 21 | 0.1 | 32.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.38x** (0.043 vs 0.016 ms)

**conv/fmnist/features.0/B16** (ic=1, oc=64, h=28, w=28, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.021 | 0.021-0.022 | 688 | 0.1 | 32.00 |
| `torch_fp16` | 0.019 | 0.019-0.019 | 776 | 0.1 | 16.00 |
| `torch_bf16` | 0.018 | 0.018-0.019 | 788 | 0.1 | 16.00 |
| `torch_compile_fp32` | 0.075 | 0.074-0.078 | 192 | 0.0 | 32.00 |
| `ternary_conv2d_packed` | 0.099 | 0.099-0.099 | 146 | 0.0 | 32.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.18x** (0.099 vs 0.018 ms)

**conv/fmnist/features.0/B64** (ic=1, oc=64, h=28, w=28, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.043 | 0.043-0.044 | 1331 | 0.1 | 32.00 |
| `torch_fp16` | 0.044 | 0.044-0.044 | 1316 | 0.0 | 16.00 |
| `torch_bf16` | 0.057 | 0.057-0.057 | 1011 | 0.0 | 16.00 |
| `torch_compile_fp32` | 0.076 | 0.076-0.079 | 759 | 0.0 | 32.00 |
| `ternary_conv2d_packed` | 0.315 | 0.313-0.316 | 184 | 0.0 | 32.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.14x** (0.315 vs 0.043 ms)

**conv/fmnist/features.0/B256** (ic=1, oc=64, h=28, w=28, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.234 | 0.224-0.244 | 986 | 0.0 | 32.00 |
| `torch_fp16` | 0.134 | 0.132-0.135 | 1720 | 0.0 | 16.00 |
| `torch_bf16` | 0.203 | 0.202-0.205 | 1141 | 0.0 | 16.00 |
| `torch_compile_fp32` | 0.230 | 0.228-0.250 | 1005 | 0.0 | 32.00 |
| `ternary_conv2d_packed` | 1.26 | 1.23-1.28 | 183 | 0.0 | 32.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.11x** (1.26 vs 0.134 ms)

**conv/fmnist/features.6/B1** (ic=128, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.025 | 0.024-0.029 | 1174 | 47.9 | 32.00 |
| `torch_fp16` | 0.032 | 0.032-0.035 | 903 | 18.4 | 16.00 |
| `torch_bf16` | 0.032 | 0.032-0.032 | 899 | 18.4 | 16.00 |
| `torch_compile_fp32` | 0.075 | 0.073-0.078 | 385 | 15.7 | 32.00 |
| `ternary_conv2d_packed` | 0.046 | 0.044-0.046 | 630 | 1.6 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.54x** (0.046 vs 0.025 ms)

**conv/fmnist/features.6/B16** (ic=128, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.096 | 0.096-0.097 | 4810 | 12.3 | 32.00 |
| `torch_fp16` | 0.038 | 0.038-0.038 | 12238 | 15.6 | 16.00 |
| `torch_bf16` | 0.038 | 0.038-0.038 | 12238 | 15.6 | 16.00 |
| `torch_compile_fp32` | 0.100 | 0.100-0.101 | 4610 | 11.8 | 32.00 |
| `ternary_conv2d_packed` | 0.200 | 0.198-0.201 | 2308 | 0.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.19x** (0.200 vs 0.038 ms)

**conv/fmnist/features.6/B64** (ic=128, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.330 | 0.329-0.356 | 5600 | 3.6 | 32.00 |
| `torch_fp16` | 0.112 | 0.111-0.112 | 16587 | 5.3 | 16.00 |
| `torch_bf16` | 0.110 | 0.107-0.113 | 16882 | 5.4 | 16.00 |
| `torch_compile_fp32` | 0.340 | 0.335-0.357 | 5442 | 3.5 | 32.00 |
| `ternary_conv2d_packed` | 0.713 | 0.711-0.733 | 2595 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.15x** (0.713 vs 0.110 ms)

**conv/fmnist/features.6/B256** (ic=128, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 1.44 | 1.41-1.44 | 5151 | 0.8 | 32.00 |
| `torch_fp16` | 0.347 | 0.325-0.351 | 21336 | 1.7 | 16.00 |
| `torch_bf16` | 0.324 | 0.323-0.325 | 22847 | 1.8 | 16.00 |
| `torch_compile_fp32` | 1.44 | 1.41-1.46 | 5125 | 0.8 | 32.00 |
| `ternary_conv2d_packed` | 2.87 | 2.84-2.90 | 2582 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.11x** (2.87 vs 0.324 ms)

**conv/cifar10/features.6/B1** (ic=128, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.041 | 0.040-0.041 | 927 | 29.0 | 32.00 |
| `torch_fp16` | 0.047 | 0.046-0.051 | 811 | 12.7 | 16.00 |
| `torch_bf16` | 0.052 | 0.047-0.058 | 723 | 11.3 | 16.00 |
| `torch_compile_fp32` | 0.056 | 0.055-0.057 | 672 | 21.0 | 32.00 |
| `ternary_conv2d_packed` | 0.079 | 0.078-0.081 | 479 | 0.9 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.52x** (0.079 vs 0.041 ms)

**conv/cifar10/features.6/B16** (ic=128, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.132 | 0.131-0.133 | 4573 | 8.9 | 32.00 |
| `torch_fp16` | 0.068 | 0.067-0.069 | 8937 | 8.7 | 16.00 |
| `torch_bf16` | 0.068 | 0.067-0.070 | 8937 | 8.7 | 16.00 |
| `torch_compile_fp32` | 0.148 | 0.147-0.149 | 4074 | 8.0 | 32.00 |
| `ternary_conv2d_packed` | 0.319 | 0.317-0.324 | 1890 | 0.2 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.21x** (0.319 vs 0.068 ms)

**conv/cifar10/features.6/B64** (ic=128, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.143 | 0.141-0.145 | 16916 | 8.3 | 32.00 |
| `torch_fp16` | 0.155 | 0.154-0.157 | 15624 | 3.8 | 16.00 |
| `torch_bf16` | 0.156 | 0.155-0.158 | 15522 | 3.8 | 16.00 |
| `torch_compile_fp32` | 0.158 | 0.157-0.160 | 15339 | 7.5 | 32.00 |
| `ternary_conv2d_packed` | 1.10 | 1.10-1.12 | 2193 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.13x** (1.10 vs 0.143 ms)

**conv/cifar10/features.6/B256** (ic=128, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 1.47 | 1.46-1.48 | 6560 | 0.8 | 32.00 |
| `torch_fp16` | 0.481 | 0.479-0.481 | 20105 | 1.2 | 16.00 |
| `torch_bf16` | 0.486 | 0.485-0.486 | 19875 | 1.2 | 16.00 |
| `torch_compile_fp32` | 1.46 | 1.42-1.49 | 6634 | 0.8 | 32.00 |
| `ternary_conv2d_packed` | 3.69 | 3.59-3.85 | 2619 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.13x** (3.69 vs 0.481 ms)

**conv/fmnist/features.8/B1** (ic=256, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.041 | 0.041-0.041 | 1401 | 57.2 | 32.00 |
| `torch_fp16` | 0.031 | 0.031-0.034 | 1836 | 37.5 | 16.00 |
| `torch_bf16` | 0.032 | 0.031-0.033 | 1826 | 37.3 | 16.00 |
| `torch_compile_fp32` | 0.045 | 0.044-0.046 | 1290 | 52.7 | 32.00 |
| `ternary_conv2d_packed` | 0.067 | 0.067-0.068 | 859 | 2.2 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.47x** (0.067 vs 0.031 ms)

**conv/fmnist/features.8/B16** (ic=256, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.180 | 0.179-0.180 | 5151 | 13.1 | 32.00 |
| `torch_fp16` | 0.072 | 0.072-0.073 | 12757 | 16.3 | 16.00 |
| `torch_bf16` | 0.072 | 0.072-0.073 | 12757 | 16.3 | 16.00 |
| `torch_compile_fp32` | 0.183 | 0.183-0.184 | 5040 | 12.9 | 32.00 |
| `ternary_conv2d_packed` | 0.448 | 0.445-0.465 | 2064 | 0.3 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.16x** (0.448 vs 0.072 ms)

**conv/fmnist/features.8/B64** (ic=256, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.223 | 0.221-0.244 | 16579 | 10.6 | 32.00 |
| `torch_fp16` | 0.201 | 0.192-0.208 | 18361 | 5.9 | 16.00 |
| `torch_bf16` | 0.186 | 0.183-0.187 | 19933 | 6.4 | 16.00 |
| `torch_compile_fp32` | 0.232 | 0.223-0.250 | 15915 | 10.1 | 32.00 |
| `ternary_conv2d_packed` | 1.63 | 1.63-1.63 | 2269 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.11x** (1.63 vs 0.186 ms)

**conv/fmnist/features.8/B256** (ic=256, oc=256, h=7, w=7, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.76 | 2.73-2.77 | 5363 | 0.9 | 32.00 |
| `torch_fp16` | 0.603 | 0.581-0.624 | 24557 | 2.0 | 16.00 |
| `torch_bf16` | 0.584 | 0.582-0.605 | 25344 | 2.0 | 16.00 |
| `torch_compile_fp32` | 2.77 | 2.76-2.81 | 5342 | 0.9 | 32.00 |
| `ternary_conv2d_packed` | 6.48 | 6.44-6.52 | 2282 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.09x** (6.48 vs 0.584 ms)

**conv/cifar10/features.8/B1** (ic=256, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.058 | 0.057-0.060 | 1295 | 40.5 | 32.00 |
| `torch_fp16` | 0.047 | 0.047-0.048 | 1603 | 25.0 | 16.00 |
| `torch_bf16` | 0.051 | 0.047-0.053 | 1489 | 23.3 | 16.00 |
| `torch_compile_fp32` | 0.073 | 0.072-0.073 | 1038 | 32.5 | 32.00 |
| `ternary_conv2d_packed` | 0.106 | 0.105-0.108 | 713 | 1.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.44x** (0.106 vs 0.047 ms)

**conv/cifar10/features.8/B16** (ic=256, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.196 | 0.194-0.198 | 6158 | 12.0 | 32.00 |
| `torch_fp16` | 0.094 | 0.093-0.099 | 12840 | 12.5 | 16.00 |
| `torch_bf16` | 0.093 | 0.093-0.094 | 12963 | 12.7 | 16.00 |
| `torch_compile_fp32` | 0.210 | 0.209-0.213 | 5758 | 11.2 | 32.00 |
| `ternary_conv2d_packed` | 0.576 | 0.572-0.578 | 2099 | 0.3 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.16x** (0.576 vs 0.093 ms)

**conv/cifar10/features.8/B64** (ic=256, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.255 | 0.254-0.259 | 18912 | 9.2 | 32.00 |
| `torch_fp16` | 0.227 | 0.226-0.230 | 21267 | 5.2 | 16.00 |
| `torch_bf16` | 0.227 | 0.226-0.228 | 21265 | 5.2 | 16.00 |
| `torch_compile_fp32` | 0.269 | 0.267-0.273 | 17941 | 8.8 | 32.00 |
| `ternary_conv2d_packed` | 2.10 | 2.05-2.12 | 2304 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.11x** (2.10 vs 0.227 ms)

**conv/cifar10/features.8/B256** (ic=256, oc=256, h=8, w=8, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.70 | 2.42-2.74 | 7162 | 0.9 | 32.00 |
| `torch_fp16` | 0.848 | 0.846-0.858 | 22795 | 1.4 | 16.00 |
| `torch_bf16` | 0.806 | 0.805-0.808 | 23971 | 1.5 | 16.00 |
| `torch_compile_fp32` | 2.76 | 2.69-2.96 | 7013 | 0.9 | 32.00 |
| `ternary_conv2d_packed` | 8.58 | 8.41-8.60 | 2252 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.09x** (8.58 vs 0.806 ms)

**conv/fmnist/features.11/B1** (ic=256, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.048 | 0.048-0.048 | 445 | 98.9 | 32.00 |
| `torch_fp16` | 0.039 | 0.039-0.039 | 544 | 60.4 | 16.00 |
| `torch_bf16` | 0.039 | 0.039-0.039 | 543 | 60.4 | 16.00 |
| `torch_compile_fp32` | 0.049 | 0.049-0.050 | 429 | 95.3 | 32.00 |
| `ternary_conv2d_packed` | 0.067 | 0.067-0.067 | 316 | 4.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.58x** (0.067 vs 0.039 ms)

**conv/fmnist/features.11/B16** (ic=256, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.108 | 0.108-0.109 | 3131 | 43.5 | 32.00 |
| `torch_fp16` | 0.055 | 0.055-0.055 | 6161 | 42.8 | 16.00 |
| `torch_bf16` | 0.055 | 0.055-0.055 | 6157 | 42.8 | 16.00 |
| `torch_compile_fp32` | 0.110 | 0.110-0.110 | 3082 | 42.8 | 32.00 |
| `ternary_conv2d_packed` | 0.206 | 0.206-0.207 | 1646 | 1.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.27x** (0.206 vs 0.055 ms)

**conv/fmnist/features.11/B64** (ic=256, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 1.31 | 1.29-1.33 | 1037 | 3.6 | 32.00 |
| `torch_fp16` | 0.114 | 0.111-0.115 | 11893 | 20.6 | 16.00 |
| `torch_bf16` | 0.109 | 0.108-0.110 | 12436 | 21.6 | 16.00 |
| `torch_compile_fp32` | 1.31 | 1.30-1.32 | 1035 | 3.6 | 32.00 |
| `ternary_conv2d_packed` | 0.606 | 0.603-0.622 | 2242 | 0.5 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.18x** (0.606 vs 0.109 ms)

**conv/fmnist/features.11/B256** (ic=256, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.602 | 0.555-0.635 | 9037 | 7.8 | 32.00 |
| `torch_fp16` | 0.273 | 0.271-0.295 | 19914 | 8.6 | 16.00 |
| `torch_bf16` | 0.256 | 0.254-0.263 | 21217 | 9.2 | 16.00 |
| `torch_compile_fp32` | 0.601 | 0.582-0.638 | 9045 | 7.9 | 32.00 |
| `ternary_conv2d_packed` | 2.42 | 2.41-2.45 | 2244 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.11x** (2.42 vs 0.256 ms)

**conv/cifar10/features.11/B1** (ic=256, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.066 | 0.063-0.072 | 568 | 71.0 | 32.00 |
| `torch_fp16` | 0.058 | 0.057-0.058 | 649 | 40.5 | 16.00 |
| `torch_bf16` | 0.058 | 0.058-0.060 | 647 | 40.4 | 16.00 |
| `torch_compile_fp32` | 0.079 | 0.079-0.080 | 478 | 59.7 | 32.00 |
| `ternary_conv2d_packed` | 0.122 | 0.117-0.128 | 309 | 2.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.48x** (0.122 vs 0.058 ms)

**conv/cifar10/features.11/B16** (ic=256, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.129 | 0.129-0.133 | 4681 | 36.6 | 32.00 |
| `torch_fp16` | 0.087 | 0.086-0.093 | 6939 | 27.1 | 16.00 |
| `torch_bf16` | 0.087 | 0.086-0.088 | 6954 | 27.2 | 16.00 |
| `torch_compile_fp32` | 0.140 | 0.139-0.144 | 4305 | 33.6 | 32.00 |
| `ternary_conv2d_packed` | 0.340 | 0.338-0.342 | 1777 | 0.9 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.26x** (0.340 vs 0.087 ms)

**conv/cifar10/features.11/B64** (ic=256, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.368 | 0.366-0.370 | 6566 | 12.8 | 32.00 |
| `torch_fp16` | 0.146 | 0.146-0.148 | 16500 | 16.1 | 16.00 |
| `torch_bf16` | 0.147 | 0.146-0.149 | 16404 | 16.0 | 16.00 |
| `torch_compile_fp32` | 0.384 | 0.380-0.385 | 6291 | 12.3 | 32.00 |
| `ternary_conv2d_packed` | 1.11 | 1.11-1.12 | 2173 | 0.3 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.13x** (1.11 vs 0.146 ms)

**conv/cifar10/features.11/B256** (ic=256, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.577 | 0.574-0.583 | 16762 | 8.2 | 32.00 |
| `torch_fp16` | 0.422 | 0.414-0.443 | 22900 | 5.6 | 16.00 |
| `torch_bf16` | 0.443 | 0.427-0.446 | 21795 | 5.3 | 16.00 |
| `torch_compile_fp32` | 0.603 | 0.601-0.610 | 16022 | 7.8 | 32.00 |
| `ternary_conv2d_packed` | 4.25 | 4.15-4.39 | 2274 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.10x** (4.25 vs 0.422 ms)

**conv/cifar10/features.0/B1** (ic=3, oc=64, h=32, w=32, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.030 | 0.029-0.031 | 119 | 0.2 | 32.00 |
| `torch_fp16` | 0.042 | 0.037-0.048 | 84 | 0.1 | 16.00 |
| `torch_bf16` | 0.029 | 0.029-0.029 | 123 | 0.1 | 16.00 |
| `torch_compile_fp32` | 0.049 | 0.047-0.050 | 73 | 0.1 | 32.00 |
| `ternary_conv2d_packed` | 0.069 | 0.063-0.075 | 52 | 0.0 | 10.67 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.42x** (0.069 vs 0.029 ms)

**conv/cifar10/features.0/B16** (ic=3, oc=64, h=32, w=32, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.044 | 0.043-0.044 | 1286 | 0.2 | 32.00 |
| `torch_fp16` | 0.040 | 0.040-0.041 | 1418 | 0.1 | 16.00 |
| `torch_bf16` | 0.041 | 0.040-0.048 | 1382 | 0.1 | 16.00 |
| `torch_compile_fp32` | 0.058 | 0.057-0.059 | 970 | 0.1 | 32.00 |
| `ternary_conv2d_packed` | 0.346 | 0.338-0.353 | 164 | 0.0 | 10.67 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.12x** (0.346 vs 0.040 ms)

**conv/cifar10/features.0/B64** (ic=3, oc=64, h=32, w=32, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.093 | 0.091-0.094 | 2431 | 0.1 | 32.00 |
| `torch_fp16` | 0.094 | 0.093-0.094 | 2408 | 0.0 | 16.00 |
| `torch_bf16` | 0.112 | 0.110-0.114 | 2029 | 0.0 | 16.00 |
| `torch_compile_fp32` | 0.113 | 0.111-0.117 | 2005 | 0.1 | 32.00 |
| `ternary_conv2d_packed` | 1.12 | 1.10-1.15 | 202 | 0.0 | 10.67 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.08x** (1.12 vs 0.093 ms)

**conv/cifar10/features.0/B256** (ic=3, oc=64, h=32, w=32, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.363 | 0.361-0.365 | 2496 | 0.0 | 32.00 |
| `torch_fp16` | 0.267 | 0.265-0.270 | 3390 | 0.0 | 16.00 |
| `torch_bf16` | 0.322 | 0.321-0.325 | 2809 | 0.0 | 16.00 |
| `torch_compile_fp32` | 0.385 | 0.381-0.400 | 2352 | 0.0 | 32.00 |
| `ternary_conv2d_packed` | 3.80 | 3.78-3.83 | 238 | 0.0 | 10.67 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.07x** (3.80 vs 0.267 ms)

**conv/fmnist/features.16/B1** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.089 | 0.089-0.089 | 53 | 106.3 | 32.00 |
| `torch_fp16` | 0.072 | 0.072-0.072 | 66 | 65.6 | 16.00 |
| `torch_bf16` | 0.072 | 0.072-0.072 | 66 | 65.6 | 16.00 |
| `torch_compile_fp32` | 0.091 | 0.091-0.091 | 52 | 103.3 | 32.00 |
| `ternary_conv2d_packed` | 0.115 | 0.113-0.116 | 41 | 5.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.62x** (0.115 vs 0.072 ms)

**conv/fmnist/features.18/B1** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.089 | 0.089-0.089 | 53 | 106.2 | 32.00 |
| `torch_fp16` | 0.072 | 0.072-0.072 | 66 | 65.6 | 16.00 |
| `torch_bf16` | 0.072 | 0.072-0.072 | 66 | 65.6 | 16.00 |
| `torch_compile_fp32` | 0.091 | 0.091-0.091 | 52 | 103.4 | 32.00 |
| `ternary_conv2d_packed` | 0.104 | 0.104-0.104 | 45 | 5.7 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.69x** (0.104 vs 0.072 ms)

**conv/fmnist/features.16/B16** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.229 | 0.229-0.246 | 329 | 41.2 | 32.00 |
| `torch_fp16` | 0.086 | 0.086-0.086 | 878 | 54.9 | 16.00 |
| `torch_bf16` | 0.086 | 0.086-0.086 | 877 | 54.8 | 16.00 |
| `torch_compile_fp32` | 0.237 | 0.231-0.253 | 319 | 39.9 | 32.00 |
| `ternary_conv2d_packed` | 0.118 | 0.114-0.119 | 638 | 5.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.73x** (0.118 vs 0.086 ms)

**conv/fmnist/features.18/B16** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.205 | 0.205-0.206 | 368 | 46.0 | 32.00 |
| `torch_fp16` | 0.078 | 0.077-0.078 | 974 | 60.9 | 16.00 |
| `torch_bf16` | 0.077 | 0.077-0.078 | 975 | 61.0 | 16.00 |
| `torch_compile_fp32` | 0.208 | 0.207-0.208 | 364 | 45.4 | 32.00 |
| `ternary_conv2d_packed` | 0.103 | 0.103-0.103 | 731 | 5.7 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.75x** (0.103 vs 0.077 ms)

**conv/fmnist/features.16/B64** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.862 | 0.746-0.868 | 350 | 10.9 | 32.00 |
| `torch_fp16` | 0.077 | 0.075-0.077 | 3932 | 61.4 | 16.00 |
| `torch_bf16` | 0.077 | 0.077-0.078 | 3906 | 61.0 | 16.00 |
| `torch_compile_fp32` | 0.754 | 0.734-0.762 | 400 | 12.5 | 32.00 |
| `ternary_conv2d_packed` | 0.122 | 0.122-0.122 | 2477 | 4.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.63x** (0.122 vs 0.077 ms)

**conv/fmnist/features.18/B64** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.685 | 0.672-0.699 | 441 | 13.8 | 32.00 |
| `torch_fp16` | 0.079 | 0.078-0.079 | 3840 | 60.0 | 16.00 |
| `torch_bf16` | 0.078 | 0.077-0.079 | 3855 | 60.2 | 16.00 |
| `torch_compile_fp32` | 0.703 | 0.685-0.719 | 429 | 13.4 | 32.00 |
| `ternary_conv2d_packed` | 0.122 | 0.122-0.122 | 2479 | 4.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.64x** (0.122 vs 0.078 ms)

**conv/fmnist/features.16/B256** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.67 | 2.64-2.69 | 453 | 3.5 | 32.00 |
| `torch_fp16` | 0.110 | 0.108-0.110 | 10994 | 42.9 | 16.00 |
| `torch_bf16` | 0.108 | 0.108-0.108 | 11182 | 43.7 | 16.00 |
| `torch_compile_fp32` | 2.71 | 2.67-2.74 | 446 | 3.5 | 32.00 |
| `ternary_conv2d_packed` | 0.322 | 0.322-0.323 | 3749 | 1.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.34x** (0.322 vs 0.108 ms)

**conv/fmnist/features.18/B256** (ic=512, oc=512, h=1, w=1, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.67 | 2.66-2.70 | 452 | 3.5 | 32.00 |
| `torch_fp16` | 0.110 | 0.108-0.111 | 10982 | 42.9 | 16.00 |
| `torch_bf16` | 0.108 | 0.108-0.109 | 11148 | 43.5 | 16.00 |
| `torch_compile_fp32` | 2.72 | 2.67-2.75 | 444 | 3.5 | 32.00 |
| `ternary_conv2d_packed` | 0.323 | 0.322-0.323 | 3744 | 1.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.34x** (0.323 vs 0.108 ms)

**conv/cifar10/features.16/B1** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.103 | 0.102-0.105 | 182 | 91.2 | 32.00 |
| `torch_fp16` | 0.086 | 0.084-0.086 | 219 | 54.7 | 16.00 |
| `torch_bf16` | 0.087 | 0.084-0.087 | 217 | 54.4 | 16.00 |
| `torch_compile_fp32` | 0.106 | 0.104-0.107 | 178 | 88.9 | 32.00 |
| `ternary_conv2d_packed` | 0.180 | 0.180-0.181 | 105 | 3.3 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.48x** (0.180 vs 0.086 ms)

**conv/cifar10/features.18/B1** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.088 | 0.088-0.089 | 213 | 106.7 | 32.00 |
| `torch_fp16` | 0.075 | 0.075-0.075 | 252 | 62.9 | 16.00 |
| `torch_bf16` | 0.075 | 0.075-0.075 | 251 | 62.8 | 16.00 |
| `torch_compile_fp32` | 0.092 | 0.091-0.092 | 206 | 103.0 | 32.00 |
| `ternary_conv2d_packed` | 0.156 | 0.156-0.157 | 121 | 3.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.48x** (0.156 vs 0.075 ms)

**conv/cifar10/features.16/B16** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.236 | 0.236-0.238 | 1277 | 39.9 | 32.00 |
| `torch_fp16` | 0.095 | 0.095-0.095 | 3175 | 49.6 | 16.00 |
| `torch_bf16` | 0.096 | 0.095-0.096 | 3151 | 49.2 | 16.00 |
| `torch_compile_fp32` | 0.230 | 0.228-0.249 | 1313 | 41.0 | 32.00 |
| `ternary_conv2d_packed` | 0.320 | 0.319-0.334 | 944 | 1.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.30x** (0.320 vs 0.095 ms)

**conv/cifar10/features.18/B16** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.205 | 0.204-0.206 | 1475 | 46.1 | 32.00 |
| `torch_fp16` | 0.085 | 0.085-0.085 | 3557 | 55.6 | 16.00 |
| `torch_bf16` | 0.083 | 0.083-0.083 | 3634 | 56.8 | 16.00 |
| `torch_compile_fp32` | 0.208 | 0.207-0.209 | 1451 | 45.3 | 32.00 |
| `ternary_conv2d_packed` | 0.276 | 0.276-0.277 | 1093 | 2.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.30x** (0.276 vs 0.083 ms)

**conv/cifar10/features.16/B64** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.798 | 0.774-0.815 | 1514 | 11.8 | 32.00 |
| `torch_fp16` | 0.125 | 0.125-0.126 | 9637 | 37.6 | 16.00 |
| `torch_bf16` | 0.126 | 0.126-0.126 | 9591 | 37.5 | 16.00 |
| `torch_compile_fp32` | 0.702 | 0.696-0.715 | 1720 | 13.4 | 32.00 |
| `ternary_conv2d_packed` | 0.841 | 0.810-0.844 | 1437 | 0.7 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.15x** (0.841 vs 0.125 ms)

**conv/cifar10/features.18/B64** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.699 | 0.695-0.716 | 1727 | 13.5 | 32.00 |
| `torch_fp16` | 0.125 | 0.125-0.126 | 9630 | 37.6 | 16.00 |
| `torch_bf16` | 0.122 | 0.121-0.122 | 9888 | 38.6 | 16.00 |
| `torch_compile_fp32` | 0.703 | 0.697-0.728 | 1718 | 13.4 | 32.00 |
| `ternary_conv2d_packed` | 0.821 | 0.809-0.827 | 1471 | 0.7 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.15x** (0.821 vs 0.122 ms)

**conv/cifar10/features.16/B256** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.71 | 2.68-2.74 | 1783 | 3.5 | 32.00 |
| `torch_fp16` | 0.282 | 0.277-0.284 | 17155 | 16.8 | 16.00 |
| `torch_bf16` | 0.274 | 0.274-0.276 | 17608 | 17.2 | 16.00 |
| `torch_compile_fp32` | 2.77 | 2.73-2.79 | 1747 | 3.4 | 32.00 |
| `ternary_conv2d_packed` | 2.99 | 2.97-3.00 | 1616 | 0.2 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.09x** (2.99 vs 0.274 ms)

**conv/cifar10/features.18/B256** (ic=512, oc=512, h=2, w=2, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 2.74 | 2.70-2.76 | 1765 | 3.4 | 32.00 |
| `torch_fp16` | 0.284 | 0.283-0.287 | 17013 | 16.6 | 16.00 |
| `torch_bf16` | 0.274 | 0.273-0.291 | 17643 | 17.2 | 16.00 |
| `torch_compile_fp32` | 2.75 | 2.72-2.79 | 1755 | 3.4 | 32.00 |
| `ternary_conv2d_packed` | 2.98 | 2.97-3.01 | 1622 | 0.2 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.09x** (2.98 vs 0.274 ms)

**conv/fmnist/features.13/B1** (ic=512, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.089 | 0.089-0.089 | 478 | 106.2 | 32.00 |
| `torch_fp16` | 0.075 | 0.075-0.076 | 563 | 62.6 | 16.00 |
| `torch_bf16` | 0.075 | 0.075-0.076 | 563 | 62.5 | 16.00 |
| `torch_compile_fp32` | 0.092 | 0.092-0.092 | 461 | 102.5 | 32.00 |
| `ternary_conv2d_packed` | 0.157 | 0.157-0.157 | 271 | 3.8 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.48x** (0.157 vs 0.075 ms)

**conv/fmnist/features.13/B16** (ic=512, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.206 | 0.205-0.207 | 3306 | 45.9 | 32.00 |
| `torch_fp16` | 0.089 | 0.088-0.089 | 7667 | 53.2 | 16.00 |
| `torch_bf16` | 0.088 | 0.088-0.088 | 7725 | 53.6 | 16.00 |
| `torch_compile_fp32` | 0.222 | 0.215-0.224 | 3062 | 42.5 | 32.00 |
| `ternary_conv2d_packed` | 0.530 | 0.522-0.541 | 1282 | 1.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.17x** (0.530 vs 0.088 ms)

**conv/fmnist/features.13/B64** (ic=512, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.735 | 0.721-0.757 | 3697 | 12.8 | 32.00 |
| `torch_fp16` | 0.166 | 0.158-0.166 | 16380 | 28.4 | 16.00 |
| `torch_bf16` | 0.154 | 0.152-0.155 | 17659 | 30.7 | 16.00 |
| `torch_compile_fp32` | 0.749 | 0.726-0.781 | 3630 | 12.6 | 32.00 |
| `ternary_conv2d_packed` | 1.58 | 1.57-1.61 | 1722 | 0.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.10x** (1.58 vs 0.154 ms)

**conv/fmnist/features.13/B256** (ic=512, oc=512, h=3, w=3, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 1.16 | 1.12-1.17 | 9384 | 8.1 | 32.00 |
| `torch_fp16` | 0.494 | 0.463-0.517 | 22014 | 9.6 | 16.00 |
| `torch_bf16` | 0.461 | 0.459-0.476 | 23603 | 10.2 | 16.00 |
| `torch_compile_fp32` | 1.16 | 1.12-1.17 | 9412 | 8.2 | 32.00 |
| `ternary_conv2d_packed` | 6.28 | 6.25-6.29 | 1732 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.07x** (6.28 vs 0.461 ms)

**conv/cifar10/features.13/B1** (ic=512, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.105 | 0.105-0.108 | 716 | 89.5 | 32.00 |
| `torch_fp16` | 0.095 | 0.094-0.102 | 792 | 49.5 | 16.00 |
| `torch_bf16` | 0.095 | 0.094-0.098 | 794 | 49.6 | 16.00 |
| `torch_compile_fp32` | 0.120 | 0.119-0.120 | 630 | 78.8 | 32.00 |
| `ternary_conv2d_packed` | 0.197 | 0.194-0.200 | 384 | 3.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.48x** (0.197 vs 0.095 ms)

**conv/cifar10/features.13/B16** (ic=512, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.222 | 0.220-0.225 | 5445 | 42.5 | 32.00 |
| `torch_fp16` | 0.131 | 0.130-0.137 | 9216 | 36.0 | 16.00 |
| `torch_bf16` | 0.131 | 0.130-0.133 | 9216 | 36.0 | 16.00 |
| `torch_compile_fp32` | 0.237 | 0.236-0.239 | 5106 | 39.9 | 32.00 |
| `ternary_conv2d_packed` | 0.799 | 0.792-0.803 | 1513 | 0.7 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.16x** (0.799 vs 0.131 ms)

**conv/cifar10/features.13/B64** (ic=512, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.690 | 0.686-0.691 | 7002 | 13.7 | 32.00 |
| `torch_fp16` | 0.261 | 0.259-0.278 | 18513 | 18.1 | 16.00 |
| `torch_bf16` | 0.280 | 0.279-0.284 | 17229 | 16.8 | 16.00 |
| `torch_compile_fp32` | 0.758 | 0.757-0.761 | 6372 | 12.4 | 32.00 |
| `ternary_conv2d_packed` | 2.83 | 2.81-2.98 | 1707 | 0.2 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.09x** (2.83 vs 0.261 ms)

**conv/cifar10/features.13/B256** (ic=512, oc=512, h=4, w=4, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 1.00 | 0.999-1.07 | 19237 | 9.4 | 32.00 |
| `torch_fp16` | 0.940 | 0.865-0.943 | 20560 | 5.0 | 16.00 |
| `torch_bf16` | 0.829 | 0.827-0.840 | 23315 | 5.7 | 16.00 |
| `torch_compile_fp32` | 1.02 | 1.01-1.02 | 18966 | 9.3 | 32.00 |
| `ternary_conv2d_packed` | 11.35 | 11.12-11.40 | 1702 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.07x** (11.35 vs 0.829 ms)

**conv/fmnist/features.3/B1** (ic=64, oc=128, h=14, w=14, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.021 | 0.021-0.023 | 1354 | 13.8 | 32.00 |
| `torch_fp16` | 0.031 | 0.031-0.033 | 921 | 4.7 | 16.00 |
| `torch_bf16` | 0.035 | 0.034-0.036 | 835 | 4.3 | 16.00 |
| `torch_compile_fp32` | 0.072 | 0.070-0.078 | 399 | 4.1 | 32.00 |
| `ternary_conv2d_packed` | 0.045 | 0.044-0.046 | 647 | 0.4 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.48x** (0.045 vs 0.021 ms)

**conv/fmnist/features.3/B16** (ic=64, oc=128, h=14, w=14, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.055 | 0.055-0.055 | 8428 | 5.4 | 32.00 |
| `torch_fp16` | 0.037 | 0.037-0.037 | 12400 | 4.0 | 16.00 |
| `torch_bf16` | 0.038 | 0.038-0.038 | 12202 | 3.9 | 16.00 |
| `torch_compile_fp32` | 0.077 | 0.076-0.079 | 5990 | 3.8 | 32.00 |
| `ternary_conv2d_packed` | 0.182 | 0.180-0.182 | 2540 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.20x** (0.182 vs 0.037 ms)

**conv/fmnist/features.3/B64** (ic=64, oc=128, h=14, w=14, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.241 | 0.239-0.252 | 7689 | 1.2 | 32.00 |
| `torch_fp16` | 0.103 | 0.103-0.105 | 17903 | 1.4 | 16.00 |
| `torch_bf16` | 0.101 | 0.101-0.102 | 18320 | 1.5 | 16.00 |
| `torch_compile_fp32` | 0.249 | 0.245-0.262 | 7424 | 1.2 | 32.00 |
| `ternary_conv2d_packed` | 0.694 | 0.686-0.704 | 2666 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.15x** (0.694 vs 0.101 ms)

**conv/fmnist/features.3/B256** (ic=64, oc=128, h=14, w=14, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.831 | 0.813-0.864 | 8905 | 0.4 | 32.00 |
| `torch_fp16` | 0.393 | 0.372-0.402 | 18816 | 0.4 | 16.00 |
| `torch_bf16` | 0.366 | 0.361-0.386 | 20240 | 0.4 | 16.00 |
| `torch_compile_fp32` | 0.832 | 0.800-0.870 | 8894 | 0.4 | 32.00 |
| `ternary_conv2d_packed` | 2.79 | 2.78-2.81 | 2651 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.13x** (2.79 vs 0.366 ms)

**conv/cifar10/features.3/B1** (ic=64, oc=128, h=16, w=16, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.045 | 0.038-0.052 | 837 | 6.5 | 32.00 |
| `torch_fp16` | 0.065 | 0.062-0.077 | 581 | 2.3 | 16.00 |
| `torch_bf16` | 0.051 | 0.050-0.059 | 736 | 2.9 | 16.00 |
| `torch_compile_fp32` | 0.062 | 0.061-0.063 | 611 | 4.8 | 32.00 |
| `ternary_conv2d_packed` | 0.070 | 0.069-0.073 | 541 | 0.3 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.65x** (0.070 vs 0.045 ms)

**conv/cifar10/features.3/B16** (ic=64, oc=128, h=16, w=16, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.059 | 0.059-0.059 | 10169 | 5.0 | 32.00 |
| `torch_fp16` | 0.068 | 0.067-0.068 | 8945 | 2.2 | 16.00 |
| `torch_bf16` | 0.069 | 0.068-0.075 | 8754 | 2.1 | 16.00 |
| `torch_compile_fp32` | 0.075 | 0.075-0.076 | 8080 | 3.9 | 32.00 |
| `ternary_conv2d_packed` | 0.306 | 0.266-0.308 | 1973 | 0.1 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp32`: **0.19x** (0.306 vs 0.059 ms)

**conv/cifar10/features.3/B64** (ic=64, oc=128, h=16, w=16, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.349 | 0.347-0.352 | 6931 | 0.8 | 32.00 |
| `torch_fp16` | 0.152 | 0.151-0.154 | 15941 | 1.0 | 16.00 |
| `torch_bf16` | 0.152 | 0.150-0.154 | 15941 | 1.0 | 16.00 |
| `torch_compile_fp32` | 0.365 | 0.362-0.370 | 6618 | 0.8 | 32.00 |
| `ternary_conv2d_packed` | 0.879 | 0.878-0.903 | 2749 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_fp16`: **0.17x** (0.879 vs 0.152 ms)

**conv/cifar10/features.3/B256** (ic=64, oc=128, h=16, w=16, latency in ms, median [IQR])

| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |
|---|---|---|---|---|---|
| `torch_fp32` | 0.713 | 0.711-0.726 | 13549 | 0.4 | 32.00 |
| `torch_fp16` | 0.539 | 0.512-0.543 | 17924 | 0.3 | 16.00 |
| `torch_bf16` | 0.536 | 0.532-0.539 | 18039 | 0.3 | 16.00 |
| `torch_compile_fp32` | 0.754 | 0.750-0.794 | 12821 | 0.4 | 32.00 |
| `ternary_conv2d_packed` | 3.74 | 3.73-3.83 | 2585 | 0.0 | 2.00 |

`ternary_conv2d_packed` vs best baseline `torch_bf16`: **0.14x** (3.74 vs 0.536 ms)

### 7.4 Codebook-deduplicated conv and the collapse crossover

**cifar10/features.3** (IC=64, OC=128)

| collapse ratio | B=1 dense / grouped (speedup) | B=16 dense / grouped (speedup) | B=64 dense / grouped (speedup) |
|---|---|---|---|
| 0.016 | 0.281 / 0.210 (1.33x) | 1.74 / 0.974 (1.79x) | 6.55 / 3.44 (1.91x) |
| 0.031 | 0.282 / 0.210 (1.34x) | 1.74 / 0.972 (1.79x) | 6.54 / 3.42 (1.91x) |
| 0.047 | 0.282 / 0.210 (1.34x) | 1.76 / 0.969 (1.81x) | 6.55 / 3.43 (1.91x) |
| 0.063 | 0.282 / 0.214 (1.32x) | 1.75 / 0.983 (1.77x) | 6.51 / 3.44 (1.89x) |
| 0.094 | 0.280 / 0.211 (1.33x) | 1.74 / 0.976 (1.78x) | 6.52 / 3.48 (1.87x) |
| 0.125 | 0.281 / 0.214 (1.31x) | 1.74 / 0.996 (1.75x) | 6.52 / 3.48 (1.88x) |
| 0.188 | 0.281 / 0.217 (1.30x) | 1.75 / 0.993 (1.76x) | 6.55 / 3.48 (1.88x) |
| 0.250 | 0.281 / 0.215 (1.30x) | 1.75 / 0.994 (1.76x) | 6.54 / 3.48 (1.88x) |
| 0.501 | 0.280 / 0.284 (0.99x) | 1.75 / 1.61 (1.09x) | 6.54 / 5.94 (1.10x) |
| 0.751 | 0.281 / 0.353 (0.80x) | 1.75 / 2.26 (0.77x) | 6.54 / 8.44 (0.77x) |
| 1.000 | 0.322 / 0.479 (0.67x) | 2.00 / 2.91 (0.69x) | 6.54 / 11.00 (0.59x) |

**cifar10/features.6** (IC=128, OC=256)

| collapse ratio | B=1 dense / grouped (speedup) | B=16 dense / grouped (speedup) | B=64 dense / grouped (speedup) |
|---|---|---|---|
| 0.016 | 0.560 / 0.443 (1.26x) | 1.79 / 0.835 (2.14x) | 6.55 / 2.49 (2.63x) |
| 0.032 | 0.553 / 0.420 (1.32x) | 1.77 / 0.834 (2.12x) | 6.56 / 2.49 (2.64x) |
| 0.047 | 0.554 / 0.431 (1.29x) | 1.77 / 0.848 (2.08x) | 6.56 / 2.48 (2.65x) |
| 0.063 | 0.552 / 0.426 (1.30x) | 1.77 / 0.845 (2.09x) | 6.55 / 2.50 (2.62x) |
| 0.094 | 0.554 / 0.439 (1.26x) | 1.77 / 0.854 (2.07x) | 6.54 / 2.51 (2.60x) |
| 0.126 | 0.552 / 0.432 (1.28x) | 1.77 / 0.857 (2.06x) | 6.53 / 2.52 (2.59x) |
| 0.188 | 0.559 / 0.687 (0.81x) | 1.77 / 1.42 (1.25x) | 6.53 / 4.43 (1.47x) |
| 0.251 | 0.552 / 0.680 (0.81x) | 1.78 / 1.42 (1.25x) | 6.56 / 4.44 (1.48x) |
| 0.502 | 0.549 / 1.15 (0.48x) | 1.77 / 2.57 (0.69x) | 6.53 / 8.39 (0.78x) |
| 0.751 | 0.552 / 1.62 (0.34x) | 1.77 / 3.70 (0.48x) | 6.55 / 12.17 (0.54x) |
| 1.000 | 0.552 / 2.10 (0.26x) | 1.78 / 4.88 (0.36x) | 6.54 / 16.03 (0.41x) |

| layer | batch | measured crossover ratio | analytic 9/(9+OC) | speedup at measured collapse ratio (~1.0) |
|---|---|---|---|---|
| cifar10/features.3 | 1 | 0.4868 | 0.0657 | 0.67x |
| cifar10/features.3 | 16 | 0.5615 | 0.0657 | 0.69x |
| cifar10/features.3 | 64 | 0.5687 | 0.0657 | 0.59x |
| cifar10/features.6 | 1 | 0.1603 | 0.0340 | 0.26x |
| cifar10/features.6 | 16 | 0.3417 | 0.0340 | 0.36x |
| cifar10/features.6 | 64 | 0.4029 | 0.0340 | 0.41x |

Measured collapse ratios of the committed seed-42 VGG-11 CIFAR-10 run (the regime a deployed kernel faces):

| layer | collapse ratio | zero fraction | slices |
|---|---|---|---|
| features.0 | 0.765 | 0.395 | 192 |
| features.4 | 0.708 | 0.399 | 8192 |
| features.8 | 0.732 | 0.346 | 32768 |
| features.11 | 0.826 | 0.337 | 65536 |
| features.15 | 0.929 | 0.337 | 131072 |
| features.18 | 0.996 | 0.343 | 262144 |
| features.22 | 0.991 | 0.387 | 262144 |
| features.25 | 0.837 | 0.484 | 262144 |
| classifier.0 | 0.995 | 0.334 | 29127 |
| classifier.4 | 0.996 | 0.168 | 568 |
| features.4 | 0.736 | 0.350 | 8192 |
| features.8 | 0.711 | 0.330 | 32768 |
| features.11 | 0.778 | 0.324 | 65536 |
| features.15 | 0.923 | 0.321 | 131072 |
| features.18 | 0.995 | 0.318 | 262144 |
| features.22 | 1.000 | 0.327 | 262144 |
| features.25 | 0.998 | 0.361 | 262144 |

<!-- TABLES:END -->

## 8. Findings

Every number quoted here is in `oracle.json`, `latency.json` or
`crossover.json`; the tables above are generated from those files.

### 8.1 Correctness

All 125 oracle cases pass with zero mismatches: 24 exact (integer path and
pack/unpack), 83 within 1e-4 absolute of the float64 reference, 18 marked
unsupported (the `tf32` decode variant, which reaches only 4.8e-4 relative and
is therefore excluded from timing rather than reported as a win). The `1e-4`
gate is met without any order-tolerant fallback because all FP32 kernels carry
a compensated (Kahan) accumulator over the K-chunk partials; without it, cases
whose outputs reach magnitude 90 to 180 missed 1e-4 by a factor of 2 to 3 while
staying at 1e-6 relative, which is the FP32 round-off floor rather than a
kernel defect.

### 8.2 Packed ternary does not beat cuBLAS or cuDNN on these layers

On the real quantized layer shapes of VGG-11 and the 4-layer MLP, every packed
path loses to the best PyTorch baseline (FP32, FP16, BF16, or `torch.compile`):

| path | cases | best case | median | worst case |
|---|---|---|---|---|
| `ternary_mm` (packed dense) | 24 | 2.31x slower | 3.74x slower | 15.09x slower |
| `ternary_mm_int8` (int32 exact) | 24 | 2.25x slower | 3.90x slower | 7.53x slower |
| `ternary_mm_skipzero` (zero skip) | 24 | 2.79x slower | 10.02x slower | 98.31x slower |
| `ternary_conv2d` (packed dense 3x3) | 64 | 1.33x slower | 5.67x slower | 14.22x slower |

The zero-skip path is falsified as a win by a wide margin: replacing 0.25 bytes
of packed weight with 4 bytes of index plus 1 byte of sign per nonzero raises
the traffic per weight by up to 20x to save a third of the multiply-adds.

### 8.3 Why packing loses here: decode is ALU-bound, not bandwidth-bound

The premise behind 2-bit packing is that the kernel is limited by weight
traffic. On this device it is not:

* On the real layer shapes the FP32 or FP16 weights fit in L2. The baseline for
  the 3072-wide MLP layer still runs at 243 GB/s, close to the memory roof,
  but the layers below it (512x512, 1024x1024) are L2-resident and their
  latency is dominated by the ~14 us launch floor measured with an empty
  kernel (`meta.launch_floor` in `latency.json`: 14.5 us amortized, 27.5 us
  single shot).
* On a layer large enough that the FP32 weights cannot be cached
  (8192x16384, 536 MB in FP32 against 33.5 MB packed), at batch 1 the packed
  kernel takes 2.10 ms against 2.18 ms for FP32: a tie, and 1.9x slower than
  FP16 at 1.10 ms. That is 64 G weights/s of decode throughput, several times
  below what the 2x smaller byte stream would allow, so the kernel is limited
  by the roughly six integer ALU operations each weight needs to unpack, not by
  HBM.
* At batch 8 the same layer is 5.0x slower than FP16, because cuBLAS switches
  to Tensor Cores while the packed path stays on FFMA.

A CUDA C++ extension with vectorized byte loads (four trits per byte through
`prmt`/`lop3`, warp-level dot products) is the natural next step for the
matvec regime: the Triton decode reaches only about 64 G weights/s where the
arithmetic headroom is several times higher. That build was not attempted here;
the Triton path was not yet shown to be limited by anything a hand-written
kernel would fix.

### 8.4 The codebook-deduplicated conv needs far deeper collapse than trained filters have

`crossover.json` sweeps the collapse ratio on two real VGG layers and locates
the measured break-even point between the grouped-tap kernel and the dense
packed kernel:

| layer | batch | measured crossover collapse ratio | analytic 9/(9+OC) | speedup at the trained collapse ratio (~1.0) |
|---|---|---|---|---|
| cifar10/features.3 (IC=64, OC=128) | 1 | 0.49 | 0.066 | 0.67x |
| cifar10/features.3 | 16 | 0.56 | 0.066 | 0.69x |
| cifar10/features.3 | 64 | 0.57 | 0.066 | 0.59x |
| cifar10/features.6 (IC=128, OC=256) | 1 | 0.16 | 0.034 | 0.26x |
| cifar10/features.6 | 16 | 0.34 | 0.034 | 0.36x |
| cifar10/features.6 | 64 | 0.40 | 0.034 | 0.41x |

The measured crossover sits well above the analytic prediction because the
dense packed kernel is decode-bound: the grouped path decodes `9 * U` code
trits instead of `9 * OC` weight trits per input channel, so its advantage
grows with the collapse even before the tap arithmetic changes. At a collapse
ratio near 1 the grouped path is 1.4x to 3.8x slower than the dense packed path
it is supposed to replace.

Trained filters sit on the wrong side of that line, and the gap is wider than
the telemetry suggests once the quantity the kernel actually exploits is
measured. The telemetry in `results/phase2_telemetry.json` pools the `OC * IC`
filters of a layer into one null expectation, which is the right test for
whether collapse exists at all. The grouped kernel can only share tap work
between output channels *of the same input channel*, so the ratio it cares
about is the per-input-channel unique count over `OC`. `oracle.json` measures
exactly that on 40 trained conv layers straight from the checkpoints
(`real_collapse`), recomputing the codes with the same quantizer the layers
use:

| run | layer | per-channel collapse ratio | zero fraction |
|---|---|---|---|
| cifar10 v6 (naive) | features.0 | 0.908 | 0.395 |
| cifar10 v6 | features.4 | 0.963 | 0.399 |
| cifar10 v6 | features.25 | 0.865 | 0.484 |
| cifar10 v7 (stabilized) | features.0 | 1.002 | 0.318 |
| fmnist v6 | features.4 | 0.970 | 0.400 |
| fmnist v7 | features.0 | 1.002 | 0.314 |

Across all 40 layers the per-channel collapse ratio runs from 0.861 to 1.002,
so the dedup the kernel could exploit is at most 14 percent on the best layer
and a few percent on typical ones, against a break-even point of 0.16 to 0.57
for those shapes. The filter-collapse phenomenon is real in the telemetry, but
the part of it a convolution kernel can cash in is far too shallow on this
device: a deployed kernel would need roughly 2x to 6x more per-channel collapse
than the trained filters have.

### 8.5 Caveats attached to these numbers

* Weights are synthetic (section 5): shapes, dtypes and nonzero counts match
  the real layers, learned structure does not. Nothing in the timing depends on
  which specific trits are stored.
* The pivot tables in 7.2 and 7.3 report tuned launch configurations, chosen
  per case by the benchmark's own search over the candidate table. The sweep in
  7.4 deliberately fixes one configuration for both conv paths, so its absolute
  latencies are pessimistic (the dense packed conv is about 4x faster when
  tuned) but the grouped-versus-dense comparison is like for like.
* The sweep and the `real_collapse` block use the same collapse-ratio
  definition (per-input-channel unique codes over the matched-sparsity null),
  so the crossover thresholds and the trained-filter measurements are directly
  comparable; the telemetry receipt's layer-level ratio is a different, pooled
  quantity and is not used for that comparison.
* Latency is amortized over a burst of 10 launches; the single-shot number,
  which includes the full per-launch cost, is in each record as
  `single_shot_median_ms`.
* One attempted optimization is not shipped: a byte-vectorized decode that
  loaded contiguous bytes and expanded them with register interleaves produced
  wrong results in the oracle (a layout-order bug in the expansion), so it was
  removed rather than kept as dead code.

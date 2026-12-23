#!/usr/bin/env python3
"""Honest benchmark of the packed ternary kernels against PyTorch baselines.

Protocol
--------
* CUDA events around every measured call, ``--warmup`` untimed iterations, then
  ``--reps`` timed iterations; latency is reported as the median with the
  interquartile range (25th to 75th percentile) over the timed iterations.
* Batch sizes 1, 16, 64, 256 on the real quantized layer shapes of this
  repository (VGG-11 and 4-layer MLP, CIFAR-10 and Fashion-MNIST resolutions).
* Baselines: ``torch.nn.Linear`` / ``torch.nn.Conv2d`` in FP32, FP16 and BF16
  (cuBLAS / cuDNN, FP16 and BF16 take the Tensor Core path), plus
  ``torch.compile`` of the FP32 module. TF32 is disabled for the FP32 baseline
  so it is a true FP32 comparison.
* Reported per case: wall latency, weight bytes, bits per parameter,
  compression against FP32, effective weight bandwidth in GB/s, achieved
  GFLOP/s, and peak VRAM.
* A kernel is only measured if ``scripts/kernel_oracle.py`` passed it (the
  oracle JSON is read at start; a kernel with a FAIL anywhere in its cases is
  skipped and reported as excluded).

Every recorded number comes from a timed run performed here; there are no
interpolated or synthesized entries. The output JSON is merged in place, so
the benchmark can be run in several short GPU slots (``--stage``) without
losing work.

Stages
------
``mm``     linear layers, all baselines plus the three packed paths
``conv``   conv layers, baselines plus the dense packed path
``sweep``  collapse-ratio sweep of the grouped-tap conv against dense packed
``all``    the three above

Usage
-----
    flock -w 5400 /home/sifr/.cache/ternary-gpu.lock \
        timeout 280 /home/sifr/ternary-collapse/.venv/bin/python \
        scripts/bench_kernels.py --stage mm --reps 50
"""

import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernels.cases import (  # noqa: E402
    BATCHES,
    collapse_ratio_of,
    layer_shapes,
    measured_collapse_reference,
    synthetic_conv_weight,
    synthetic_ternary_matrix,
)
from kernels.pack import dedup_conv_codes, pack_conv_taps  # noqa: E402
from kernels.triton_conv import ternary_conv2d, ternary_conv2d_grouped  # noqa: E402
from kernels.triton_linear import (  # noqa: E402
    SparseTernary,
    pack_matrix,
    quantize_absmax_int8,
    ternary_mm,
    ternary_mm_int8,
    ternary_mm_skipzero,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEFAULT_OUT = "artifacts/phase2/kernels/latency.json"
SWEEP_OUT = "artifacts/phase2/kernels/crossover.json"
ORACLE = "artifacts/phase2/kernels/oracle.json"

SWEEP_U_FRACS = (None, 0.75, 0.5, 0.25, 0.1875, 0.125, 0.09375, 0.0625, 0.0469, 0.03125, 0.0156)


class Timer:
    def __init__(self, warmup=10, reps=50):
        self.warmup = warmup
        self.reps = reps

    def __call__(self, fn):
        for _ in range(self.warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(self.reps):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        n = len(times)
        med = statistics.median(times)
        lo = times[int(0.25 * (n - 1))]
        hi = times[int(0.75 * (n - 1))]
        return {"median_ms": med, "iqr_lo_ms": lo, "iqr_hi_ms": hi, "reps": n,
                "min_ms": times[0], "max_ms": times[-1]}


def load_oracle(path=ORACLE):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def excluded_kernels(oracle):
    if not oracle:
        return set()
    bad = set()
    for c in oracle.get("cases", []):
        if c.get("status") in ("FAIL", "UNSUPPORTED"):
            bad.add(c["kernel"])
    return bad


def record(case_id, family, kernel, precision, shape, batch, timing, weight_bytes, flops,
           vram_mb, extra=None):
    med = timing["median_ms"]
    rec = {
        "case_id": case_id, "family": family, "kernel": kernel, "precision": precision,
        "shape": shape, "batch": batch,
        "latency": timing,
        "weight_bytes": int(weight_bytes),
        "bits_per_param": _bits_per_param(weight_bytes, shape),
        "weight_gbps": (weight_bytes / (med / 1e3) / 1e9) if med > 0 else None,
        "gflops": (flops / (med / 1e3) / 1e9) if med > 0 else None,
        "flops": float(flops),
        "peak_vram_mb": round(vram_mb, 1),
    }
    if extra:
        rec.update(extra)
    return rec


def _n_params(shape):
    if "k" in shape:
        return shape["n"] * shape["k"]
    if "ic" in shape:
        return shape["oc"] * shape["ic"] * 9
    return 0


def _bits_per_param(weight_bytes, shape):
    p = _n_params(shape)
    return (weight_bytes * 8.0 / p) if p else None


def _mm_flops(shape, batch):
    return 2.0 * batch * shape["n"] * shape["k"]


def _conv_flops(shape, batch):
    return 2.0 * batch * shape["oc"] * shape["ic"] * 9 * shape["h"] * shape["w"]


def merge_json(path, new_records, key="case_id"):
    existing = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                blob = json.load(f)
            for r in blob.get("records", []):
                existing[r[key]] = r
        except Exception:
            existing = {}
    for r in new_records:
        existing[r[key]] = r
    return existing


def save_latency(path, records, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "protocol": {
            "timer": "CUDA events per iteration, median and IQR over timed reps",
            "tf32_disabled_for_fp32_baseline": True,
            "weight_gbps": "weight_bytes / latency; the memory-bound metric at batch 1",
            "vram_cap_mb": 6500,
            "note": "numbers are from timed runs on this host; kernels that failed the oracle are excluded",
        },
        "meta": meta,
        "records": sorted(records.values(), key=lambda r: r["case_id"]),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)


def vram_mb():
    return torch.cuda.max_memory_allocated() / 1e6


def reset_vram():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def bench_mm(batches, timer, excluded):
    records = []
    sizes = []
    for dataset in ("cifar10", "fmnist"):
        for family in ("mlp", "vgg11"):
            for spec in layer_shapes(dataset, family):
                if spec["kind"] == "linear":
                    sizes.append((spec["name"], spec["n"], spec["k"]))
    sizes = sorted(set((n, k) for _, n, k in sizes))
    for (n, k) in sizes:
        q, gamma = synthetic_ternary_matrix(n, k, seed=7)
        pw = pack_matrix(q, gamma)
        sw = SparseTernary(q, gamma)
        w32 = torch.randn(n, k, device="cuda")
        g32 = torch.full((), float(gamma.reshape(-1)[0]) if gamma.numel() == 1 else 0.5)
        wq32 = (q.float() * gamma.reshape(-1, 1) if gamma.numel() > 1 else q.float() * gamma).contiguous()
        mods = {dt: nn.Linear(k, n, bias=False).to(dt) for dt in (torch.float32, torch.float16, torch.bfloat16)}
        with torch.no_grad():
            for dt, m in mods.items():
                m.weight.copy_(wq32.to(dt))
        compiled = {}
        for dt in (torch.float32, torch.float16):
            try:
                compiled[dt] = torch.compile(mods[dt], dynamic=True)
            except Exception as exc:  # pragma: no cover - compile is best effort
                print(f"[bench] torch.compile failed for {dt}: {exc}")
        for b in batches:
            xs = {dt: torch.randn(b, k, device="cuda", dtype=dt) for dt in (torch.float32, torch.float16, torch.bfloat16)}
            x = xs[torch.float32]
            shape = {"n": n, "k": k}
            base = f"mm/{n}x{k}/B{b}"
            flops = _mm_flops(shape, b)

            for dt, tag in ((torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")):
                reset_vram()
                with torch.no_grad():
                    t = timer(lambda dt=dt: mods[dt](xs[dt]))
                records.append(record(base, "matmul", f"torch_{tag}", tag, shape, b, t,
                                      n * k * (4 if dt == torch.float32 else 2), flops, vram_mb()))
            for dt, tag in ((torch.float32, "fp32"), (torch.float16, "fp16")):
                if dt not in compiled:
                    continue
                try:
                    reset_vram()
                    with torch.no_grad():
                        t = timer(lambda dt=dt: compiled[dt](xs[dt]))
                    records.append(record(base, "matmul", f"torch_compile_{tag}", tag, shape, b, t,
                                          n * k * (4 if dt == torch.float32 else 2), flops, vram_mb()))
                except Exception as exc:
                    print(f"[bench] compile timing failed {tag} {n}x{k} B{b}: {exc}")

            if "ternary_mm" not in excluded:
                reset_vram()
                t = timer(lambda: ternary_mm(x, pw))
                records.append(record(base, "matmul", "ternary_mm_packed", "fp32_ieee", shape, b, t,
                                      pw.nbytes(), flops, vram_mb(),
                                      {"packing": "2-bit packed weights, in-register unpack, fp32 accumulate"}))
            if "ternary_mm_int8" not in excluded:
                reset_vram()
                xq, sx = quantize_absmax_int8(x)
                t = timer(lambda: ternary_mm_int8(xq, sx, pw))
                records.append(record(base, "matmul", "ternary_mm_int8", "int8xint8_int32", shape, b, t,
                                      pw.nbytes(), flops, vram_mb(),
                                      {"packing": "2-bit packed trits, int8 activations, int32 accumulate",
                                       "excludes_activation_quantize": True}))
            if "ternary_mm_skipzero" not in excluded:
                reset_vram()
                t = timer(lambda: ternary_mm_skipzero(x, sw))
                records.append(record(base, "matmul", "ternary_mm_skipzero", "fp32", shape, b, t,
                                      sw.nbytes(), flops * sw.nonzero_frac(), vram_mb(),
                                      {"packing": "csr nonzero list, 4B index + 1B sign",
                                       "nonzero_frac": sw.nonzero_frac()}))
            print(f"[bench] mm {n}x{k} B{b} done")
    return records


def _conv_specs():
    out = []
    for dataset in ("cifar10", "fmnist"):
        for spec in layer_shapes(dataset, "vgg11"):
            if spec["kind"] == "conv":
                s = dict(spec)
                s["name"] = f"{dataset}/{spec['name']}"
                s["dataset"] = dataset
                out.append(s)
    return out


def bench_conv(batches, timer, excluded):
    records = []
    for spec in _conv_specs():
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        q, gamma = synthetic_conv_weight(ic, oc, seed=5)
        packed = pack_conv_taps(q)
        wq = (q.float() * gamma).contiguous()
        mods = {dt: nn.Conv2d(ic, oc, 3, 1, 1, bias=False).to(dt) for dt in (torch.float32, torch.float16, torch.bfloat16)}
        with torch.no_grad():
            for dt, m in mods.items():
                m.weight.copy_(wq.to(dt))
        try:
            comp = torch.compile(mods[torch.float32], dynamic=True)
        except Exception:
            comp = None
        shape = {"ic": ic, "oc": oc, "h": h, "w": w}
        for b in batches:
            x = torch.randn(b, ic, h, w, device="cuda")
            base = f"conv/{spec['name']}/B{b}"
            flops = _conv_flops(shape, b)
            for dt, tag in ((torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")):
                reset_vram()
                with torch.no_grad():
                    xi = x.to(dt)
                    t = timer(lambda dt=dt, xi=xi: mods[dt](xi))
                records.append(record(base, "conv2d", f"torch_{tag}", tag, shape, b, t,
                                      oc * ic * 9 * (4 if dt == torch.float32 else 2), flops, vram_mb()))
            if comp is not None:
                try:
                    reset_vram()
                    with torch.no_grad():
                        t = timer(lambda: comp(x))
                    records.append(record(base, "conv2d", "torch_compile_fp32", "fp32", shape, b, t,
                                          oc * ic * 9 * 4, flops, vram_mb()))
                except Exception as exc:
                    print(f"[bench] conv compile timing failed {spec['name']}: {exc}")
            if "ternary_conv2d" not in excluded:
                reset_vram()
                t = timer(lambda: ternary_conv2d(x, packed, gamma))
                records.append(record(base, "conv2d", "ternary_conv2d_packed", "fp32_ieee", shape, b, t,
                                      packed.numel(), flops, vram_mb(),
                                      {"packing": "tap-major 2-bit packed weights, fp32 accumulate"}))
            print(f"[bench] conv {spec['name']} B{b} done")
    return records


def bench_sweep(timer, excluded, batches=(1, 16, 64), shapes=None):
    """Grouped-tap vs dense packed conv across the collapse ratio."""
    points = []
    specs = {s["name"]: s for s in _conv_specs()}
    names = shapes or ["cifar10/features.3", "cifar10/features.6"]
    for name in names:
        spec = specs[name]
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        shape = {"ic": ic, "oc": oc, "h": h, "w": w}
        for u_frac in SWEEP_U_FRACS:
            q, gamma = synthetic_conv_weight(ic, oc, seed=5, u_frac=u_frac)
            packed = pack_conv_taps(q)
            codes = dedup_conv_codes(q)
            stats = collapse_ratio_of(q)
            for b in batches:
                x = torch.randn(b, ic, h, w, device="cuda")
                dense_ms = grouped_ms = None
                if "ternary_conv2d" not in excluded:
                    reset_vram()
                    t = timer(lambda: ternary_conv2d(x, packed, gamma))
                    dense_ms = t["median_ms"]
                if "ternary_conv2d_grouped" not in excluded:
                    reset_vram()
                    t = timer(lambda: ternary_conv2d_grouped(x, codes["codes"], codes["idx"], codes["counts"], gamma))
                    grouped_ms = t["median_ms"]
                points.append({
                    "layer": name, "ic": ic, "oc": oc, "h": h, "w": w, "batch": b,
                    "u_frac_param": u_frac if u_frac is not None else "control",
                    "u_frac_measured": stats["u_frac"],
                    "collapse_ratio": stats["collapse_ratio"],
                    "unique_per_channel_mean": stats["unique_per_channel_mean"],
                    "u_max": codes["u_max"],
                    "dense_ms": dense_ms, "grouped_ms": grouped_ms,
                    "speedup_dense_over_grouped": (dense_ms / grouped_ms) if (dense_ms and grouped_ms) else None,
                })
                print(f"[bench] sweep {name} u={u_frac} B{b} dense={dense_ms} grouped={grouped_ms}")
    return points


def crossover_analysis(points, conv_specs):
    """Measured and analytic crossover of the grouped path against dense packed."""
    out = []
    layers = sorted(set(p["layer"] for p in points))
    for layer in layers:
        for b in sorted(set(p["batch"] for p in points if p["layer"] == layer)):
            pts = [p for p in points if p["layer"] == layer and p["batch"] == b and p["grouped_ms"] and p["dense_ms"]]
            if not pts:
                continue
            pts.sort(key=lambda p: p["collapse_ratio"])
            oc = pts[0]["oc"]
            cross = None
            for p0, p1 in zip(pts, pts[1:]):
                s0 = p0["speedup_dense_over_grouped"]
                s1 = p1["speedup_dense_over_grouped"]
                if s0 is not None and s1 is not None and s0 < 1.0 <= s1:
                    import math
                    r0, r1 = math.log(p0["collapse_ratio"]), math.log(p1["collapse_ratio"])
                    w = (1.0 - s0) / (s1 - s0)
                    cross = float(math.exp(r0 + w * (r1 - r0)))
                    break
            out.append({
                "layer": layer, "batch": b, "oc": oc,
                "measured_crossover_collapse_ratio": cross,
                "analytic_prediction_r_star": 9.0 / (9.0 + oc),
                "at_collapse_ratio_1_speedup": pts[-1]["speedup_dense_over_grouped"],
                "at_collapse_ratio_min_speedup": pts[0]["speedup_dense_over_grouped"],
                "min_collapse_ratio_sampled": pts[0]["collapse_ratio"],
                "points": [{"collapse_ratio": p["collapse_ratio"], "u_frac": p["u_frac_measured"],
                            "dense_ms": p["dense_ms"], "grouped_ms": p["grouped_ms"],
                            "speedup": p["speedup_dense_over_grouped"]} for p in pts],
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["mm", "conv", "sweep", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--batches", default=",".join(str(b) for b in BATCHES))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--budget-seconds", type=float, default=280.0)
    ap.add_argument("--skip-oracle-check", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    oracle = load_oracle()
    excluded = set() if args.skip_oracle_check else excluded_kernels(oracle)
    if excluded:
        print(f"[bench] excluded by oracle: {sorted(excluded)}")
    elif not oracle:
        print("[bench] WARNING: no oracle.json found, measuring without a gate")

    batches = [int(b) for b in args.batches.split(",")]
    timer = Timer(args.warmup, args.reps)
    records = []
    sweep_points = []

    stages = ["mm", "conv", "sweep"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if time.time() - t_start > args.budget_seconds:
            print(f"[bench] budget exhausted before stage {stage}")
            break
        if stage == "mm":
            recs = bench_mm(batches, timer, excluded)
            records.extend(recs)
            existing = merge_json(args.out, recs)
            save_latency(args.out, existing, {"stages_done": sorted({stage}), "batches": batches,
                                              "warmup": args.warmup, "reps": args.reps})
        elif stage == "conv":
            recs = bench_conv(batches, timer, excluded)
            records.extend(recs)
            existing = merge_json(args.out, recs)
            save_latency(args.out, existing, {"stages_done": sorted({stage}), "batches": batches,
                                              "warmup": args.warmup, "reps": args.reps})
        elif stage == "sweep":
            points = bench_sweep(timer, excluded, batches=[b for b in batches if b <= 64])
            sweep_points.extend(points)
            os.makedirs(os.path.dirname(SWEEP_OUT), exist_ok=True)
            analysis = crossover_analysis(sweep_points, _conv_specs())
            payload = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "device": torch.cuda.get_device_name(0),
                "protocol": {
                    "sweep_param": "u_frac = unique 3x3 codes per input channel divided by OC",
                    "collapse_ratio": "unique codes per channel over the matched-sparsity null expectation (tcollapse.telemetry.null_model)",
                    "kernels": "ternary_conv2d_grouped (unique codebook with one-hot selector) vs ternary_conv2d (dense packed)",
                    "timer": "CUDA events, median over reps",
                },
                "points": sorted(points, key=lambda p: (p["layer"], p["batch"], p["collapse_ratio"])),
                "crossover": analysis,
                "measured_collapse_reference": measured_collapse_reference(),
                "note": "measured_collapse_reference lists the per-layer collapse ratios of the committed seed-42 runs, the regime a deployed kernel would face",
            }
            with open(SWEEP_OUT, "w") as f:
                json.dump(payload, f, indent=1)
            print(f"[bench] wrote {SWEEP_OUT}")

    print(f"[bench] stage wall time {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

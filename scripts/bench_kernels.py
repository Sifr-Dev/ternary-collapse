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
    noop_launch,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = "cuda"
DEFAULT_OUT = "artifacts/phase2/kernels/latency.json"
SWEEP_OUT = "artifacts/phase2/kernels/crossover.json"
ORACLE = "artifacts/phase2/kernels/oracle.json"

SWEEP_U_FRACS = (None, 0.75, 0.5, 0.25, 0.1875, 0.125, 0.09375, 0.0625, 0.0469, 0.03125, 0.0156)


class Timer:
    """CUDA-event timing, amortized over an inner burst plus a single-shot pass.

    ``median_ms`` is elapsed / inner, so back-to-back launches overlap and the
    number reflects GPU work rather than the per-launch CPU cost. On this device
    a single empty launch costs about 25 us, which would otherwise swamp every
    layer below a few hundred microseconds. ``single_shot_median_ms`` keeps the
    per-launch number for reference, and both are reported.
    """

    def __init__(self, warmup=10, reps=30, inner=10):
        self.warmup = warmup
        self.reps = reps
        self.inner = inner

    def _burst(self, fn, n, inner):
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(n):
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / inner)
        times.sort()
        return times

    def __call__(self, fn):
        for _ in range(self.warmup):
            fn()
        torch.cuda.synchronize()
        times = self._burst(fn, self.reps, self.inner)
        single = self._burst(fn, max(5, self.reps // 3), 1)
        n = len(times)
        med = statistics.median(times)
        lo = times[int(0.25 * (n - 1))]
        hi = times[int(0.75 * (n - 1))]
        return {
            "median_ms": med, "iqr_lo_ms": lo, "iqr_hi_ms": hi, "reps": n,
            "min_ms": times[0], "max_ms": times[-1],
            "inner": self.inner,
            "single_shot_median_ms": statistics.median(single),
            "single_shot_iqr_ms": [single[int(0.25 * (len(single) - 1))], single[int(0.75 * (len(single) - 1))]],
        }



# (path, bm, bn, bk, warps, stages); bm is the tensor-core tile height on the
# dot path and unused on the small-M path
MM_CANDIDATES = (
    ("mv", 0, 16, 256, 4, 3), ("mv", 0, 32, 256, 4, 3), ("mv", 0, 64, 128, 4, 3),
    ("mv", 0, 16, 128, 4, 3), ("mv", 0, 32, 128, 8, 3), ("mv", 0, 32, 512, 8, 2),
    ("dot", 16, 64, 64, 4, 3), ("dot", 32, 64, 64, 4, 3), ("dot", 64, 64, 64, 4, 3),
    ("dot", 32, 128, 64, 4, 3), ("dot", 64, 128, 64, 8, 3), ("dot", 32, 64, 128, 4, 3),
    ("dot", 128, 64, 64, 8, 3), ("dot", 64, 32, 128, 4, 3),
)
CONV_CANDIDATES = (
    (32, 32, 32, 4, 2), (64, 32, 32, 4, 2), (64, 64, 32, 4, 2),
    (128, 64, 32, 8, 2), (64, 64, 64, 8, 2), (128, 32, 64, 4, 2),
    (256, 32, 32, 4, 2),
)


def tune(make, candidates, warmup=3, reps=7):
    """Pick the fastest launch configuration for one case and report the winner."""
    best = None
    for cfg in candidates:
        try:
            fn = make(cfg)
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t = Timer(0, reps)(fn)
        except Exception:
            continue
        if best is None or t["median_ms"] < best[1]["median_ms"]:
            best = (cfg, t)
    return best


def mm_fn(x, pw, cfg):
    path, bm, bn, bk, w, st = cfg
    return lambda: ternary_mm(x, pw, bm=bm, bn=bn, bk=bk, warps=w, stages=st, path=path)


def conv_fn(x, packed, gamma, cfg):
    bp, bo, bi, w, st = cfg
    return lambda: ternary_conv2d(x, packed, gamma, bp=bp, bo=bo, bi=bi, warps=w, stages=st)


def load_oracle(path=ORACLE):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def excluded_kernels(oracle):
    """Kernels with a hard oracle mismatch. UNSUPPORTED marks a variant outside
    the timed set (the tf32 decode path), not a broken kernel, so it does not
    exclude the FP32 kernel of the same name."""
    if not oracle:
        return set()
    return {c["kernel"] for c in oracle.get("cases", []) if c.get("status") == "FAIL"}


def record(case_id, family, kernel, precision, shape, batch, timing, weight_bytes, flops,
           vram_mb, extra=None):
    med = timing["median_ms"]
    rec = {
        "key": f"{case_id}|{kernel}|{precision}",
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


def merge_json(path, new_records, key="key"):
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
        "records": sorted(records.values(), key=lambda r: (r["case_id"], r["kernel"])),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)


def vram_mb():
    return torch.cuda.max_memory_allocated() / 1e6


def reset_vram():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def bench_mm(batches, timer, excluded, flush=None, args=None, deadline=None):
    records = []
    sizes = []
    for dataset in ("cifar10", "fmnist"):
        for family in ("mlp", "vgg11"):
            for spec in layer_shapes(dataset, family):
                if spec["kind"] == "linear":
                    sizes.append((spec["name"], spec["n"], spec["k"]))
    sizes = sorted(set((n, k) for _, n, k in sizes))
    for (n, k) in sizes:
        if deadline and time.time() > deadline:
            print("[bench] deadline reached in mm stage")
            break
        q, gamma = synthetic_ternary_matrix(n, k, seed=7)
        q, gamma = q.to(DEVICE), gamma.to(DEVICE)
        pw = pack_matrix(q, gamma)
        sw = SparseTernary(q, gamma)
        wq32 = (q.float() * gamma.reshape(-1, 1) if gamma.numel() > 1 else q.float() * gamma).contiguous()
        mods = {dt: nn.Linear(k, n, bias=False).to(device=DEVICE, dtype=dt)
                for dt in (torch.float32, torch.float16, torch.bfloat16)}
        with torch.no_grad():
            for dt, m in mods.items():
                m.weight.copy_(wq32.to(dt))
        compiled = {}
        for dt in (() if args.skip_compile else (torch.float32,)):
            try:
                compiled[dt] = torch.compile(mods[dt], dynamic=True)
            except Exception as exc:  # pragma: no cover - compile is best effort
                print(f"[bench] torch.compile failed for {dt}: {exc}")
        for b in batches:
            if deadline and time.time() > deadline:
                print("[bench] deadline reached in mm stage")
                break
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
                default_cfg = ("mv", 0, 16, 256, 4, 3) if b <= 16 else ("dot", 32, 64, 64, 4, 3)
                tuned = tune(lambda cfg: mm_fn(x, pw, cfg), MM_CANDIDATES) if args.tune else (default_cfg, None)
                fn = mm_fn(x, pw, tuned[0])
                t = timer(fn)
                records.append(record(base, "matmul", "ternary_mm_packed", "fp32_ieee", shape, b, t,
                                      pw.nbytes(), flops, vram_mb(),
                                      {"packing": "2-bit packed weights, in-register unpack, fp32 accumulate",
                                       "launch_config": tuned[0]}))
            if "ternary_mm_int8" not in excluded:
                reset_vram()
                xq, sx = quantize_absmax_int8(x)
                dot_cands = tuple(c for c in MM_CANDIDATES if c[0] == "dot")
                cfg8 = tune(lambda c: (lambda: ternary_mm_int8(xq, sx, pw, bm=c[1], bn=c[2], bk=c[3], warps=c[4], stages=c[5])),
                            dot_cands)[0] if args.tune else ("dot", 32, 64, 64, 4, 3)
                t = timer(lambda: ternary_mm_int8(xq, sx, pw, bm=cfg8[1], bn=cfg8[2], bk=cfg8[3], warps=cfg8[4], stages=cfg8[5]))
                records.append(record(base, "matmul", "ternary_mm_int8", "int8xint8_int32", shape, b, t,
                                      pw.nbytes(), flops, vram_mb(),
                                      {"packing": "2-bit packed trits, int8 activations, int32 accumulate",
                                       "excludes_activation_quantize": True, "launch_config": cfg8}))
            if "ternary_mm_skipzero" not in excluded:
                reset_vram()
                t = Timer(max(2, timer.warmup // 3), max(8, timer.reps // 3), 2)(lambda: ternary_mm_skipzero(x, sw))
                records.append(record(base, "matmul", "ternary_mm_skipzero", "fp32", shape, b, t,
                                      sw.nbytes(), flops * sw.nonzero_frac(), vram_mb(),
                                      {"packing": "csr nonzero list, 4B index + 1B sign",
                                       "nonzero_frac": sw.nonzero_frac()}))
            print(f"[bench] mm {n}x{k} B{b} done", flush=True)
        if flush:
            flush(records)
    return records


BIG_MM_SHAPES = ((8192, 16384),)


def bench_bigmm(batches, timer, excluded, flush=None, args=None, deadline=None):
    timer = Timer(3, 5, 2)
    """Linear layers large enough that FP32 weights cannot stay in L2.

    This is the regime where 2-bit packing should pay: at batch 1 the FP32
    baseline has to stream the whole weight matrix from HBM while the packed
    kernel streams an eighth of that. It quantifies where the crossover in
    layer size sits for this device.
    """
    records = []
    for (n, k) in BIG_MM_SHAPES:
        if deadline and time.time() > deadline:
            break
        q, gamma = synthetic_ternary_matrix(n, k, seed=13)
        q, gamma = q.to(DEVICE), gamma.to(DEVICE)
        pw = pack_matrix(q, gamma)
        wq32 = (q.float() * gamma.reshape(-1, 1) if gamma.numel() > 1 else q.float() * gamma).contiguous()
        mods = {dt: nn.Linear(k, n, bias=False).to(device=DEVICE, dtype=dt)
                for dt in (torch.float32, torch.float16, torch.bfloat16)}
        with torch.no_grad():
            for dt, m in mods.items():
                m.weight.copy_(wq32.to(dt))
        del wq32
        shape = {"n": n, "k": k}
        for b in batches:
            if deadline and time.time() > deadline:
                break
            xs = {dt: torch.randn(b, k, device=DEVICE, dtype=dt) for dt in mods}
            base = f"bigmm/{n}x{k}/B{b}"
            flops = _mm_flops(shape, b)
            for dt, tag in ((torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")):
                reset_vram()
                with torch.no_grad():
                    t = timer(lambda dt=dt: mods[dt](xs[dt]))
                records.append(record(base, "bigmm", f"torch_{tag}", tag, shape, b, t,
                                      n * k * (4 if dt == torch.float32 else 2), flops, vram_mb()))
            if "ternary_mm" not in excluded:
                reset_vram()
                x = xs[torch.float32]
                cfg = tune(lambda c: mm_fn(x, pw, c), MM_CANDIDATES)[0] if args.tune else ("mv", 0, 16, 256, 4, 3)
                t = timer(mm_fn(x, pw, cfg))
                records.append(record(base, "bigmm", "ternary_mm_packed", "fp32_ieee", shape, b, t,
                                      pw.nbytes(), flops, vram_mb(),
                                      {"packing": "2-bit packed weights, in-register unpack, fp32 accumulate",
                                       "launch_config": cfg}))
            print(f"[bench] bigmm {n}x{k} B{b} done", flush=True)
            if flush:
                flush(records)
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


def _done_cases(path):
    if not os.path.exists(path):
        return set()
    try:
        with open(path) as f:
            blob = json.load(f)
        return {r["case_id"] for r in blob.get("records", [])}
    except Exception:
        return set()


def bench_conv(batches, timer, excluded, flush=None, args=None, deadline=None):
    records = []
    done = _done_cases(args.out)
    for spec in _conv_specs():
        if args.only_layers and args.only_layers not in spec["name"]:
            continue
        if all(f"conv/{spec['name']}/B{b}" in done for b in batches):
            print(f"[bench] conv {spec['name']} already measured, skipping")
            continue
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        q, gamma = synthetic_conv_weight(ic, oc, seed=5)
        q, gamma = q.to(DEVICE), gamma.to(DEVICE)
        packed = pack_conv_taps(q)
        wq = (q.float() * gamma).contiguous()
        mods = {dt: nn.Conv2d(ic, oc, 3, 1, 1, bias=False).to(device=DEVICE, dtype=dt)
                for dt in (torch.float32, torch.float16, torch.bfloat16)}
        with torch.no_grad():
            for dt, m in mods.items():
                m.weight.copy_(wq.to(dt))
        try:
            comp = None if args.skip_compile else torch.compile(mods[torch.float32], dynamic=True)
        except Exception:
            comp = None
        shape = {"ic": ic, "oc": oc, "h": h, "w": w}
        for b in batches:
            if deadline and time.time() > deadline:
                print("[bench] deadline reached in conv stage")
                break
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
                tuned = tune(lambda cfg: conv_fn(x, packed, gamma, cfg), CONV_CANDIDATES) if args.tune else ((64, 64, 32, 4, 2), None)
                t = timer(conv_fn(x, packed, gamma, tuned[0]))
                records.append(record(base, "conv2d", "ternary_conv2d_packed", "fp32_ieee", shape, b, t,
                                      packed.numel(), flops, vram_mb(),
                                      {"packing": "tap-major 2-bit packed weights, fp32 accumulate",
                                       "launch_config": tuned[0]}))
            print(f"[bench] conv {spec['name']} B{b} done", flush=True)
        if flush:
            flush(records)
    return records


def _load_sweep_points():
    if not os.path.exists(SWEEP_OUT):
        return []
    try:
        with open(SWEEP_OUT) as f:
            blob = json.load(f)
        return blob.get("points", [])
    except Exception:
        return []


def _sweep_key(p):
    return (p["layer"], str(p["u_frac_param"]), p["batch"])


def bench_sweep(timer, excluded, batches=(1, 16, 64), shapes=None, flush=None):
    """Grouped-tap vs dense packed conv across the collapse ratio."""
    points = _load_sweep_points()
    done = {_sweep_key(p) for p in points}
    specs = {s["name"]: s for s in _conv_specs()}
    names = shapes or ["cifar10/features.3", "cifar10/features.6"]
    for name in names:
        spec = specs[name]
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        shape = {"ic": ic, "oc": oc, "h": h, "w": w}
        for u_frac in SWEEP_U_FRACS:
            q, gamma = synthetic_conv_weight(ic, oc, seed=5, u_frac=u_frac)
            q, gamma = q.to(DEVICE), gamma.to(DEVICE)
            packed = pack_conv_taps(q)
            codes = dedup_conv_codes(q)
            stats = collapse_ratio_of(q)
            for b in batches:
                if (name, str(u_frac), b) in done:
                    continue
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
                print(f"[bench] sweep {name} u={u_frac} B{b} dense={dense_ms} grouped={grouped_ms}", flush=True)
            if flush:
                flush(points)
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
            import math
            for p0, p1 in zip(pts, pts[1:]):
                s0 = p0["speedup_dense_over_grouped"]
                s1 = p1["speedup_dense_over_grouped"]
                if s0 is None or s1 is None:
                    continue
                if (s0 - 1.0) * (s1 - 1.0) <= 0.0 and s0 != s1:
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


def _sweep_payload(points):
    analysis = crossover_analysis(points, _conv_specs())
    return {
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", help="mm, conv, sweep, all, or a comma separated list")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--batches", default=",".join(str(b) for b in BATCHES))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--budget-seconds", type=float, default=280.0)
    ap.add_argument("--skip-oracle-check", action="store_true")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--only-layers", default=None, help="substring filter on conv layer names")
    ap.add_argument("--tune", action="store_true", default=True)
    ap.add_argument("--no-tune", dest="tune", action="store_false")
    ap.add_argument("--sweep-reps", type=int, default=20)
    ap.add_argument("--sweep-warmup", type=int, default=5)
    args = ap.parse_args()

    t_start = time.time()
    deadline = t_start + args.budget_seconds
    oracle = load_oracle()
    excluded = set() if args.skip_oracle_check else excluded_kernels(oracle)
    if excluded:
        print(f"[bench] excluded by oracle: {sorted(excluded)}")
    elif not oracle:
        print("[bench] WARNING: no oracle.json found, measuring without a gate")

    batches = [int(b) for b in args.batches.split(",")]
    timer = Timer(args.warmup, args.reps)
    probe = torch.zeros(1, device=DEVICE)
    floor = Timer(args.warmup, args.reps, 10)(lambda: noop_launch(probe))
    print(f"[bench] launch floor: amortized {floor['median_ms'] * 1000:.1f} us, "
          f"single shot {floor['single_shot_median_ms'] * 1000:.1f} us")
    records = []
    sweep_points = []

    stages = ["mm", "conv", "bigmm", "sweep"] if args.stage == "all" else [x.strip() for x in args.stage.split(",")]
    for stage in stages:
        if time.time() - t_start > args.budget_seconds:
            print(f"[bench] budget exhausted before stage {stage}")
            break
        if stage in ("mm", "conv", "bigmm"):
            def flush(recs, stage=stage):
                existing = merge_json(args.out, recs)
                save_latency(args.out, existing, {"stages_done": [stage], "batches": batches,
                                                  "warmup": args.warmup, "reps": args.reps,
                                                  "launch_floor": floor})
            fn = {"mm": bench_mm, "conv": bench_conv, "bigmm": bench_bigmm}[stage]
            use_batches = [1, 8] if stage == "bigmm" else batches
            recs = fn(use_batches, timer, excluded, flush=flush, args=args, deadline=deadline)
            records.extend(recs)
            flush(recs)
        elif stage == "sweep":
            st = Timer(args.sweep_warmup, args.sweep_reps)

            def flush_sweep(pts):
                os.makedirs(os.path.dirname(SWEEP_OUT), exist_ok=True)
                payload = _sweep_payload(pts)
                with open(SWEEP_OUT, "w") as f:
                    json.dump(payload, f, indent=1)

            points = bench_sweep(st, excluded, batches=[b for b in batches if b <= 64], flush=flush_sweep)
            sweep_points.extend(points)
            payload = _sweep_payload(sweep_points)
            with open(SWEEP_OUT, "w") as f:
                json.dump(payload, f, indent=1)
            print(f"[bench] wrote {SWEEP_OUT}")

    print(f"[bench] stage wall time {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

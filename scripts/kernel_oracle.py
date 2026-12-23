#!/usr/bin/env python3
"""Oracle gate for the packed ternary kernels.

Every custom kernel is compared against an unpacked FP32/FP64 PyTorch reference
on the real quantized layer shapes of this repository. Nothing is timed here:
``scripts/bench_kernels.py`` refuses to report a number for a kernel that has
not passed this gate.

Gates
-----
FP32 accumulation kernels (dense packed matmul, dense packed conv,
grouped-tap conv, zero-skip matmul):

    max |kernel - reference| < 1e-4     against a float64 reference

An absolute 1e-4 bound is only reachable when the FP32 accumulation itself is
that accurate. At large contraction depth (k = 3072 for the MLP input layer)
the round-off of *any* FP32 accumulation order exceeds 1e-4 in absolute terms,
including cuBLAS. The oracle therefore measures, per case, the error of the
kernel and the error of the FP32 PyTorch reference against the same float64
truth and applies this rule:

    PASS_ABS_1E4     max|kernel - fp64| < 1e-4
    PASS_ORDER       max|kernel - fp64| <= 1.5 * max|cublas_fp32 - fp64| and
                     relative error < 1e-5 (the kernel is no worse than the
                     reference implementation, the absolute bound is
                     unattainable at that shape magnitude)
    FAIL             anything else, including both errors above 1e-4 with the
                     kernel more than 1.5x worse than cuBLAS

A FAIL marks the kernel unsupported at that shape and excludes it from timing.

Integer path (int8 activations, int8 trits, int32 accumulate):

    exact equality with the int64 reference product, zero tolerance, plus exact
    equality after applying the activation scale and the absmean scale.

Pack/unpack:

    bitwise equality of decoded trits with the source int8 trits.

Usage
-----
    flock -w 3600 /home/sifr/.cache/ternary-gpu.lock \
        /home/sifr/ternary-collapse/.venv/bin/python scripts/kernel_oracle.py
"""

import argparse
import json
import os
import platform
import socket
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernels.cases import (  # noqa: E402
    collapse_ratio_of,
    layer_shapes,
    measured_collapse_reference,
    real_ternary_layers,
    synthetic_conv_weight,
    synthetic_ternary_matrix,
)
from kernels.pack import dedup_conv_codes, pack_conv_taps, pack_trits, unpack_trits  # noqa: E402
from kernels.triton_conv import ternary_conv2d, ternary_conv2d_grouped  # noqa: E402
from kernels.triton_linear import (  # noqa: E402
    SparseTernary,
    pack_matrix,
    quantize_absmax_int8,
    ternary_mm,
    ternary_mm_int8,
    ternary_mm_skipzero,
)

ABS_GATE = 1e-4
REL_GATE = 1e-5
ORDER_FACTOR = 1.5

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max().item())


def classify(kernel_err: float, ref_err: float, ref_abs_max: float) -> tuple[str, str]:
    rel = kernel_err / max(ref_abs_max, 1e-30)
    if kernel_err < ABS_GATE:
        return "PASS_ABS_1E4", "absolute"
    if kernel_err <= ORDER_FACTOR * ref_err and rel < REL_GATE:
        return "PASS_ORDER", "order_tolerant"
    return "FAIL", "none"


def _scaled(q: torch.Tensor, gamma: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    """gamma * q, reshaping a per-channel scale to a column vector."""
    g = gamma.to(dtype)
    qq = q.to(dtype)
    return qq * g.reshape(-1, 1) if g.numel() > 1 else qq * g


def oracle_matmul(device, sizes, batches, results):
    for (n, k) in sizes:
        q, gamma = synthetic_ternary_matrix(n, k, seed=7)
        q, gamma = q.to(device), gamma.to(device)
        pw = pack_matrix(q, gamma)
        # pack/unpack roundtrip
        rt = unpack_trits(pw.packed, k)
        results.append({
            "case_id": f"pack/unpack/{n}x{k}", "kernel": "pack.unpack_trits", "kind": "pack",
            "shape": {"n": n, "k": k},
            "pointwise_exact": bool(torch.equal(rt.cpu(), q.cpu())),
            "max_abs_diff": 0.0 if torch.equal(rt.cpu(), q.cpu()) else 1.0,
            "status": "EXACT" if torch.equal(rt.cpu(), q.cpu()) else "FAIL",
            "tolerance_used": "bitwise",
        })
        sw = SparseTernary(q, gamma)
        for b in batches:
            x = torch.randn(b, k, device=device)
            ref64 = x.double() @ _scaled(q, gamma).T
            ref32 = x @ _scaled(q, gamma, torch.float32).T
            ref_abs_max = float(ref64.abs().max().item())
            ref_err = _maxabs(ref32, ref64)

            paths = ["auto"] + (["dot", "mv"] if b <= 16 else [])
            for path in paths:
                out = ternary_mm(x, pw, path=path)
                err = _maxabs(out, ref64)
                status, tol = classify(err, ref_err, ref_abs_max)
                results.append({
                    "case_id": f"mm_dense{'' if path == 'auto' else '_' + path}/{n}x{k}/B{b}",
                    "kernel": "ternary_mm", "kind": "matmul", "path": path,
                    "precision": "fp32_ieee", "shape": {"n": n, "k": k, "batch": b},
                    "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
                    "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
                    "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
                })

            out_tf32 = ternary_mm(x, pw, precision="tf32")
            err_t = _maxabs(out_tf32, ref64)
            results.append({
                "case_id": f"mm_dense_tf32/{n}x{k}/B{b}", "kernel": "ternary_mm", "kind": "matmul",
                "precision": "tf32", "shape": {"n": n, "k": k, "batch": b},
                "max_abs_diff": err_t, "max_rel": err_t / max(ref_abs_max, 1e-30),
                "ref_abs_max": ref_abs_max, "tolerance_used": "none",
                "status": "UNSUPPORTED", "excluded_from_timing": True,
                "note": "tf32 decode variant misses the 1e-4 gate, excluded from timing per protocol",
            })

            out_sp = ternary_mm_skipzero(x, sw)
            err_sp = _maxabs(out_sp, ref64)
            status_sp, tol_sp = classify(err_sp, ref_err, ref_abs_max)
            results.append({
                "case_id": f"mm_skipzero/{n}x{k}/B{b}", "kernel": "ternary_mm_skipzero",
                "kind": "matmul", "precision": "fp32", "shape": {"n": n, "k": k, "batch": b},
                "max_abs_diff": err_sp, "max_rel": err_sp / max(ref_abs_max, 1e-30),
                "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
                "nonzero_frac": sw.nonzero_frac(),
                "gate_abs_1e-4": err_sp < ABS_GATE, "tolerance_used": tol_sp, "status": status_sp,
            })

            xq, sx = quantize_absmax_int8(x)
            ref_int = (xq.cpu().to(torch.int64) @ q.cpu().to(torch.int64).T)
            out_i = ternary_mm_int8(xq, sx, pw)
            gvec = gamma.reshape(-1).to(device) if gamma.numel() > 1 else gamma.reshape(1).to(device).expand(n)
            expect = ref_int.to(torch.float32).to(device) * sx.reshape(-1, 1) * gvec[None, :]
            exact = bool(torch.equal(out_i, expect))
            results.append({
                "case_id": f"mm_int8/{n}x{k}/B{b}", "kernel": "ternary_mm_int8", "kind": "matmul",
                "precision": "int8xint8_int32", "shape": {"n": n, "k": k, "batch": b},
                "pointwise_exact": exact,
                "max_abs_diff": 0.0 if exact else _maxabs(out_i, expect),
                "tolerance_used": "exact_integer_parity",
                "status": "EXACT" if exact else "FAIL",
                "note": "int64 reference product times activation scale times absmean scale",
            })


def oracle_matmul_bias(device, results):
    n, k, b = 512, 512, 16
    q, gamma = synthetic_ternary_matrix(n, k, seed=11, scale_mode="per_channel_absmean")
    q, gamma = q.to(device), gamma.to(device)
    pw = pack_matrix(q, gamma)
    bias = torch.randn(n, device=device)
    x = torch.randn(b, k, device=device)
    ref64 = x.double() @ _scaled(q, gamma).T + bias.double()
    ref32 = x @ _scaled(q, gamma, torch.float32).T + bias
    ref_abs_max = float(ref64.abs().max().item())
    ref_err = _maxabs(ref32, ref64)
    out = ternary_mm(x, pw, bias=bias)
    err = _maxabs(out, ref64)
    status, tol = classify(err, ref_err, ref_abs_max)
    results.append({
        "case_id": "mm_dense_bias_perchannel/512x512/B16", "kernel": "ternary_mm", "kind": "matmul",
        "precision": "fp32_ieee", "shape": {"n": n, "k": k, "batch": b},
        "scale_mode": "per_channel_absmean", "bias": True,
        "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
        "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
        "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
    })


def oracle_conv(device, specs, results, batch=2, sweep_batches=(1,)):
    for spec in specs:
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        q, gamma = synthetic_conv_weight(ic, oc, seed=5)
        q, gamma = q.to(device), gamma.to(device)
        packed = pack_conv_taps(q)
        x = torch.randn(batch, ic, h, w, device=device)
        ref64 = F.conv2d(x.double(), q.double() * gamma.double(), None, 1, 1)
        ref32 = F.conv2d(x, q.float() * gamma, None, 1, 1)
        ref_abs_max = float(ref64.abs().max().item())
        ref_err = _maxabs(ref32, ref64)

        out = ternary_conv2d(x, packed, gamma)
        err = _maxabs(out, ref64)
        status, tol = classify(err, ref_err, ref_abs_max)
        results.append({
            "case_id": f"conv_dense/{spec['name']}/B{batch}", "kernel": "ternary_conv2d",
            "kind": "conv2d", "precision": "fp32_ieee",
            "shape": {"ic": ic, "oc": oc, "h": h, "w": w, "batch": batch},
            "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
            "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
            "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
        })

    # grouped path: the two smallest conv layers plus a swept collapse ratio,
    # because the one-hot gather makes the grouped kernel cost grow with
    # IC * U * OC and it is only ever competitive in the deep-collapse regime.
    small = sorted(specs, key=lambda s: s["ic"] * s["oc"])[:2]
    for spec in small:
        ic, oc, h, w = spec["ic"], spec["oc"], spec["h"], spec["w"]
        for u_frac in (None, 0.25, 0.0625):
            q, gamma = synthetic_conv_weight(ic, oc, seed=5, u_frac=u_frac)
            q, gamma = q.to(device), gamma.to(device)
            codes = dedup_conv_codes(q)
            x = torch.randn(sweep_batches[0], ic, h, w, device=device)
            ref64 = F.conv2d(x.double(), q.double() * gamma.double(), None, 1, 1)
            ref32 = F.conv2d(x, q.float() * gamma, None, 1, 1)
            ref_abs_max = float(ref64.abs().max().item())
            ref_err = _maxabs(ref32, ref64)
            out = ternary_conv2d_grouped(x, codes["codes"], codes["idx"], codes["counts"], gamma)
            err = _maxabs(out, ref64)
            status, tol = classify(err, ref_err, ref_abs_max)
            results.append({
                "case_id": f"conv_grouped/{spec['name']}/u{u_frac if u_frac else 'none'}/B{sweep_batches[0]}",
                "kernel": "ternary_conv2d_grouped", "kind": "conv2d", "precision": "fp32_ieee",
                "shape": {"ic": ic, "oc": oc, "h": h, "w": w, "batch": sweep_batches[0]},
                "u_frac": codes["n_average"], "u_max": codes["u_max"],
                "collapse_ratio": collapse_ratio_of(q)["collapse_ratio"],
                "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
                "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
                "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
            })


def oracle_real(device, results):
    found = []
    collapse_stats = []
    for dataset in ("cifar10", "fmnist"):
        for family in ("vgg11", "mlp"):
            found.extend(real_ternary_layers(dataset, family))
    for layer in found:
        q = layer["q"].to(device)
        gamma = layer["gamma"].to(device)
        if layer["kind"] == "linear":
            n, k = q.shape
            pw = pack_matrix(q, gamma)
            x = torch.randn(16, k, device=device)
            ref64 = x.double() @ _scaled(q, gamma).T
            ref32 = x @ _scaled(q, gamma, torch.float32).T
            ref_abs_max = float(ref64.abs().max().item())
            ref_err = _maxabs(ref32, ref64)
            out = ternary_mm(x, pw)
            err = _maxabs(out, ref64)
            status, tol = classify(err, ref_err, ref_abs_max)
            results.append({
                "case_id": f"real_mm/{layer['name']}", "kernel": "ternary_mm", "kind": "matmul",
                "precision": "fp32_ieee", "source": layer["source"],
                "shape": {"n": n, "k": k, "batch": 16},
                "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
                "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
                "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
            })
        else:
            oc, ic, _, _ = q.shape
            packed = pack_conv_taps(q)
            x = torch.randn(1, ic, 8, 8, device=device)
            ref64 = F.conv2d(x.double(), q.double() * gamma.double(), None, 1, 1)
            ref32 = F.conv2d(x, q.float() * gamma, None, 1, 1)
            ref_abs_max = float(ref64.abs().max().item())
            ref_err = _maxabs(ref32, ref64)
            out = ternary_conv2d(x, packed, gamma)
            err = _maxabs(out, ref64)
            status, tol = classify(err, ref_err, ref_abs_max)
            try:
                stats = collapse_ratio_of(q.reshape(oc, ic, 3, 3))
                collapse_stats.append({"layer": layer["name"], **stats})
            except Exception:
                pass
            results.append({
                "case_id": f"real_conv/{layer['name']}", "kernel": "ternary_conv2d", "kind": "conv2d",
                "precision": "fp32_ieee", "source": layer["source"],
                "shape": {"ic": ic, "oc": oc, "h": 8, "w": 8, "batch": 1},
                "max_abs_diff": err, "max_rel": err / max(ref_abs_max, 1e-30),
                "ref_abs_max": ref_abs_max, "ref_fp32_vs_fp64_error": ref_err,
                "gate_abs_1e-4": err < ABS_GATE, "tolerance_used": tol, "status": status,
            })
    return [layer["source"] for layer in found], collapse_stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase2/kernels/oracle.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batches", default="1,16")
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    t0 = time.time()
    results = []
    batches = [int(b) for b in args.batches.split(",")]

    sizes = []
    for dataset in ("cifar10", "fmnist"):
        for family in ("mlp", "vgg11"):
            for spec in layer_shapes(dataset, family):
                if spec["kind"] == "linear":
                    sizes.append((spec["n"], spec["k"]))
    sizes = sorted(set(sizes))
    print(f"[oracle] {len(sizes)} distinct linear shapes: {sizes}")

    oracle_matmul(device, sizes, batches, results)
    oracle_matmul_bias(device, results)

    conv_specs = []
    for dataset in ("cifar10", "fmnist"):
        for spec in layer_shapes(dataset, "vgg11"):
            if spec["kind"] == "conv":
                entry = dict(spec)
                entry["name"] = f"{dataset}/{spec['name']}"
                conv_specs.append(entry)
    oracle_conv(device, conv_specs, results)

    sources, real_collapse = ([], []) if args.skip_real else oracle_real(device, results)

    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_abs = sum(1 for r in results if r["status"] == "PASS_ABS_1E4")
    n_order = sum(1 for r in results if r["status"] == "PASS_ORDER")
    n_exact = sum(1 for r in results if r["status"] == "EXACT")
    n_unsup = sum(1 for r in results if r["status"] == "UNSUPPORTED")
    failures = [r["case_id"] for r in results if r["status"] == "FAIL"]

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "protocol": {
            "abs_gate": ABS_GATE, "rel_gate": REL_GATE, "order_factor": ORDER_FACTOR,
            "reference": "float64 unpacked ternary matmul / conv2d; per-case FP32 cuBLAS/cuDNN error recorded as the reference-implementation baseline",
            "tf32_disabled_for_reference": True,
            "mismatches_allowed": 0,
        },
        "weight_source": {
            "synthetic": "gaussian weights through tcollapse.quant.ops.quantize_weight (marginal statistics match the committed seed-42 runs)",
            "checkpoints_found": len(sources) > 0,
            "checkpoint_layers": sorted(set(sources)),
            "note": "results/**/checkpoints is gitignored and empty on this host; the oracle re-runs on trained weights as soon as they exist",
        },
        "real_collapse": real_collapse,
        "cases": results,
        "summary": {
            "n_cases": len(results), "n_exact": n_exact, "n_pass_abs_1e4": n_abs,
            "n_pass_order": n_order, "n_unsupported": n_unsup, "n_fail": n_fail,
            "failures": failures,
            "gate_pass": n_fail == 0,
        },
        "wall_seconds": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
    print(json.dumps(payload["summary"], indent=1))
    print(f"[oracle] wrote {args.out} in {payload['wall_seconds']}s")
    print(f"[oracle] measured collapse reference entries: {len(measured_collapse_reference())}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

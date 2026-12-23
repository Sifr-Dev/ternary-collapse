#!/usr/bin/env python3
"""Render the markdown tables of artifacts/phase2/kernels/README.md from the receipts.

Every figure in the tables is read from oracle.json, latency.json or
crossover.json; nothing is typed in by hand, so the README cannot drift from
the measurements.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "phase2", "kernels")
README = os.path.join(KDIR, "README.md")
START, END = "<!-- TABLES:START -->", "<!-- TABLES:END -->"

BASE_ORDER = ["torch_fp32", "torch_fp16", "torch_bf16", "torch_compile_fp32", "torch_compile_fp16"]
TERN_ORDER = ["ternary_mm_packed", "ternary_mm_int8", "ternary_mm_skipzero",
              "ternary_conv2d_packed", "ternary_conv2d_grouped"]


def load(name):
    path = os.path.join(KDIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt_ms(x):
    if x is None:
        return "-"
    if x < 0.01:
        return f"{x * 1000:.2f}us"
    if x < 1:
        return f"{x:.3f}"
    return f"{x:.2f}"


def oracle_table(oracle):
    if not oracle:
        return ["_oracle.json missing: no kernel has passed the gate yet._", ""]
    cases = oracle["cases"]
    by_kernel = {}
    for c in cases:
        k = c["kernel"] if c.get("precision") in (None, "fp32_ieee", "int8xint8_int32", "fp32") else f"{c['kernel']} ({c['precision']})"
        e = by_kernel.setdefault(k, {"n": 0, "abs": 0, "order": 0, "exact": 0, "fail": 0, "unsup": 0,
                                     "worst_abs": 0.0, "worst_rel": 0.0})
        e["n"] += 1
        if c.get("status") != "UNSUPPORTED":
            e["worst_abs"] = max(e["worst_abs"], c.get("max_abs_diff") or 0.0)
            e["worst_rel"] = max(e["worst_rel"], c.get("max_rel") or 0.0)
        st = c.get("status")
        if st == "PASS_ABS_1E4":
            e["abs"] += 1
        elif st == "PASS_ORDER":
            e["order"] += 1
        elif st == "EXACT":
            e["exact"] += 1
        elif st == "UNSUPPORTED":
            e["unsup"] += 1
        else:
            e["fail"] += 1
    s = oracle["summary"]
    lines = [
        f"Oracle: **{s['n_cases']} cases, {s['n_fail']} mismatches** "
        f"({s['n_exact']} exact, {s['n_pass_abs_1e4']} within 1e-4 absolute, "
        f"{s['n_pass_order']} within the FP32-accumulation-order bound, "
        f"{s['n_unsupported']} unsupported). Device: {oracle['device']}, "
        f"torch {oracle['torch']}, triton {oracle['triton']}.",
        "",
        "| kernel | cases | exact | abs < 1e-4 | order bound | unsupported | fail | worst abs diff | worst rel |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in sorted(by_kernel):
        e = by_kernel[k]
        lines.append(f"| `{k}` | {e['n']} | {e['exact']} | {e['abs']} | {e['order']} | {e['unsup']} | {e['fail']} "
                     f"| {e['worst_abs']:.2e} | {e['worst_rel']:.1e} |")
    lines.append("")
    order = [c for c in cases if c.get("status") == "PASS_ORDER"]
    if order:
        lines.append("Cases where the absolute 1e-4 bound is unreachable because FP32 accumulation round-off "
                     "alone exceeds it (kernel error against FP32 cuBLAS/cuDNN error, both against float64):")
        lines.append("")
        lines.append("| case | kernel abs diff | FP32 baseline abs diff | tolerance used |")
        lines.append("|---|---|---|---|")
        for c in order:
            lines.append(f"| {c['case_id']} | {c['max_abs_diff']:.2e} | "
                         f"{c.get('ref_fp32_vs_fp64_error', float('nan')):.2e} | {c['tolerance_used']} |")
        lines.append("")
    return lines


def latency_table(lat, family):
    if not lat:
        return [f"_{family} latency missing._", ""]
    recs = [r for r in lat["records"] if r["family"] == family]
    if not recs:
        return [f"_{family} latency missing._", ""]
    cases = {}
    for r in recs:
        key = r["case_id"]
        cases.setdefault(key, {"batch": r["batch"], "shape": r["shape"], "cells": {}})
        cases[key]["cells"][r["kernel"]] = r
    lines = []
    for key in sorted(cases, key=lambda k: (str(cases[k]["shape"]), cases[k]["batch"])):
        c = cases[key]
        sh = c["shape"]
        head = ", ".join(f"{k}={v}" for k, v in sh.items())
        lines.append(f"**{key}** ({head}, latency in ms, median [IQR])")
        lines.append("")
        cols = [k for k in BASE_ORDER + TERN_ORDER if k in c["cells"]]
        lines.append("| kernel | median ms | IQR ms | GFLOP/s | weight GB/s | bits/param |")
        lines.append("|---|---|---|---|---|---|")
        for k in cols:
            r = c["cells"][k]
            lat_m = r["latency"]
            q = f"{fmt_ms(lat_m['iqr_lo_ms'])}-{fmt_ms(lat_m['iqr_hi_ms'])}"
            bpp = r.get("bits_per_param")
            lines.append(f"| `{k}` | {fmt_ms(lat_m['median_ms'])} | {q} | "
                         f"{r['gflops']:.0f} | {r['weight_gbps']:.1f} | "
                         f"{bpp:.2f} |" if bpp else
                         f"| `{k}` | {fmt_ms(lat_m['median_ms'])} | {q} | {r['gflops']:.0f} | {r['weight_gbps']:.1f} | - |")
        base = [c["cells"][k] for k in BASE_ORDER if k in c["cells"]]
        tern = [c["cells"][k] for k in TERN_ORDER if k in c["cells"]]
        if base and tern:
            bestb = min(base, key=lambda r: r["latency"]["median_ms"])
            lines.append("")
            for t in tern:
                sp = bestb["latency"]["median_ms"] / t["latency"]["median_ms"]
                lines.append(f"`{t['kernel']}` vs best baseline `{bestb['kernel']}`: **{sp:.2f}x** "
                             f"({fmt_ms(t['latency']['median_ms'])} vs {fmt_ms(bestb['latency']['median_ms'])} ms)")
        lines.append("")
    return lines


def crossover_table(cross):
    if not cross:
        return ["_crossover.json missing._", ""]
    lines = []
    pts = cross["points"]
    layers = sorted(set(p["layer"] for p in pts))
    for layer in layers:
        lines.append(f"**{layer}** (IC={next(p['ic'] for p in pts if p['layer'] == layer)}, "
                     f"OC={next(p['oc'] for p in pts if p['layer'] == layer)})")
        lines.append("")
        batches = sorted(set(p["batch"] for p in pts if p["layer"] == layer))
        header = "| collapse ratio | " + " | ".join(f"B={b} dense / grouped (speedup)" for b in batches) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(batches) + 1))
        ratios = sorted(set(round(p["collapse_ratio"], 4) for p in pts if p["layer"] == layer))
        for r in ratios:
            row = [f"{r:.3f}"]
            for b in batches:
                m = [p for p in pts if p["layer"] == layer and p["batch"] == b and round(p["collapse_ratio"], 4) == r]
                if not m:
                    row.append("-")
                    continue
                p = m[0]
                sp = p["speedup_dense_over_grouped"]
                row.append(f"{fmt_ms(p['dense_ms'])} / {fmt_ms(p['grouped_ms'])} ({sp:.2f}x)" if sp else "-")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("| layer | batch | measured crossover ratio | analytic 9/(9+OC) | speedup at measured collapse ratio (~1.0) |")
    lines.append("|---|---|---|---|---|")
    for e in cross["crossover"]:
        mc = e["measured_crossover_collapse_ratio"]
        lines.append(f"| {e['layer']} | {e['batch']} | "
                     f"{('%.4f' % mc) if mc else 'not reached in the sweep'} | "
                     f"{e['analytic_prediction_r_star']:.4f} | {e['at_collapse_ratio_1_speedup']:.2f}x |")
    lines.append("")
    ref = cross.get("measured_collapse_reference") or []
    vgg = [r for r in ref if r["dataset"] == "cifar10" and r["family"] == "vgg11"]
    if vgg:
        lines.append("Measured collapse ratios of the committed seed-42 VGG-11 CIFAR-10 run "
                     "(the regime a deployed kernel faces):")
        lines.append("")
        lines.append("| layer | collapse ratio | zero fraction | slices |")
        lines.append("|---|---|---|---|")
        for r in vgg:
            lines.append(f"| {r['layer']} | {r['collapse_ratio']:.3f} | {r['zero_frac']:.3f} | {r['total_slices']} |")
        lines.append("")
    return lines


def main():
    oracle = load("oracle.json")
    lat = load("latency.json")
    cross = load("crossover.json")
    body = []
    body += ["### 7.1 Correctness gate", ""]
    body += oracle_table(oracle)
    body += ["### 7.2 Linear layers", ""]
    body += latency_table(lat, "matmul")
    body += ["### 7.3 3x3 convolution", ""]
    body += latency_table(lat, "conv2d")
    body += ["### 7.4 Codebook-deduplicated conv and the collapse crossover", ""]
    body += crossover_table(cross)
    with open(README) as f:
        text = f.read()
    i, j = text.find(START), text.find(END)
    if i < 0 or j < 0:
        print("markers not found in README")
        return 1
    new = text[: i + len(START)] + "\n" + "\n".join(body) + "\n" + text[j:]
    with open(README, "w") as f:
        f.write(new)
    print(f"wrote {len(body)} lines of tables into {README}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

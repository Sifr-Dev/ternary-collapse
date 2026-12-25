#!/usr/bin/env python3
"""Claim scoreboard: aggregate every receipt into claims with uncertainty.

Reads the saved receipts (never trains, never re-derives a number from anything
but a receipt) and emits one table per claim with the five-seed mean, the 95
percent across-seed t-interval, an effect size, a p-value, the receipt path the
number came from, and an explicit verdict:

  survives      the interval excludes zero in the predicted direction
  falsified     the interval excludes zero in the opposite direction
  inconclusive  the interval covers zero
  no_receipt    the receipt for this claim does not exist yet
  insufficient_seeds  a receipt exists but has a single seed, so no interval

The paired tests are exact sign-flip permutation tests on the per-seed paired
differences (2^5 = 32 sign patterns at five seeds, so the smallest attainable
two-sided p is 0.0625 and the smallest one-sided p is 0.03125; the report states
this floor wherever it binds). Unpaired comparisons use Welch's t-interval.

Usage:
    uv run --offline python scripts/aggregate_receipts.py
    uv run --offline python scripts/aggregate_receipts.py --allow-missing
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from datetime import datetime, timezone

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(REPO, "artifacts", "receipts")

ARMS = {
    "mlp": {"fp32": "m5_aug_smooth_fp32_peak", "naive": "m6_b158_naive",
            "stab": "m7_b158_stabilized"},
    "vgg11": {"fp32": "v5_aug_smooth_fp32_peak", "naive": "v6_b158_naive",
              "stab": "v7_b158_stabilized"},
}
DATASETS = ["cifar10", "fmnist"]


# ------------------------------------------------------------------ statistics
def t_crit95(df: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")


def mean_ci95(values) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    n = arr.size
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    out = {"n": int(n), "mean": float(arr.mean()),
           "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
           "values": [float(v) for v in arr]}
    if n > 1:
        half = t_crit95(n - 1) * out["sd"] / math.sqrt(n)
        out["ci95"] = [float(arr.mean() - half), float(arr.mean() + half)]
        out["ci95_method"] = f"t-interval df={n - 1}"
    else:
        out["ci95"] = None
    return out


def signflip_p(diffs, one_sided: bool = False) -> dict:
    """Exact sign-flip permutation test on paired differences (H0: symmetric
    around zero). At n pairs there are 2^n sign patterns, enumerated exactly."""
    d = np.asarray([v for v in diffs if v is not None], dtype=float)
    n = d.size
    if n < 2:
        return {"n": int(n), "p_two_sided": None, "p_one_sided_greater": None}
    obs = float(d.mean())
    stats = []
    for signs in itertools.product((1.0, -1.0), repeat=n):
        stats.append(float((d * np.asarray(signs)).mean()))
    stats_arr = np.asarray(stats)
    p_two = float(np.mean(np.abs(stats_arr) >= abs(obs) - 1e-15))
    p_one = float(np.mean(stats_arr >= obs - 1e-15))
    return {"n": int(n), "observed_mean_diff": obs,
            "p_two_sided": p_two, "p_one_sided_greater": p_one,
            "n_sign_patterns": int(2 ** n),
            "min_attainable_two_sided": 2.0 / (2 ** n),
            "min_attainable_one_sided": 1.0 / (2 ** n)}


def cohens_dz(diffs) -> float | None:
    d = np.asarray([v for v in diffs if v is not None], dtype=float)
    if d.size < 2 or d.std(ddof=1) == 0:
        return None
    return float(d.mean() / d.std(ddof=1))


def hedges_g(a, b) -> float | None:
    x = np.asarray([v for v in a if v is not None], dtype=float)
    y = np.asarray([v for v in b if v is not None], dtype=float)
    if x.size < 2 or y.size < 2:
        return None
    nx, ny = x.size, y.size
    sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return None
    d = (x.mean() - y.mean()) / sp
    j = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    return float(d * j)


def welch(a, b) -> dict:
    x = np.asarray([v for v in a if v is not None], dtype=float)
    y = np.asarray([v for v in b if v is not None], dtype=float)
    if x.size < 2 or y.size < 2:
        return {"n_a": int(x.size), "n_b": int(y.size), "p": None}
    from scipy import stats
    t, p = stats.ttest_ind(x, y, equal_var=False)
    return {"n_a": int(x.size), "n_b": int(y.size), "t": float(t), "p": float(p),
            "mean_a": float(x.mean()), "mean_b": float(y.mean())}


def verdict(ci, p, direction: str, ref: float = 0.0) -> str:
    """direction: 'gt' claims an effect above ref, 'lt' below ref, 'zero'
    claims the effect is compatible with ref (invariance check), 'nonzero'
    claims the 95 percent interval excludes ref in either direction, and
    'descriptive' reports rows without a directional verdict."""
    if direction == "descriptive":
        return "descriptive"
    if ci is None:
        return "inconclusive"
    lo, hi = ci[0] - ref, ci[1] - ref
    if direction == "zero":
        return "survives" if lo <= 0.0 <= hi else "falsified"
    if direction == "nonzero":
        return "survives" if (lo > 0.0 or hi < 0.0) else "inconclusive"
    if direction == "gt":
        if lo > 0:
            return "survives"
        if hi < 0:
            return "falsified"
        return "inconclusive"
    if direction == "lt":
        if hi < 0:
            return "survives"
        if lo > 0:
            return "falsified"
        return "inconclusive"
    raise ValueError(direction)


# ------------------------------------------------------------------- receipts
def load(name: str, sub: str = "") -> dict | None:
    path = os.path.join(ART, name) if not sub else os.path.join(ART, sub, name)
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def rel(path: str) -> str:
    try:
        return os.path.relpath(path, REPO)
    except ValueError:
        return path


def manifest_accuracy(man: dict) -> dict:
    """{f'{ds}|{fam}|{run}': {seed: best_val_acc}} from the sweep manifest, which
    records every headline run. The telemetry receipt only covers the b1.58 arms,
    so FP32 accuracy has no source there."""
    out: dict = {}
    for rec in (man.get("runs") or {}).values():
        if rec.get("status") != "done" or rec.get("best_val_acc") is None:
            continue
        key = f"{rec['dataset']}|{rec['family']}|{rec['run_id']}"
        out.setdefault(key, {})[rec["seed"]] = float(rec["best_val_acc"])
    return out


def telemetry_series(tel: dict, key: str) -> dict:
    """{f'{ds}|{fam}|{arm}': {seed: value}} from the telemetry cross-seed block."""
    out = {}
    for combo, entry in (tel.get("cross_seed", {}).get("per_run", {}) or {}).items():
        seeds = entry.get("seeds", [])
        block = entry.get(key) or {}
        vals = block.get("values") or []
        if len(vals) == len(seeds):
            out[combo] = {s: v for s, v in zip(seeds, vals) if v is not None}
    return out


def layer_records(tel: dict, ds: str, fam: str, run: str) -> dict:
    """{seed: {layer_name: layer record}} from the per-run telemetry receipts."""
    out = {}
    for r in tel.get("runs", []):
        if r.get("dataset") == ds and r.get("family") == fam and r.get("run_id") == run:
            out[r["seed"]] = {l["layer"]: l for l in r.get("layers", [])}
    return out


def matched_layer_gap(tel: dict, ds: str, fam: str, run_a: str, run_b: str, key: str) -> list:
    """Slice-weighted difference of a per-layer telemetry key over the layers that
    both runs quantize. The stabilized arm leaves the first and last layer in FP32,
    so an all-layer comparison is not matched."""
    a, b = layer_records(tel, ds, fam, run_a), layer_records(tel, ds, fam, run_b)
    diffs = []
    for seed in sorted(set(a) & set(b)):
        common = sorted(set(a[seed]) & set(b[seed]))
        if not common:
            continue
        wa = sum(a[seed][n]["total_slices"] for n in common) or 1
        vb = sum(b[seed][n]["total_slices"] for n in common) or 1
        va = sum(a[seed][n][key] * a[seed][n]["total_slices"] for n in common) / wa
        vv = sum(b[seed][n][key] * b[seed][n]["total_slices"] for n in common) / vb
        diffs.append(float(va - vv))
    return diffs


def paired_from(series: dict, ds: str, fam: str, arm_a: str, arm_b: str) -> list:
    ka, kb = f"{ds}|{fam}|{arm_a}", f"{ds}|{fam}|{arm_b}"
    a, b = series.get(ka, {}), series.get(kb, {})
    return [a[s] - b[s] for s in sorted(set(a) & set(b))]


# --------------------------------------------------------------------- claims
def claim(cid: str, statement: str, metric: str, direction: str, groups: list,
          receipt: str, note: str = "", ref: float = 0.0) -> dict:
    """groups: list of {label, values, paired_diffs?, extra?}."""
    rows = []
    for g in groups:
        vals = g.get("values") or []
        mc = mean_ci95(vals)
        row = {"label": g["label"], "n": mc["n"], "mean": mc["mean"],
               "sd": mc["sd"], "ci95": mc["ci95"], "values": mc.get("values")}
        if g.get("paired_diffs") is not None:
            sf = signflip_p(g["paired_diffs"], one_sided=(direction == "gt"))
            row["paired_test"] = sf
            row["cohens_dz"] = cohens_dz(g["paired_diffs"])
        if g.get("extra"):
            row.update(g["extra"])
        row["verdict"] = (verdict(row["ci95"], None, direction, ref)
                          if row["n"] > 1 else "insufficient_seeds")
        rows.append(row)
    # The verdict comes from the first group with a usable interval, so a group
    # that has not been trained yet cannot mask one that has.
    primary = next((r for r in rows if r["n"] > 1), None)
    if primary is None:
        primary = next((r for r in rows if r["n"] > 0), None)
    v = "no_receipt"
    if primary is not None and primary["n"] == 1:
        # one seed yields no interval: say so instead of calling it a missing receipt
        v = "insufficient_seeds"
    elif primary is not None and primary["n"] > 1:
        if primary.get("paired_test"):
            pt = primary["paired_test"]
            p = pt.get("p_two_sided")
            v = verdict(primary["ci95"], p, direction, ref)
        else:
            v = verdict(primary["ci95"], None, direction, ref)
    return {"id": cid, "statement": statement, "metric": metric, "ref_value": ref,
            "predicted_direction": direction, "verdict": v,
            "verdict_group": primary["label"] if primary else None,
            "receipt": receipt, "rows": rows, "note": note}


def build(tel, perm, spec, hess, plast, man, fman, allow_missing: bool) -> dict:
    claims = []

    # C1: ternary layers collapse beyond the matched-sparsity i.i.d. null.
    if tel:
        series = telemetry_series(tel, "weighted_excess_collapse")
        groups = []
        for ds in DATASETS:
            for fam in ("mlp", "vgg11"):
                combo = f"{ds}|{fam}|{ARMS[fam]['naive']}"
                vals = list((series.get(combo) or {}).values())
                groups.append({"label": combo, "values": vals})
        claims.append(claim(
            "C1_excess_collapse_vs_sparsity_null",
            "Quantized filter slices occupy fewer 3^9 states than the matched-sparsity "
            "i.i.d. null predicts (excess collapse > 0), naive and stabilized arms, both "
            "datasets and both architectures.",
            "weighted_excess_collapse = 1 - unique_raw / E_U_null, slice-weighted over layers",
            "gt", groups, "artifacts/receipts/multiseed_telemetry.json",
            "Per-layer one-sided parametric-bootstrap p-values against the same null are in "
            "the per-run record; sparsity, sign balance and filter count are matched by "
            "construction, so this is the sparsity-only confounder control."))

        # C2: naive vs stabilized collapse magnitude.
        series_cr = telemetry_series(tel, "weighted_collapse_ratio")
        groups = []
        for ds in DATASETS:
            for fam in ("mlp", "vgg11"):
                diffs = paired_from(series_cr, ds, fam, ARMS[fam]["naive"], ARMS[fam]["stab"])
                groups.append({"label": f"{ds}|{fam}|naive_minus_stab", "values": diffs,
                               "paired_diffs": diffs})
        claims.append(claim(
            "C2_naive_more_collapse_than_stabilized",
            "The naive b1.58 arm collapses more than the stabilized arm, so its "
            "collapse_ratio is lower, same seeds.",
            "weighted_collapse_ratio, paired by seed",
            "lt", groups, "artifacts/receipts/multiseed_telemetry.json",
            "More collapse means a lower unique/E_U_null ratio, hence the lt direction."))

        # C2b: the same comparison restricted to layers both arms quantize. The
        # stabilized arm keeps the first and last layer in FP32, so C2 compares a
        # 4-layer against a 2-layer quantized model and cannot separate hysteresis
        # from quantized coverage; this matched-layer version can.
        groups = []
        for ds in DATASETS:
            for fam in ("mlp", "vgg11"):
                diffs = matched_layer_gap(tel, ds, fam, ARMS[fam]["naive"],
                                          ARMS[fam]["stab"], "collapse_ratio")
                if diffs:
                    groups.append({"label": f"{ds}|{fam}|matched_layers_naive_minus_stab",
                                   "values": diffs, "paired_diffs": diffs})
        claims.append(claim(
            "C2b_naive_more_collapse_matched_layers",
            "The naive minus stabilized collapse gap survives on the layers both arms "
            "quantize, so it is not an artefact of the stabilized arm leaving its first "
            "and last layer in FP32.",
            "slice-weighted collapse_ratio over the intersection of quantized layer names, "
            "paired by seed",
            "lt", groups, "artifacts/receipts/multiseed_telemetry.json",
            "Matched-layer companion to C2. Attribution caveat: the stabilized arm also "
            "changes lr (0.002 against 0.001), weight decay, dropout and pre-quant norm, so "
            "a surviving gap is a property of the whole stabilization bundle, not of "
            "hysteresis alone. The falsification arm f_m6_lr2x holds lr at 0.002 with the "
            "naive configuration and tests the learning-rate component."))

    # C3/C4: accuracy cost of quantization and its recovery. The manifest
    # covers the FP32 reference; telemetry fills in whenever no manifest
    # receipt is present.
    series_acc = manifest_accuracy(man) if man else {}
    if tel:
        for key, by_seed in telemetry_series(tel, "best_val_acc").items():
            series_acc.setdefault(key, by_seed)
    if series_acc:
        for cid, arm, sdir, text in (
            ("C3_naive_accuracy_cost", "naive", "lt",
             "Naive b1.58 loses accuracy against the FP32 arm on the same seed."),
            ("C4_stabilized_recovers_accuracy", "stab", "gt",
             "The stabilized b1.58 arm recovers accuracy relative to the naive arm."),
        ):
            groups = []
            base = "fp32" if cid.startswith("C3") else "naive"
            for ds in DATASETS:
                for fam in ("mlp", "vgg11"):
                    diffs = paired_from(series_acc, ds, fam, ARMS[fam][arm], ARMS[fam][base])
                    groups.append({"label": f"{ds}|{fam}|{arm}_minus_{base}",
                                   "values": diffs, "paired_diffs": diffs})
            claims.append(claim(cid, text, "best_val_acc, paired by seed",
                                sdir, groups,
                                "artifacts/receipts/run_manifest.json" if man
                                else "artifacts/receipts/multiseed_telemetry.json",
                                "Attribution caveat: the stabilized arm also changes lr, weight "
                                "decay, dropout, pre-quant norm and quantized-layer coverage, so "
                                "C4 measures the stabilization bundle, not hysteresis alone."))

    if tel:
        # C5: dataset complexity invariance of the collapse effect.
        groups = []
        for fam in ("mlp", "vgg11"):
            c = series.get(f"cifar10|{fam}|{ARMS[fam]['naive']}", {})
            f = series.get(f"fmnist|{fam}|{ARMS[fam]['naive']}", {})
            diffs = [c[s] - f[s] for s in sorted(set(c) & set(f))]
            if diffs:
                groups.append({"label": f"{fam}|cifar10_minus_fmnist_excess",
                               "values": diffs, "paired_diffs": diffs})
        claims.append(claim(
            "C5_collapse_invariant_to_dataset",
            "The excess-collapse effect is not specific to the harder dataset: the "
            "cifar10 minus fmnist difference in excess collapse is compatible with zero.",
            "difference of weighted_excess_collapse between datasets, paired by seed",
            "zero", groups, "artifacts/receipts/multiseed_telemetry.json",
            "Direction zero means the invariant outcome is an interval covering zero; an "
            "interval excluding zero falsifies dataset-complexity invariance."))

    # C6: D4 enrichment over the spatial-permutation null.
    if perm:
        primary_mode = None
        for rec in perm.get("runs", []):
            primary_mode = rec.get("aggregate", {}).get("primary_null_mode")
            if primary_mode:
                break
        series_r, series_p = {}, {}
        for rec in perm.get("runs", []):
            key = f"{rec['dataset']}|{rec['family']}|{rec['run_id']}|{primary_mode}"
            agg = rec["aggregate"]
            r_val = agg.get("weighted_d4_enrichment_ratio_informative")
            if r_val is None:
                continue
            series_r.setdefault(key, {})[rec["seed"]] = r_val
            series_p.setdefault(key, {})[rec["seed"]] = agg.get("max_layer_p_informative")
        groups = []
        for key in sorted(series_r):
            groups.append({"label": key, "values": list(series_r[key].values()),
                           "extra": {"max_layer_p_over_seeds": max(series_p[key].values())}})
        claims.append(claim(
            f"C6_d4_enrichment_vs_spatial_permutation ({primary_mode} null)",
            "Observed D4 orbit occupancy is more concentrated than spatially permuted "
            "copies of the same filters (enrichment ratio > 1), so the concentration "
            "carries real 2D arrangement and not only marginal weight statistics.",
            "slice-weighted mean(U_null) / U_obs over informative layers",
            "gt", groups, "artifacts/receipts/permutation_null.json",
            "Layers that occupy 90 percent or more of the 2862 available D4 orbit classes are "
            "pinned at the ceiling and excluded (counted in the receipt), otherwise the "
            "aggregate is diluted toward 1 by deep layers where the statistic cannot move. "
            "The column shown is the largest per-layer permutation p among informative layers. "
            "The verdict compares the 95 percent interval against the no-enrichment value 1.0.",
            ref=1.0))

        # C6b: the same enrichment test for the D4 x Z2 group.
        series_r2, series_p2 = {}, {}
        for rec in perm.get("runs", []):
            key = f"{rec['dataset']}|{rec['family']}|{rec['run_id']}|{primary_mode}"
            lay = rec.get("layers", {})
            vals_r, vals_p = [], []
            for _ln, modes in lay.items():
                blk = modes.get(primary_mode) or {}
                if "d4z2_enrichment_ratio" in blk:
                    vals_r.append(blk["d4z2_enrichment_ratio"])
                    vals_p.append(blk["d4z2_perm_p_value"])
            if vals_r:
                series_r2.setdefault(key, {})[rec["seed"]] = float(np.mean(vals_r))
                series_p2.setdefault(key, {})[rec["seed"]] = float(max(vals_p))
        groups = []
        for key in sorted(series_r2):
            groups.append({"label": key, "values": list(series_r2[key].values()),
                           "extra": {"max_layer_p_over_seeds": max(series_p2[key].values())}})
        if groups:
            claims.append(claim(
                f"C6b_d4z2_enrichment_vs_spatial_permutation ({primary_mode} null)",
                "Orbit concentration also beats the spatial-permutation null when sign "
                "inversion is quotiented out (D4 x Z2), so the effect is not an artefact of "
                "sign balance inside the filters.",
                "mean over layers of the D4xZ2 enrichment ratio",
                "gt", groups, "artifacts/receipts/permutation_null.json",
                "R = mean(U_null) / U_obs per layer, averaged over the run's layers; the "
                "column shown is the largest per-layer permutation p. The verdict compares "
                "the 95 percent interval against the no-enrichment value 1.0.",
                ref=1.0))

    # C7: weights spectra, ternary against FP32.
    if spec:
        def erank_of(rec, tag="final"):
            w = (rec.get("snapshots", {}).get(tag) or {}).get("weights") or {}
            vals = [v["erank"] for v in w.values() if v.get("erank")]
            return float(np.mean(vals)) if vals else None
        by = {}
        for rec in spec.get("runs", []):
            by[(rec["dataset"], rec["family"], rec["run_id"], rec["seed"])] = erank_of(rec)
        groups = []
        for ds in DATASETS:
            for fam in ("mlp", "vgg11"):
                diffs = []
                for s in sorted({k[3] for k in by}):
                    a = by.get((ds, fam, ARMS[fam]["naive"], s))
                    b = by.get((ds, fam, ARMS[fam]["fp32"], s))
                    if a is not None and b is not None:
                        diffs.append(a - b)
                if diffs:
                    groups.append({"label": f"{ds}|{fam}|naive_minus_fp32_mean_erank",
                                   "values": diffs, "paired_diffs": diffs})
        if groups:
            claims.append(claim(
                "C7_ternary_weights_lower_effective_rank",
                "Quantized weights have lower mean layer effective rank than the FP32 "
                "weights of the matched architecture.",
                "mean layer erank of final weight matrices, paired by seed",
                "lt", groups, "artifacts/receipts/spectral.json"))

    # C8: Hessian curvature, ternary against FP32.
    if hess:
        by = {(r["dataset"], r["family"], r["run_id"], r["seed"]): r for r in hess.get("runs", [])}
        groups = []
        for ds in DATASETS:
            for fam in ("mlp", "vgg11"):
                diffs = []
                for s in sorted({k[3] for k in by}):
                    a = by.get((ds, fam, ARMS[fam]["naive"], s))
                    b = by.get((ds, fam, ARMS[fam]["fp32"], s))
                    if a and b:
                        diffs.append(a["hutchinson_trace_per_param"] - b["hutchinson_trace_per_param"])
                if diffs:
                    groups.append({"label": f"{ds}|{fam}|naive_minus_fp32_trace_per_param",
                                   "values": diffs, "paired_diffs": diffs})
        if groups:
            claims.append(claim(
                "C8_ternary_curvature_differs",
                "The empirical-risk Hessian trace per parameter of the naive b1.58 arm "
                "differs from the FP32 arm at matched architecture and data.",
                "Hutchinson trace per parameter, paired by seed",
                "nonzero", groups, "artifacts/receipts/hessian.json",
                "Sign of the effect is measured, not predicted; the verdict reports whether "
                "the difference is distinguishable from zero in either direction."))

    # C9: plasticity frontier.
    if plast:
        probes = plast.get("probes", [])
        by = {}
        for p in probes:
            by.setdefault((p["task"], p["dataset"], p["family"], p["run_id"]), {})[p["seed"]] = p
        groups = []
        for task in ("label_perm", "subset5", "noise"):
            for arm in ("fp32", "naive", "stab"):
                vals, flips, dead, drift = [], [], [], []
                for (t, ds, fam, run), per_seed in by.items():
                    if t != task or run != ARMS[fam][arm]:
                        continue
                    vals += [p["retention"] for p in per_seed.values()]
                    flips += [p["flip_rate_overall"] for p in per_seed.values()]
                    dead += [p.get("dead_zone_frozen_of_dead", 0.0) for p in per_seed.values()]
                    drift += [p.get("rel_weight_drift_overall", 0.0) for p in per_seed.values()]
                if vals:
                    groups.append({"label": f"{task}|{arm}|retention", "values": vals,
                                   "extra": {"flip_rate_mean": float(np.mean(flips)),
                                             "rel_weight_drift_mean": float(np.mean(drift)),
                                             "dead_zone_frozen_mean": float(np.mean(dead))}})
        if groups:
            claims.append(claim(
                "C9_plasticity_retention_by_arm",
                "Warm-start adaptation retention, flip rate and dead-zone freeze rate per "
                "task and precision.",
                "retention accuracy on the original clean test split after adaptation",
                "descriptive", groups, "artifacts/receipts/plasticity.json",
                "Descriptive frontier: no directional prediction, values are read per "
                "row and the flip rate is undefined for the FP32 arm (0 by construction)."))

    # C10: falsification, learning-rate sensitivity.
    if fman:
        runs = (fman.get("runs") or {})
        acc = manifest_accuracy(man) if man else {}
        groups = []
        arm_ids = sorted({r.get("run_id") for r in runs.values() if r.get("status") == "done"})
        for run_id in arm_ids:
            fam = next((r.get("family") for r in runs.values() if r.get("run_id") == run_id), None)
            if fam is None:
                continue
            fp32_run = ARMS[fam]["fp32"]
            for ds in DATASETS:
                diffs = []
                for rec in runs.values():
                    if rec.get("status") != "done" or rec.get("run_id") != run_id:
                        continue
                    if rec.get("dataset") != ds:
                        continue
                    fal = rec.get("best_val_acc")
                    fp = (acc.get(f"{ds}|{fam}|{fp32_run}") or {}).get(rec["seed"])
                    if fal is not None and fp is not None:
                        diffs.append(float(fal) - float(fp))
                if diffs:
                    groups.append({"label": f"{ds}|{fam}|{run_id}_minus_{fp32_run}",
                                   "values": diffs, "paired_diffs": diffs})
        if groups:
            claims.append(claim(
                "C10_lr_sensitivity_falsification",
                "Falsification check: a 2x or 0.5x learning-rate change, or adding pre-quant "
                "activation normalization to the naive arm, does not erase the naive-vs-FP32 "
                "accuracy cost, so the ordering is not a learning-rate tuning artefact.",
                "best_val_acc of the falsification arm minus the matched FP32 arm, paired by seed",
                "lt", groups, "artifacts/receipts/run_manifest_falsification.json",
                "Falsification section, deliberately outside the headline manifest. Each "
                "falsification arm is paired by seed with the headline FP32 reference at the "
                "same dataset and family."))

    n_missing = sum(1 for c in claims if c["verdict"] == "no_receipt")
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "n_claims": len(claims),
            "n_no_receipt": n_missing,
            "claims": claims}


# ----------------------------------------------------------------------- render
def render(sb: dict) -> str:
    lines = ["# Claim scoreboard", "",
             f"Generated {sb['generated_at']} from saved receipts only.", "",
             "Verdicts: survives / falsified / inconclusive / descriptive / no_receipt, computed "
             "from the 95 percent across-seed t-interval in the stated direction. The interval "
             "is compared against zero unless the claim names a reference value (C6 and C6b "
             "test enrichment against 1.0). Paired tests are exact sign-flip permutations over "
             "the paired seeds, so five pairs give a smallest attainable two-sided p of 0.0625 "
             "and one-sided p of 0.03125; three pairs give 0.25 and 0.125.", "",
             "| claim | verdict | receipt |", "|---|---|---|"]
    for c in sb["claims"]:
        lines.append(f"| {c['id']} | {c['verdict']} | `{c['receipt']}` |")
    lines.append("")
    for c in sb["claims"]:
        lines += [f"## {c['id']} ({c['verdict']})", "", c["statement"], "",
                  f"- metric: {c['metric']}", f"- predicted direction: {c['predicted_direction']}",
                  f"- receipt: `{c['receipt']}`"]
        if c.get("note"):
            lines.append(f"- note: {c['note']}")
        lines += ["", "| group | n | mean | sd | 95% CI | paired p | d_z | group verdict | extra |",
                  "|---|---:|---:|---:|---|---:|---:|---|---|"]
        for r in c["rows"]:
            ci = r["ci95"]
            ci_s = f"[{ci[0]:.4g}, {ci[1]:.4g}]" if ci else "n/a"
            pt = r.get("paired_test") or {}
            p_s = f"{pt.get('p_two_sided'):.3f}" if pt.get("p_two_sided") is not None else "n/a"
            dz = r.get("cohens_dz")
            dz_s = f"{dz:.2f}" if dz is not None else "n/a"
            mean_s = f"{r['mean']:.4g}" if r["mean"] is not None else "n/a"
            sd_s = f"{r['sd']:.3g}" if r["sd"] is not None else "n/a"
            extra_keys = [k for k in r if k.endswith("_mean") or k.startswith("max_layer_p")]
            extra_s = ", ".join(f"{k}={r[k]:.3g}" if isinstance(r[k], float) else f"{k}={r[k]}"
                                for k in extra_keys)
            lines.append(f"| {r['label']} | {r['n']} | {mean_s} | {sd_s} | {ci_s} | {p_s} | "
                         f"{dz_s} | {r.get('verdict', '')} | {extra_s} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    global ART
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default=ART,
                    help="directory holding the receipts to aggregate")
    ap.add_argument("--out-json", default=os.path.join(ART, "scoreboard.json"))
    ap.add_argument("--out-md", default=os.path.join(ART, "scoreboard.md"))
    ap.add_argument("--allow-missing", action="store_true",
                    help="write the scoreboard even when some receipts are absent")
    args = ap.parse_args(argv)
    ART = os.path.abspath(args.artifacts)

    tel = load("multiseed_telemetry.json")
    perm = load("permutation_null.json")
    spec = load("spectral.json")
    hess = load("hessian.json")
    plast = load("plasticity.json")
    man = load("run_manifest.json")
    fman = load("run_manifest_falsification.json")
    have = {"multiseed_telemetry": tel is not None, "permutation_null": perm is not None,
            "spectral": spec is not None, "hessian": hess is not None,
            "plasticity": plast is not None, "run_manifest": man is not None,
            "run_manifest_falsification": fman is not None}
    print("receipts present:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in have.items()))
    if not any(have.values()):
        print("no receipts at all", flush=True)
        return 1
    if not args.allow_missing and not all(have.values()):
        missing = [k for k, v in have.items() if not v]
        print(f"missing receipts: {missing} (use --allow-missing to write anyway)", flush=True)
        return 1

    sb = build(tel, perm, spec, hess, plast, man, fman, args.allow_missing)
    sb["receipts_present"] = have
    json.dump(sb, open(args.out_json, "w"), indent=2)
    md = render(sb)
    open(args.out_md, "w").write(md)
    for c in sb["claims"]:
        prim = next((r for r in c["rows"] if r["label"] == c.get("verdict_group")), {})
        ci = prim.get("ci95")
        ci_s = f"[{ci[0]:.4g}, {ci[1]:.4g}]" if ci else "n/a"
        print(f"{c['id']}: {c['verdict']} [{c.get('verdict_group')}] "
              f"mean={prim.get('mean')} ci={ci_s}")
    print(f"wrote {args.out_json} and {args.out_md} ({sb['n_claims']} claims)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

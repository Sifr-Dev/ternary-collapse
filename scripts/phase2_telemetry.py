#!/usr/bin/env python3
"""Phase 2 ternary-collapse telemetry analysis (multi-seed).

Recomputes the exact 3^9 combinatorial filter-collapse telemetry directly from
saved checkpoints (last.pt, the final-epoch state), using the deterministic
standard quantizer that a reloaded model actually uses at inference. For every
quantized layer it reports:

  * 3^9 unique-pattern occupancy: unique_raw (count and fraction of 19683),
    D4 / D4xZ2 orbit-equivalence counts (unique_d4, unique_d4z2), and the
    orbit-reduction ratio unique_raw / unique_d4.
  * Entropy and effective support: H_emp_raw / H_emp_d4 / H_emp_d4z2 (bits),
    effective support size 2^H (perplexity) and its fraction of 19683.
  * Matched-sparsity analytical null model (telemetry.null_model):
    H_null, E_U_null, delta_H_struct = H_null - H_emp_raw, and
    collapse_ratio = unique_raw / E_U_null. The null uses the layer's own
    empirical p_pos, p_neg, p0, i.e. it is genuinely per-layer.
  * Null-model statistical tests:
      - effect sizes: excess collapse (1 - collapse_ratio), delta_H_struct,
        occupancy fraction, effective-support fraction;
      - slice-bootstrap 95% CI on unique_raw and collapse_ratio (resample the
        M observed 3^9 slice ids with replacement);
      - parametric-bootstrap one-sided p-value against the matched-sparsity
        i.i.d. null: simulate M patterns from the null per replicate and
        p = P(U_null <= U_obs) (small p = more collapse than i.i.d. null).
  * Parity check against a run's committed summary.json final_quant_summary.

Across seeds it writes per-run aggregates and cross-seed statistics: the mean
over seeds with a 95% t-interval (df = n_seeds - 1), per-layer across-seed
mean and CI, and the paired accuracy gaps between the three headline arms.

Usage (single seed set, back-compatible default):
    uv run python scripts/phase2_telemetry.py --bootstrap 1000 --param 1000

Usage (five-seed Phase 2 receipt):
    uv run python scripts/phase2_telemetry.py --roots results results/phase2_core \
        --seeds 42,137,256,512,1024 \
        --out-json artifacts/phase2/multiseed_telemetry.json \
        --out-csv artifacts/phase2/multiseed_telemetry.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from tcollapse.engine.train import build_model  # noqa: E402
from tcollapse.telemetry.dictionary import (  # noqa: E402
    N_IDS, compute_layer_metrics, decode_kernel_ids, slices_from_quantized,
)
from tcollapse.telemetry.dynamics import find_quant_layers  # noqa: E402
from tcollapse.telemetry.null_model import null_metrics  # noqa: E402
from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int  # noqa: E402

DATASETS = ["cifar10", "fmnist"]
# Headline arms: FP32 reference, naive b1.58, stabilized b1.58.
HEADLINE_RUNS = {
    "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
}
QUANT_RUNS = {
    "mlp": ["m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v6_b158_naive", "v7_b158_stabilized"],
}


def load_run(run_dir: str):
    """Load a checkpoint + config + dataset dims; return model and metadata."""
    ckpt_path = os.path.join(run_dir, "checkpoints", "last.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    parts = os.path.normpath(run_dir).split(os.sep)
    dataset_name = parts[-4]
    with open(os.path.join(REPO, "configs", "datasets", f"{dataset_name}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    model = build_model(cfg["model"], ds_cfg)
    # Pre-fix checkpoints (the committed seed-42 runs) predate the persistent
    # prev_q buffers: exactly the two per-layer buffer keys may be missing.
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad_missing = [k for k in missing
                   if not (k.endswith(".prev_q") or k.endswith("._prev_q_initialized"))]
    if bad_missing:
        raise SystemExit(f"{run_dir}: checkpoint missing unexpected keys: {bad_missing}")
    if unexpected:
        raise SystemExit(f"{run_dir}: checkpoint has unexpected keys: {unexpected}")
    model.eval()
    return model, ck, cfg, dataset_name


def null_pattern_probs(z_l: float, p_pos: float, p_neg: float) -> np.ndarray:
    """Probability of each of the 19683 3^9 patterns under the matched-sparsity
    i.i.d. null: p = z_l^n0 * p_pos^npos * p_neg^nneg for the pattern's digit
    composition."""
    ids = np.arange(N_IDS, dtype=np.int64)
    kernels = decode_kernel_ids(ids).reshape(N_IDS, 9).astype(np.int64)
    n0 = np.sum(kernels == 0, axis=1)
    npos = np.sum(kernels == 1, axis=1)
    nneg = np.sum(kernels == -1, axis=1)
    log_p = np.zeros(N_IDS, dtype=np.float64)
    for count, p_digit in ((n0, z_l), (npos, p_pos), (nneg, p_neg)):
        if p_digit > 0:
            log_p += count * np.log(p_digit)
        else:
            log_p += np.where(count == 0, 0.0, -np.inf)
    with np.errstate(over="ignore"):
        p = np.exp(log_p)
    p = np.where(np.isfinite(p), p, 0.0)
    s = p.sum()
    return p / s if s > 0 else p


def slice_bootstrap_ci(ids: np.ndarray, e_u_null: float, rng, n_boot: int):
    m = ids.shape[0]
    if m == 0:
        return None
    uniq = np.empty(n_boot, dtype=np.int64)
    for b in range(n_boot):
        sample = rng.choice(ids, size=m, replace=True)
        uniq[b] = np.unique(sample).shape[0]
    lo, hi = np.percentile(uniq, [2.5, 97.5])
    cr = uniq / max(e_u_null, 1e-9)
    cr_lo, cr_hi = np.percentile(cr, [2.5, 97.5])
    return {
        "n_boot": int(n_boot),
        "unique_raw_ci95": [int(lo), int(hi)],
        "collapse_ratio_ci95": [float(cr_lo), float(cr_hi)],
    }


def parametric_bootstrap_pvalue(m: int, probs: np.ndarray, u_obs: int, rng, n_boot: int):
    if m <= 0:
        return None
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u_null = np.empty(n_boot, dtype=np.int64)
    for b in range(n_boot):
        u = rng.random(m)
        sampled = np.searchsorted(cdf, u, side="right")
        u_null[b] = np.unique(sampled).shape[0]
    p = (int(np.sum(u_null <= u_obs)) + 1) / (n_boot + 1)
    return {
        "n_boot": int(n_boot),
        "p_value_le_obs": float(p),
        "null_U_mean": float(u_null.mean()),
        "null_U_sd": float(u_null.std(ddof=1)) if n_boot > 1 else 0.0,
        "null_U_ci95": [int(np.percentile(u_null, 2.5)), int(np.percentile(u_null, 97.5))],
    }


def flip_rates_from_metrics(run_dir: str, n_tail: int = 5) -> dict:
    """Per-layer step sign-flip rate (sfr) of the trained quantized weights: the
    last epoch's value and the mean over the last n_tail epochs, read from the
    per-epoch telemetry the trainer wrote. Empty for FP32 runs."""
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return {}
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except Exception:
        return {}
    if not rows:
        return {}
    tail = rows[-n_tail:]
    names = sorted(tail[-1].get("quant_telemetry", {}))
    out = {}
    for name in names:
        last = tail[-1]["quant_telemetry"].get(name, {}).get("sfr")
        vals = [r["quant_telemetry"][name]["sfr"] for r in tail
                if name in r.get("quant_telemetry", {}) and "sfr" in r["quant_telemetry"][name]]
        if last is None or not vals:
            continue
        out[name] = {"sfr_last": float(last), "sfr_tail_mean": float(np.mean(vals)),
                     "n_tail_epochs": len(vals)}
    return out


def analyze_run(run_dir: str, n_boot: int, n_param: int, seed_offset: int):
    model, ck, cfg, dataset_name = load_run(run_dir)
    summary_path = os.path.join(run_dir, "summary.json")
    saved = {}
    if os.path.exists(summary_path):
        saved = json.load(open(summary_path)).get("final_quant_summary", {})
    flips = flip_rates_from_metrics(run_dir)
    rng = np.random.default_rng(12345 + seed_offset)

    family = os.path.normpath(run_dir).split(os.sep)[-3]
    run_id = os.path.normpath(run_dir).split(os.sep)[-2]
    seed = int(os.path.normpath(run_dir).split(os.sep)[-1].split("_")[1])

    layers_out = []
    for name, mod in find_quant_layers(model).items():
        W = mod.weight.detach()
        gamma = compute_gamma(W, mod.scale_mode, EPS)
        q = standard_quantize_int(W, gamma, EPS).cpu().numpy()

        m = compute_layer_metrics(q)
        nm = null_metrics(m["total_slices"], m["zero_frac"], m["pos_frac"],
                          m["neg_frac"], m["unique_raw"], m["H_emp_raw"])
        ids, _flat = slices_from_quantized(q)

        occupancy_frac = m["unique_raw"] / N_IDS
        eff_support_raw = 2.0 ** m["H_emp_raw"]
        orbit_reduction = (m["unique_raw"] / m["unique_d4"]) if m["unique_d4"] else 0.0

        rec = {
            "layer": name,
            "total_slices": int(m["total_slices"]),
            "unique_raw": int(m["unique_raw"]),
            "occupancy_frac": float(occupancy_frac),
            "unique_d4": int(m["unique_d4"]),
            "unique_d4z2": int(m["unique_d4z2"]),
            "orbit_reduction_raw_over_d4": float(orbit_reduction),
            "H_emp_raw": float(m["H_emp_raw"]),
            "H_emp_d4": float(m["H_emp_d4"]),
            "H_emp_d4z2": float(m["H_emp_d4z2"]),
            "eff_support_raw_2H": float(eff_support_raw),
            "eff_support_frac": float(eff_support_raw / N_IDS),
            "zero_frac": float(m["zero_frac"]),
            "pos_frac": float(m["pos_frac"]),
            "neg_frac": float(m["neg_frac"]),
            "dead_filter_frac": float(m["all_zero_slice_frac"]),
            "top1_mass": float(m["top_motifs"][0][1] / max(m["total_slices"], 1)) if m["top_motifs"] else 0.0,
            "top10_mass": float(m["top10_mass"]),
            "H_null": float(nm["H_null"]),
            "E_U_null": float(nm["E_U_null"]),
            "delta_H_struct": float(nm["delta_H_struct"]),
            "collapse_ratio": float(nm["collapse_ratio"]),
            "excess_collapse": float(1.0 - nm["collapse_ratio"]),
        }

        sv = saved.get(name)
        if sv is not None:
            rec["parity"] = {
                "saved_unique_raw": int(sv["unique_raw"]),
                "recomputed_unique_raw": int(m["unique_raw"]),
                "unique_raw_abs_diff": int(abs(int(sv["unique_raw"]) - int(m["unique_raw"]))),
                "saved_collapse_ratio": float(sv["collapse_ratio"]),
                "collapse_ratio_abs_diff": float(abs(float(sv["collapse_ratio"]) - float(nm["collapse_ratio"]))),
            }

        if name in flips:
            rec["flip_rate_last_epoch"] = flips[name]["sfr_last"]
            rec["flip_rate_tail_mean"] = flips[name]["sfr_tail_mean"]
            rec["flip_rate_n_tail_epochs"] = int(flips[name]["n_tail_epochs"])

        probs = null_pattern_probs(m["zero_frac"], m["pos_frac"], m["neg_frac"])
        rec["slice_bootstrap"] = slice_bootstrap_ci(ids, nm["E_U_null"], rng, n_boot)
        rec["parametric_bootstrap"] = parametric_bootstrap_pvalue(
            m["total_slices"], probs, m["unique_raw"], rng, n_param)

        layers_out.append(rec)

    summary = {}
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path))

    return {
        "dataset": dataset_name,
        "family": family,
        "run_id": run_id,
        "seed": seed,
        "hysteresis": float(cfg["model"].get("hysteresis", 0.0)),
        "quant": cfg["model"].get("quant", "none"),
        "checkpoint_has_prev_q": any(k.endswith(".prev_q") for k in ck["state_dict"]),
        "git_sha_trained": ck.get("config", {}).get("git_sha", summary.get("git_sha", "")),
        "best_val_acc": summary.get("best_val_acc"),
        "final_val_acc": summary.get("final_val_acc"),
        "ece": summary.get("ece"),
        "erank": summary.get("erank"),
        "peak_vram_mb": summary.get("peak_vram_mb"),
        "train_sec": summary.get("total_train_sec"),
        "run_dir": os.path.relpath(run_dir, REPO),
        "layers": layers_out,
    }


# ---------------------------------------------------------------- statistics
def t_crit95(df: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")


def mean_ci95(values) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    n = arr.size
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None, "values": []}
    out = {"n": int(n), "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
           "values": [float(v) for v in arr]}
    if n > 1:
        half = t_crit95(n - 1) * out["sd"] / np.sqrt(n)
        out["ci95"] = [float(arr.mean() - half), float(arr.mean() + half)]
        out["ci95_method"] = f"t-interval, df={n - 1}"
    else:
        out["ci95"] = None
    return out


def paired_gap(a: dict, b: dict) -> dict:
    # a and b: {seed: value}; returns mean paired difference a - b with t CI.
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds if a[s] is not None and b[s] is not None]
    return {"seeds": seeds, "delta": mean_ci95(diffs)}


def _wmean(lys, key: str, tot: int) -> float | None:
    vals = [(l[key], l["total_slices"]) for l in lys if l.get(key) is not None]
    if not vals:
        return None
    w = sum(s for _v, s in vals)
    return float(sum(v * s for v, s in vals) / w) if w else None


def aggregate_run(rec: dict) -> dict:
    lys = rec["layers"]
    tot = sum(l["total_slices"] for l in lys) or 1
    out = {
        "n_layers": len(lys),
        "total_slices": int(sum(l["total_slices"] for l in lys)),
        "weighted_collapse_ratio": float(sum(l["collapse_ratio"] * l["total_slices"] for l in lys) / tot),
        "weighted_excess_collapse": float(sum(l["excess_collapse"] * l["total_slices"] for l in lys) / tot),
        "weighted_delta_H_struct": float(sum(l["delta_H_struct"] * l["total_slices"] for l in lys) / tot),
        "mean_occupancy_frac": float(np.mean([l["occupancy_frac"] for l in lys])),
        "mean_orbit_reduction": float(np.mean([l["orbit_reduction_raw_over_d4"] for l in lys])),
        # slice-weighted headline telemetry across the run's quantized layers
        "weighted_unique_frac": _wmean(lys, "occupancy_frac", tot),
        "weighted_H_emp_raw": _wmean(lys, "H_emp_raw", tot),
        "weighted_H_null": _wmean(lys, "H_null", tot),
        "weighted_eff_support_frac": _wmean(lys, "eff_support_frac", tot),
        "weighted_top1_mass": _wmean(lys, "top1_mass", tot),
        "weighted_top10_mass": _wmean(lys, "top10_mass", tot),
        "weighted_dead_filter_frac": _wmean(lys, "dead_filter_frac", tot),
        "weighted_unique_d4": _wmean(lys, "unique_d4", tot),
        "weighted_unique_d4z2": _wmean(lys, "unique_d4z2", tot),
        "weighted_flip_rate_last_epoch": _wmean(lys, "flip_rate_last_epoch", tot),
        "weighted_flip_rate_tail_mean": _wmean(lys, "flip_rate_tail_mean", tot),
        "min_p_value": float(min(l["parametric_bootstrap"]["p_value_le_obs"] for l in lys)),
        "max_layer_p_value": float(max(l["parametric_bootstrap"]["p_value_le_obs"] for l in lys)),
        "n_layers_p_below_0.05": int(sum(l["parametric_bootstrap"]["p_value_le_obs"] < 0.05 for l in lys)),
    }
    return out


def cross_seed(recs: list) -> dict:
    """Per (dataset, family, run) statistics across seeds, plus paired accuracy
    gaps between the three headline arms."""
    groups: dict[tuple, list] = {}
    for r in recs:
        groups.setdefault((r["dataset"], r["family"], r["run_id"]), []).append(r)

    out = {"per_run": {}, "layerwise": {}, "paired_gaps": {}}
    for (ds, fam, run), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        key = f"{ds}|{fam}|{run}"
        entry = {
            "seeds": [r["seed"] for r in rs],
            "best_val_acc": mean_ci95([r.get("best_val_acc") for r in rs]),
            "final_val_acc": mean_ci95([r.get("final_val_acc") for r in rs]),
            "ece": mean_ci95([r.get("ece") for r in rs]),
            "erank": mean_ci95([r.get("erank") for r in rs]),
            "weighted_collapse_ratio": mean_ci95([aggregate_run(r)["weighted_collapse_ratio"] for r in rs]),
            "weighted_excess_collapse": mean_ci95([aggregate_run(r)["weighted_excess_collapse"] for r in rs]),
            "weighted_delta_H_struct": mean_ci95([aggregate_run(r)["weighted_delta_H_struct"] for r in rs]),
            "mean_occupancy_frac": mean_ci95([aggregate_run(r)["mean_occupancy_frac"] for r in rs]),
            "mean_orbit_reduction": mean_ci95([aggregate_run(r)["mean_orbit_reduction"] for r in rs]),
            "unique_frac": mean_ci95([aggregate_run(r)["weighted_unique_frac"] for r in rs]),
            "H_emp_raw": mean_ci95([aggregate_run(r)["weighted_H_emp_raw"] for r in rs]),
            "H_null": mean_ci95([aggregate_run(r)["weighted_H_null"] for r in rs]),
            "eff_support_frac": mean_ci95([aggregate_run(r)["weighted_eff_support_frac"] for r in rs]),
            "top1_mass": mean_ci95([aggregate_run(r)["weighted_top1_mass"] for r in rs]),
            "top10_mass": mean_ci95([aggregate_run(r)["weighted_top10_mass"] for r in rs]),
            "dead_filter_frac": mean_ci95([aggregate_run(r)["weighted_dead_filter_frac"] for r in rs]),
            "unique_d4": mean_ci95([aggregate_run(r)["weighted_unique_d4"] for r in rs]),
            "unique_d4z2": mean_ci95([aggregate_run(r)["weighted_unique_d4z2"] for r in rs]),
            "flip_rate_last_epoch": mean_ci95([aggregate_run(r)["weighted_flip_rate_last_epoch"] for r in rs]),
            "flip_rate_tail_mean": mean_ci95([aggregate_run(r)["weighted_flip_rate_tail_mean"] for r in rs]),
            "peak_vram_mb": mean_ci95([r.get("peak_vram_mb") for r in rs]),
            "max_layer_p_value": [aggregate_run(r)["max_layer_p_value"] for r in rs],
            "layers_with_p_below_0.05": [aggregate_run(r)["n_layers_p_below_0.05"] for r in rs],
            "n_layers": aggregate_run(rs[0])["n_layers"],
        }
        if entry["weighted_excess_collapse"]["n"] > 1:
            vals = entry["weighted_excess_collapse"]["values"]
            entry["excess_collapse_t_test_vs_zero"] = {
                "t": float(np.mean(vals) / (np.std(vals, ddof=1) / np.sqrt(len(vals)))),
                "df": len(vals) - 1,
                "note": "one-sample t on per-seed slice-weighted excess collapse",
            }
        out["per_run"][key] = entry

        # layer-wise across-seed mean / CI
        layer_names = [l["layer"] for l in rs[0]["layers"]]
        lw = {}
        for lname in layer_names:
            vals_cr, vals_ura, vals_p = [], [], []
            for r in rs:
                lr = next((l for l in r["layers"] if l["layer"] == lname), None)
                if lr is None:
                    continue
                vals_cr.append(lr["collapse_ratio"])
                vals_ura.append(lr["unique_raw"] / lr["total_slices"])
                vals_p.append(lr["parametric_bootstrap"]["p_value_le_obs"])
            lw[lname] = {
                "collapse_ratio": mean_ci95(vals_cr),
                "unique_frac": mean_ci95(vals_ura),
                "p_value_le_obs_max_over_seeds": float(max(vals_p)) if vals_p else None,
            }
        out["layerwise"][key] = lw

    # Paired comparisons between arms (same dataset, family, seed).
    arms = {
        "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
        "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
    }
    for fam, runs in arms.items():
        for ds in DATASETS:
            acc = {}
            for run in runs:
                key = f"{ds}|{fam}|{run}"
                if key in out["per_run"]:
                    acc[run] = dict(zip(out["per_run"][key]["seeds"],
                                        out["per_run"][key]["best_val_acc"]["values"]))
            pairs = [(runs[1], runs[0]), (runs[2], runs[0]), (runs[2], runs[1])]
            for a, b in pairs:
                if a in acc and b in acc:
                    out["paired_gaps"][f"{ds}|{fam}|{a}_minus_{b}"] = paired_gap(acc[a], acc[b])
    return out


def discover_runs(roots, datasets, families, seeds=None) -> list:
    found: dict[tuple, str] = {}
    for root in roots:
        for ds in datasets:
            for fam in families:
                for run in HEADLINE_RUNS.get(fam, []):
                    pat = os.path.join(root, ds, fam, run, "seed_*")
                    for path in glob.glob(pat):
                        try:
                            seed = int(os.path.basename(path).split("_")[1])
                        except Exception:
                            continue
                        if seeds is not None and seed not in seeds:
                            continue
                        if not os.path.exists(os.path.join(path, "checkpoints", "last.pt")):
                            continue
                        # later roots win: the phase2_core re-run supersedes the
                        # committed seed-42 run for the same key
                        found[(ds, fam, run, seed)] = path
    return [found[k] for k in sorted(found)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--param", type=int, default=1000)
    ap.add_argument("--roots", nargs="+", default=[os.path.join(REPO, "results")],
                    help="results roots, later roots win on duplicate keys")
    ap.add_argument("--datasets", default="cifar10,fmnist")
    ap.add_argument("--families", default="mlp,vgg11")
    ap.add_argument("--seeds", default="", help="comma-separated seed filter (default: all found)")
    ap.add_argument("--out-json", default=os.path.join(REPO, "results", "phase2_telemetry.json"))
    ap.add_argument("--out-csv", default=os.path.join(REPO, "results", "phase2_telemetry.csv"))
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or None
    datasets = [s for s in args.datasets.split(",") if s.strip()]
    families = [s for s in args.families.split(",") if s.strip()]
    roots = [r if os.path.isabs(r) else os.path.join(REPO, r) for r in args.roots]

    # Only the b1.58 arms carry 3^9 telemetry.
    runs = discover_runs(roots, datasets, families, seeds)
    runs = [r for r in runs if os.path.normpath(r).split(os.sep)[-2] in
            sum(QUANT_RUNS.values(), [])]
    if not runs:
        print("no b158 runs found", file=sys.stderr)
        return 1

    print(f"analyzing {len(runs)} b158 runs (bootstrap={args.bootstrap}, param={args.param})")
    all_runs = []
    for i, run_dir in enumerate(runs):
        print(f"  [{i+1}/{len(runs)}] {os.path.relpath(run_dir, REPO)}", flush=True)
        rec = analyze_run(run_dir, args.bootstrap, args.param, seed_offset=i)
        all_runs.append(rec)
        for lyr in rec["layers"]:
            print(f"      {lyr['layer']}: unique_raw={lyr['unique_raw']} "
                  f"collapse_ratio={lyr['collapse_ratio']:.4f} "
                  f"p={lyr['parametric_bootstrap']['p_value_le_obs']:.4f}", flush=True)

    for rec in all_runs:
        rec["aggregate"] = aggregate_run(rec)

    cs = cross_seed(all_runs)
    seeds_present = sorted({r["seed"] for r in all_runs})

    receipt = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "source": "recomputed from saved checkpoints (last.pt, final epoch)",
            "quantizer": "standard (deterministic) quantizer, the inference path of a reloaded model",
            "null_model": "matched-sparsity i.i.d. per layer (telemetry.null_model); p_pos, p_neg, p0 from the layer's own empirical weights",
            "pattern_space": N_IDS,
            "slice_bootstrap": f"{args.bootstrap} replicates, 95% percentile CI",
            "parametric_bootstrap": f"{args.param} replicates, one-sided p = P(U_null <= U_obs)",
            "across_seed_ci": "95% t-interval on the across-seed mean, df = n_seeds - 1",
            "roots": [os.path.relpath(r, REPO) for r in roots],
            "seeds_present": seeds_present,
            "n_runs": len(all_runs),
        },
        "reproducibility_note": (
            "The committed seed-42 checkpoints predate the prev_q persistence fix; their stabilized "
            "telemetry was recorded during training from a non-persistent hysteresis buffer. All "
            "five seeds in this receipt are freshly trained with the persistent buffers, so a reload "
            "reproduces the training-time quantization exactly. The committed single-seed receipt is "
            "kept unchanged at results/phase2_telemetry.json as provenance."
        ),
        "runs": all_runs,
        "cross_seed": cs,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"wrote {args.out_json}")

    rows = []
    for rec in all_runs:
        for l in rec["layers"]:
            rows.append({
                "dataset": rec["dataset"], "family": rec["family"], "run_id": rec["run_id"],
                "seed": rec["seed"], "hysteresis": rec["hysteresis"], "layer": l["layer"],
                "total_slices": l["total_slices"], "unique_raw": l["unique_raw"],
                "occupancy_frac": round(l["occupancy_frac"], 6),
                "unique_d4": l["unique_d4"], "unique_d4z2": l["unique_d4z2"],
                "orbit_reduction": round(l["orbit_reduction_raw_over_d4"], 4),
                "H_emp_raw": round(l["H_emp_raw"], 4), "H_null": round(l["H_null"], 4),
                "E_U_null": round(l["E_U_null"], 2),
                "delta_H_struct": round(l["delta_H_struct"], 4),
                "collapse_ratio": round(l["collapse_ratio"], 6),
                "excess_collapse": round(l["excess_collapse"], 6),
                "eff_support_frac": round(l["eff_support_frac"], 6),
                "top1_mass": round(l["top1_mass"], 6),
                "dead_filter_frac": round(l["dead_filter_frac"], 6),
                "flip_rate_last_epoch": (round(l["flip_rate_last_epoch"], 8)
                                         if "flip_rate_last_epoch" in l else ""),
                "p_value_le_obs": round(l["parametric_bootstrap"]["p_value_le_obs"], 6),
                "cr_ci95_lo": round(l["slice_bootstrap"]["collapse_ratio_ci95"][0], 6),
                "cr_ci95_hi": round(l["slice_bootstrap"]["collapse_ratio_ci95"][1], 6),
                "parity_unique_raw_diff": l.get("parity", {}).get("unique_raw_abs_diff", ""),
            })
    import csv
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out_csv} ({len(rows)} layer rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

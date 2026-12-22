#!/usr/bin/env python3
"""Phase 2 ternary-collapse telemetry analysis.

Recomputes the exact 3^9 combinatorial filter-collapse telemetry directly from
the saved checkpoints (last.pt, the final-epoch state the committed
final_quant_summary reflects), using the deterministic standard quantizer that
a reloaded model actually uses at inference. For every quantized layer it
reports:

  * 3^9 unique-pattern occupancy: unique_raw (count and fraction of 19683),
    D4 / D4xZ2 orbit-equivalence counts (unique_d4, unique_d4z2), and the
    orbit-reduction ratio unique_raw / unique_d4.
  * Entropy and effective support: H_emp_raw / H_emp_d4 / H_emp_d4z2 (bits),
    effective support size 2^H (perplexity) and its fraction of 19683.
  * Matched-sparsity analytical null model (telemetry.null_model):
    H_null, E_U_null, delta_H_struct = H_null - H_emp_raw, and
    collapse_ratio = unique_raw / E_U_null.
  * Null-model statistical tests:
      - effect sizes: excess collapse (1 - collapse_ratio), delta_H_struct,
        occupancy fraction, effective-support fraction;
      - slice-bootstrap 95% CI on unique_raw and collapse_ratio (resample the
        M observed 3^9 slice ids with replacement);
      - parametric-bootstrap one-sided p-value against the matched-sparsity
        i.i.d. null: simulate M patterns from the null per replicate and
        p = P(U_null <= U_obs) (small p = more collapse than i.i.d. null).
  * Parity check against the committed summary.json final_quant_summary.

Reproducibility note (recorded in the receipt): the committed telemetry for
the STABILIZED runs (hysteresis > 0) was produced during training from the
non-persistent hysteresis prev_q buffer, which is not saved in checkpoints.
A reloaded checkpoint therefore uses the deterministic standard quantizer
(which is also what inference uses). Naive runs (hysteresis = 0) reproduce the
committed telemetry exactly; stabilized runs reproduce it to within a few
unique patterns (the hysteresis dead-zone effect). Both numbers are reported.

Only seed 42 exists in the repo; multi-seed confirmation is a GPU-training gap
tracked in PHASE2_GAP_CHECKLIST.md (this script is CPU-only and seed-agnostic:
point it at any results/<dataset>/<family>/<run>/seed_<s> directory).

Usage:
    uv run python scripts/phase2_telemetry.py
    uv run python scripts/phase2_telemetry.py --bootstrap 1000 --param 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tomllib
from datetime import datetime, timezone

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

# b158 runs to analyze: MLP m6/m7 and VGG v6/v7 on both datasets.
# (Python glob has no brace expansion, so enumerate the patterns.)
B158_GLOBS = [
    "results/*/mlp/m6_b158_naive/seed_*",
    "results/*/mlp/m7_b158_stabilized/seed_*",
    "results/*/vgg11/v6_b158_naive/seed_*",
    "results/*/vgg11/v7_b158_stabilized/seed_*",
]


def load_run(run_dir: str):
    """Load a checkpoint + config + dataset dims; return model and metadata."""
    ckpt_path = os.path.join(run_dir, "checkpoints", "last.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    # run path layout: results/<dataset>/<family>/<run>/seed_<s>
    parts = os.path.normpath(run_dir).split(os.sep)
    dataset_name = parts[-4]
    with open(os.path.join(REPO, "configs", "datasets", f"{dataset_name}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    model = build_model(cfg["model"], ds_cfg)
    # Pre-fix checkpoints (the committed seed-42 runs) predate the persistent
    # prev_q buffers: exactly the two per-layer buffer keys may be missing.
    # Everything else must match exactly. When prev_q is absent the layer
    # falls back to the deterministic standard quantizer (the documented
    # parity path); post-fix checkpoints carry prev_q and reload reproduces
    # the training-time quantized filters bit-for-bit.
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
    composition (n0 zeros, npos +1, nneg -1)."""
    ids = np.arange(N_IDS, dtype=np.int64)
    kernels = decode_kernel_ids(ids).reshape(N_IDS, 9).astype(np.int64)
    n0 = np.sum(kernels == 0, axis=1)
    npos = np.sum(kernels == 1, axis=1)
    nneg = np.sum(kernels == -1, axis=1)
    # Per-digit log-probability with the 0*log(0)=0 convention applied per
    # term (a digit count of 0 contributes log(1)=0; a nonzero count of a
    # zero-probability digit contributes -inf, i.e. pattern probability 0).
    log_p = np.zeros(N_IDS, dtype=np.float64)
    for count, p_digit in ((n0, z_l), (npos, p_pos), (nneg, p_neg)):
        if p_digit > 0:
            log_p += count * np.log(p_digit)
        else:
            log_p += np.where(count == 0, 0.0, -np.inf)
    with np.errstate(over="ignore"):
        p = np.exp(log_p)  # exp(-inf) = 0
    p = np.where(np.isfinite(p), p, 0.0)
    s = p.sum()
    return p / s if s > 0 else p


def slice_bootstrap_ci(ids: np.ndarray, e_u_null: float, rng, n_boot: int):
    """95% percentile CI on unique_raw and collapse_ratio by resampling the M
    observed slice ids with replacement."""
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
    """One-sided parametric-bootstrap p-value against the matched-sparsity i.i.d.
    null: simulate M patterns from the null, count uniques U_null, and report
    p = P(U_null <= U_obs) (+1 smoothing). Small p = more collapse than i.i.d."""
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


def analyze_run(run_dir: str, n_boot: int, n_param: int, seed_offset: int):
    model, ck, cfg, dataset_name = load_run(run_dir)
    summary_path = os.path.join(run_dir, "summary.json")
    saved = {}
    if os.path.exists(summary_path):
        saved = json.load(open(summary_path)).get("final_quant_summary", {})
    rng = np.random.default_rng(12345 + seed_offset)

    family = os.path.normpath(run_dir).split(os.sep)[-3]
    run_id = os.path.normpath(run_dir).split(os.sep)[-2]
    seed = int(os.path.normpath(run_dir).split(os.sep)[-1].split("_")[1])

    layers_out = []
    for name, mod in find_quant_layers(model).items():
        # Deterministic standard quantizer (what a reloaded model uses).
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
        excess_collapse = 1.0 - nm["collapse_ratio"]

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
            "all_zero_slice_frac": float(m["all_zero_slice_frac"]),
            "H_null": float(nm["H_null"]),
            "E_U_null": float(nm["E_U_null"]),
            "delta_H_struct": float(nm["delta_H_struct"]),
            "collapse_ratio": float(nm["collapse_ratio"]),
            "excess_collapse": float(excess_collapse),
        }

        # Parity against the committed summary.json telemetry.
        sv = saved.get(name)
        if sv is not None:
            rec["parity"] = {
                "saved_unique_raw": int(sv["unique_raw"]),
                "recomputed_unique_raw": int(m["unique_raw"]),
                "unique_raw_abs_diff": int(abs(int(sv["unique_raw"]) - int(m["unique_raw"]))),
                "saved_collapse_ratio": float(sv["collapse_ratio"]),
                "collapse_ratio_abs_diff": float(abs(float(sv["collapse_ratio"]) - float(nm["collapse_ratio"]))),
            }

        # Null-model statistical tests.
        probs = null_pattern_probs(m["zero_frac"], m["pos_frac"], m["neg_frac"])
        rec["slice_bootstrap"] = slice_bootstrap_ci(ids, nm["E_U_null"], rng, n_boot)
        rec["parametric_bootstrap"] = parametric_bootstrap_pvalue(
            m["total_slices"], probs, m["unique_raw"], rng, n_param)

        layers_out.append(rec)

    return {
        "dataset": dataset_name,
        "family": family,
        "run_id": run_id,
        "seed": seed,
        "hysteresis": float(cfg["model"].get("hysteresis", 0.0)),
        "quant": cfg["model"].get("quant", "none"),
        "git_sha_trained": ck.get("config", {}).get("git_sha", saved.get("git_sha", "")),
        # False for the committed seed-42 checkpoints (pre-fix): telemetry
        # below then uses the standard quantizer on reload. True once runs
        # are trained with the persistent prev_q buffers: reload is
        # bit-for-bit the training-time quantization.
        "checkpoint_has_prev_q": any(k.endswith(".prev_q") for k in ck["state_dict"]),
        "layers": layers_out,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bootstrap", type=int, default=1000, help="slice-bootstrap replicates")
    ap.add_argument("--param", type=int, default=1000, help="parametric-bootstrap replicates")
    ap.add_argument("--out-json", default=os.path.join(REPO, "results", "phase2_telemetry.json"))
    ap.add_argument("--out-csv", default=os.path.join(REPO, "results", "phase2_telemetry.csv"))
    args = ap.parse_args(argv)

    runs = set()
    for pat in B158_GLOBS:
        runs.update(glob.glob(os.path.join(REPO, pat)))
    runs = sorted(runs)
    if not runs:
        print("no b158 runs found under results/", file=sys.stderr)
        return 1

    print(f"analyzing {len(runs)} b158 runs (bootstrap={args.bootstrap}, param={args.param})")
    all_runs = []
    for i, run_dir in enumerate(runs):
        print(f"  [{i+1}/{len(runs)}] {os.path.relpath(run_dir, REPO)}")
        rec = analyze_run(run_dir, args.bootstrap, args.param, seed_offset=i)
        all_runs.append(rec)
        # Parity summary line.
        for lyr in rec["layers"]:
            p = lyr.get("parity")
            if p:
                tag = "EXACT" if p["unique_raw_abs_diff"] == 0 else f"diff={p['unique_raw_abs_diff']}"
                print(f"      {lyr['layer']}: unique_raw={lyr['unique_raw']} "
                      f"collapse_ratio={lyr['collapse_ratio']:.4f} "
                      f"p={lyr['parametric_bootstrap']['p_value_le_obs']:.4f} parity={tag}")

    # Aggregate across layers per run (slice-weighted mean of collapse metrics).
    for rec in all_runs:
        lys = rec["layers"]
        tot = sum(l["total_slices"] for l in lys) or 1
        rec["aggregate"] = {
            "n_layers": len(lys),
            "total_slices": int(sum(l["total_slices"] for l in lys)),
            "weighted_collapse_ratio": float(sum(l["collapse_ratio"] * l["total_slices"] for l in lys) / tot),
            "weighted_excess_collapse": float(sum(l["excess_collapse"] * l["total_slices"] for l in lys) / tot),
            "weighted_delta_H_struct": float(sum(l["delta_H_struct"] * l["total_slices"] for l in lys) / tot),
            "mean_occupancy_frac": float(np.mean([l["occupancy_frac"] for l in lys])),
            "min_p_value": float(min(l["parametric_bootstrap"]["p_value_le_obs"] for l in lys)),
        }

    # Cross-architecture / cross-dataset aggregation (seed 42 only).
    arch = {}
    for rec in all_runs:
        key = (rec["family"], rec["dataset"])
        arch.setdefault(key, []).append(rec["aggregate"]["weighted_collapse_ratio"])
    cross = {f"{f}|{d}": {"runs": len(v), "mean_weighted_collapse_ratio": float(np.mean(v))}
             for (f, d), v in sorted(arch.items())}

    receipt = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "source": "recomputed from saved checkpoints (last.pt, final epoch)",
            "quantizer": "standard (deterministic) quantizer, the inference path of a reloaded model",
            "null_model": "matched-sparsity i.i.d. (telemetry.null_model)",
            "pattern_space": N_IDS,
            "slice_bootstrap": f"{args.bootstrap} replicates, 95% percentile CI",
            "parametric_bootstrap": f"{args.param} replicates, one-sided p = P(U_null <= U_obs)",
            "seeds_present": sorted({r["seed"] for r in all_runs}),
            "seed_gap": "only seed 42 exists; multi-seed confirmation is a GPU-training gap (PHASE2_GAP_CHECKLIST.md)",
        },
        "reproducibility_note": (
            "Naive runs (hysteresis=0) reproduce the committed summary.json telemetry exactly. "
            "Stabilized runs (hysteresis>0) were committed from the non-persistent training-time "
            "hysteresis prev_q buffer; a reloaded checkpoint uses the deterministic standard "
            "quantizer, so recomputed unique_raw differs from the committed value by a few patterns "
            "(the dead-zone effect). Both are reported per layer under 'parity'."
        ),
        "runs": all_runs,
        "cross_architecture_dataset": cross,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"wrote {args.out_json}")

    # Flat CSV for figures/tables.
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

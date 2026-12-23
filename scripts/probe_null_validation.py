#!/usr/bin/env python3
"""Ground-truth validation of the spatial-permutation null (Phase 2).

The permutation null is the probe that decides whether observed D4 orbit
concentration reflects real 2D geometry or only marginal weight statistics, so
its estimator is validated on synthetic layers where the truth is known.

Three synthetic layers, each with M filters of nine ternary values:

  S1 iid            every entry i.i.d. with the layer's (p0, p_pos, p_neg).
                    No spatial structure and no composition structure.
  S2 composition    per-filter composition (n0, npos, nneg) drawn from an
                    overdispersed (two-regime) distribution, and conditional on
                    the composition the arrangement is uniform. This is the
                    hard null: the per-filter multiset distribution is
                    arbitrary, only the spatial arrangement is uninformative.
  S3 geometry       filters drawn from a small set of oriented 3x3 motifs
                    (edges, diagonals, centre-surround, corners) with per-entry
                    value noise. Real 2D arrangement structure, few D4 orbits.

For each synthetic layer we run the two null modes of
scripts/probe_permutation_null.py and report the one-sided p-value and the
enrichment ratio R = mean(U_null) / U_obs.

What the estimator must show:
  * size      on S1 and S2 the p-value is roughly uniform, so a small p is not
              produced by construction (rate of p < 0.05 close to nominal);
  * power     on S3 a small p, i.e. the null detects genuine arrangement
              structure;
  * the mode that is calibrated on S2 and powered on S3 is the primary
              estimator, because S2 (per-filter composition matched, arranged
              uniformly) is the null hypothesis "no 2D geometry".

Usage:
    uv run --offline python scripts/probe_null_validation.py --reps 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from tcollapse.telemetry.dictionary import D4Z2_LUT, D4_LUT, encode_flat9  # noqa: E402

def _motif_bank() -> np.ndarray:
    # vertical edge, horizontal edge, diagonal, centre dot, corners, centre surround
    return np.array([
        [1, 0, -1, 1, 0, -1, 1, 0, -1],
        [1, 1, 1, 0, 0, 0, -1, -1, -1],
        [1, 1, 0, 1, 0, -1, 0, -1, -1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 1, 0, 1],
        [0, 1, 0, 1, -1, 1, 0, 1, 0],
    ], dtype=np.int8)


def synth_iid(m: int, p0: float, pp: float, pn: float, rng) -> np.ndarray:
    probs = np.array([p0, pp, pn], dtype=np.float64)
    probs = probs / probs.sum()
    vals = rng.choice(np.array([0, 1, -1], dtype=np.int8), size=(m, 9), p=probs)
    return vals


def synth_composition(m: int, p0: float, pp: float, pn: float, rng) -> np.ndarray:
    """Overdispersed per-filter composition, uniform arrangement given it."""
    probs = np.array([p0, pp, pn], dtype=np.float64)
    probs = probs / probs.sum()
    temp = rng.choice([0.35, 1.0, 2.2], size=m, p=[0.4, 0.4, 0.2])
    out = np.empty((m, 9), dtype=np.int8)
    digits = np.array([0, 1, -1], dtype=np.int8)
    for i in range(m):
        p = probs ** temp[i]
        p = p / p.sum()
        out[i] = rng.choice(digits, size=9, p=p)
    return out


def synth_geometry(m: int, noise: float, rng) -> np.ndarray:
    bank = _motif_bank()
    pick = rng.integers(0, bank.shape[0], size=m)
    out = bank[pick].copy()
    flip = rng.random((m, 9)) < noise
    alt = rng.choice(np.array([0, 1, -1], dtype=np.int8), size=(m, 9))
    out[flip] = alt[flip]
    return out


def orbit_ids(flat: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[encode_flat9(flat)]


def null_stats(flat: np.ndarray, n_perm: int, mode: str, rng) -> dict:
    obs = orbit_ids(flat, D4_LUT)
    u_obs = int(np.unique(obs).size)
    uraw_obs = int(np.unique(encode_flat9(flat)).size)
    null = np.empty(n_perm, dtype=np.int64)
    null_raw = np.empty(n_perm, dtype=np.int64)
    m = flat.shape[0]
    for b in range(n_perm):
        if mode == "layer":
            x = flat[:, rng.permutation(9)]
        else:
            pf = np.argsort(rng.random((m, 9)), axis=1)
            x = np.take_along_axis(flat, pf, axis=1)
        null[b] = np.unique(orbit_ids(x, D4_LUT)).size
        null_raw[b] = int(np.unique(encode_flat9(x)).size)
    p = (int((null <= u_obs).sum()) + 1) / (n_perm + 1)
    p_raw = (int((null_raw <= uraw_obs).sum()) + 1) / (n_perm + 1)
    return {"u_obs": u_obs, "u_null_mean": float(null.mean()),
            "p_value": float(p), "enrichment": float(null.mean() / max(u_obs, 1)),
            "uraw_obs": uraw_obs, "uraw_null_mean": float(null_raw.mean()),
            "p_value_raw": float(p_raw),
            "enrichment_raw": float(null_raw.mean() / max(uraw_obs, 1))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--permutations", type=int, default=400)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--p0", type=float, default=0.60)
    ap.add_argument("--p-pos", dest="p_pos", type=float, default=0.20)
    ap.add_argument("--p-neg", dest="p_neg", type=float, default=0.20)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--out", default="artifacts/phase2/null_validation.json")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(4242)
    makers = {
        "S1_iid": lambda r: synth_iid(args.m, args.p0, args.p_pos, args.p_neg, r),
        "S2_composition": lambda r: synth_composition(args.m, args.p0, args.p_pos, args.p_neg, r),
        "S3_geometry": lambda r: synth_geometry(args.m, args.noise, r),
    }
    out = {"generated_at": datetime.now(timezone.utc).isoformat(),
           "probe": "ground-truth size/power validation of the spatial-permutation null",
           "design": {
               "m_filters": args.m, "reps": args.reps, "permutations": args.permutations,
               "p0": args.p0, "p_pos": args.p_pos, "p_neg": args.p_neg,
               "geometry_noise": args.noise,
               "scenarios": {
                   "S1_iid": "entries i.i.d., no arrangement or composition structure",
                   "S2_composition": "per-filter composition overdispersed, arrangement uniform given it "
                                     "(the hard null that the filter-permutation mode reproduces)",
                   "S3_geometry": "oriented 3x3 motif bank plus per-entry value noise",
               },
               "statistic": "number of distinct D4 orbit classes occupied",
           },
           "scenarios": {}}

    for name, make in makers.items():
        entry = {}
        for mode in ("layer", "filter"):
            ps, rs, us, nms, ps_raw, rs_raw = [], [], [], [], [], []
            for rep in range(args.reps):
                r = np.random.default_rng(1000 + rep)
                flat = make(r)
                st = null_stats(flat, args.permutations, mode, r)
                ps.append(st["p_value"])
                rs.append(st["enrichment"])
                us.append(st["u_obs"])
                nms.append(st["u_null_mean"])
                ps_raw.append(st["p_value_raw"])
                rs_raw.append(st["enrichment_raw"])
            ps_arr = np.asarray(ps)
            entry[mode] = {
                "p_values": [round(float(v), 4) for v in ps],
                "reject_rate_at_0.05": float(np.mean(ps_arr < 0.05)),
                "p_median": float(np.median(ps_arr)),
                "u_obs_mean": float(np.mean(us)),
                "u_null_mean_mean": float(np.mean(nms)),
                "enrichment_mean": float(np.mean(rs)),
                "uraw_p_values": [round(float(v), 4) for v in ps_raw],
                "uraw_reject_rate_at_0.05": float(np.mean(np.asarray(ps_raw) < 0.05)),
                "uraw_p_median": float(np.median(ps_raw)),
                "uraw_enrichment_mean": float(np.mean(rs_raw)),
            }
        out["scenarios"][name] = entry
        print(f"{name}: layer p_med={entry['layer']['p_median']:.3f} "
              f"rej={entry['layer']['reject_rate_at_0.05']:.2f} "
              f"R={entry['layer']['enrichment_mean']:.2f} | "
              f"filter p_med={entry['filter']['p_median']:.3f} "
              f"rej={entry['filter']['reject_rate_at_0.05']:.2f} "
              f"R={entry['filter']['enrichment_mean']:.2f}", flush=True)

    p = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=2)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

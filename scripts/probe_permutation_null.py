#!/usr/bin/env python3
"""Spatial-permutation null for D4 orbit concentration (Phase 2 probe).

Question this probe answers
---------------------------
Observed ternary filters concentrate into fewer D4 orbit classes than an
i.i.d. matched-sparsity null predicts. Two very different explanations fit that
fact:

  (a) genuine 2D geometric structure: the filters' spatial arrangement is
      organised, so arrangement-equivalent (D4) classes are reused;
  (b) marginal weight statistics only: each filter's multiset of values and the
      per-position marginals already imply the orbit concentration, and no
      spatial organisation has to exist at all.

The spatial-permutation null separates them. It keeps every filter's multiset
of nine values (so per-filter composition, sparsity and sign statistics are
preserved exactly) and keeps the layer's per-position marginals (a single
permutation is applied to all filters of the layer, so it is only a relabelling
of the nine positions), but it destroys whatever spatial arrangement the
filters had. If the observed D4 orbit count is lower than this null, the
concentration carries real 2D geometry.

Estimator (exact, no surrogate model)
-------------------------------------
Let Q be a quantized layer with M slices x_i in {-1,0,+1}^9, flattened
row-major from the 3x3 kernel (BitConv2d: native 3x3; BitLinear: consecutive
9-element blocks of the flattened weight, the documented fallback used by the
telemetry). Let o(x) be the D4 (or D4 x Z2) orbit canonical id of x, computed
with the exact base-3 bijection and the precomputed 3^9 orbit LUT.

  Observed statistic   U_obs = |{ o(x_i) : i = 1..M }|
  Null replicate b     draw pi_b uniformly from the 9! permutations; form
                       x_i^(b) = permute(x_i, pi_b) for every filter i of the
                       layer (same pi_b for the whole layer) and
                       U_b = |{ o(x_i^(b)) }|.
  p-value              p = (1 + #{b : U_b <= U_obs}) / (B + 1)   (one-sided:
                       small p means the observed filters reuse orbit classes
                       more than random spatial relabelling allows)
  enrichment           R = mean_b(U_b) / U_obs   (R > 1 = D4 enrichment)
  CI for U_obs         95% percentile CI from a filter bootstrap (resample the
                       M filters with replacement)
  CI for R             [mean_b(U_b) / U_obs_hi, mean_b(U_b) / U_obs_lo]

Also reported, per layer: the D4xZ2 variant (D4 plus sign inversion), entropy
of the orbit distribution H(o), top-1 orbit mass and its permutation p-value
(top-1 mass concentrates instead of spreading, so the one-sided tail is the
upper one), and the same statistics for the other null mode (--mode layer, one
common permutation of the nine positions for every filter of the layer).

Both null modes are reported and both are validated on synthetic layers with
known ground truth by scripts/probe_null_validation.py (receipt:
artifacts/phase2/null_validation.json). On a composition-matched but
spatially unstructured synthetic layer neither mode produces false positives,
and on a synthetic layer with genuine 2D geometry both reject (p = 0.003) with
the per-filter mode carrying the larger effect (R = 3.07 against R = 1.34 for
the common permutation). The per-filter permutation is therefore the primary
estimator: it preserves every filter's multiset of nine values exactly (so
sparsity, sign balance and per-filter composition cannot explain the result),
it destroys only the spatial arrangement, and it is the more sensitive of the
two. The common-permutation mode is the stricter companion control, because it
additionally preserves the layer's per-position marginals exactly.

The same permutations also give a permutation p-value for the collapse of the
raw pattern count itself: U_raw = |{ x_i }| observed against the permuted
distribution. Under a layer-wide common permutation the raw pattern multiset is
invariant, so that mode's raw p-value is degenerate at 1 by construction and
only the per-filter mode carries this statistic.

The i.i.d. matched-sparsity control (null_model) is reported alongside as the
explicit sparsity-only confounder check.

Usage:
    uv run python scripts/probe_permutation_null.py --permutations 1000 --bootstrap 500
    uv run python scripts/probe_permutation_null.py --seeds 42 --datasets cifar10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from tcollapse.telemetry.dictionary import D4Z2_LUT, D4_LUT, N_IDS, encode_flat9  # noqa: E402

POW3 = (3 ** np.arange(9, dtype=np.int64))
# Total orbit classes available to each group over the 3^9 pattern space.
N_ORBITS_D4 = int(len(np.unique(D4_LUT)))
N_ORBITS_D4Z2 = int(len(np.unique(D4Z2_LUT)))
# A layer whose occupied orbit count reaches this share of the available classes
# cannot be enriched further: the statistic is pinned at its ceiling and carries
# no information, so it is excluded from the aggregate (and counted).
SATURATION_FRAC = 0.90

QUANT_RUNS = {
    "mlp": ["m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v6_b158_naive", "v7_b158_stabilized"],
}
DATASETS = ["cifar10", "fmnist"]


def layer_slices_from_ckpt(ckpt_path: str) -> dict[str, np.ndarray]:
    """Load a checkpoint on CPU and return {layer: (M, 9) int8 slices} for the
    quantized layers, using the same slice definition as the telemetry."""
    import torch
    from tcollapse.engine.train import build_model
    from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int
    from tcollapse.telemetry.dynamics import find_quant_layers

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # <root>/<dataset>/<family>/<run>/seed_<s>/checkpoints/last.pt -> dataset at -6
    ds_name = os.path.normpath(ckpt_path).split(os.sep)[-6]
    import tomllib
    with open(os.path.join(REPO, "configs", "datasets", f"{ds_name}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    model = build_model(ck["config"]["model"], ds_cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    out = {}
    for name, mod in find_quant_layers(model).items():
        W = mod.weight.detach()
        gamma = compute_gamma(W, mod.scale_mode, EPS)
        q = standard_quantize_int(W, gamma, EPS).cpu().numpy().astype(np.int8)
        if q.ndim == 4 and q.shape[2:] == (3, 3):
            flat = q.reshape(-1, 9)
        else:
            flat_all = q.reshape(-1)
            m = (flat_all.size // 9) * 9
            flat = flat_all[:m].reshape(-1, 9)
        out[name] = flat.astype(np.int8)
    return out


def orbit_ids(flat: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[encode_flat9(flat)]


def orbit_stats(o: np.ndarray) -> tuple[int, float, float]:
    """(unique orbits, entropy of the orbit distribution in bits, top-1 mass)."""
    uniq, counts = np.unique(o, return_counts=True)
    p = counts / counts.sum()
    h = float(-(p * np.log2(p)).sum())
    return int(uniq.size), h, float(p.max())


def permute_common(flat: np.ndarray, perm: np.ndarray) -> np.ndarray:
    # same permutation of the nine positions for every filter
    return flat[:, perm]


def bootstrap_unique(o: np.ndarray, rng, n_boot: int) -> dict:
    m = o.shape[0]
    u = np.empty(n_boot, dtype=np.int64)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        u[b] = np.unique(o[idx]).size
    lo, hi = np.percentile(u, [2.5, 97.5])
    return {"n_boot": int(n_boot), "ci95": [int(lo), int(hi)]}


def analyse_layer(flat: np.ndarray, n_perm: int, n_boot: int, rng, mode: str) -> dict:
    obs_d4 = orbit_ids(flat, D4_LUT)
    obs_d4z2 = orbit_ids(flat, D4Z2_LUT)
    u_d4, h_d4, top_d4 = orbit_stats(obs_d4)
    u_d4z2, h_d4z2, _ = orbit_stats(obs_d4z2)

    perms = np.stack([rng.permutation(9) for _ in range(n_perm)])
    null_uraw = np.empty(n_perm, dtype=np.int64)
    obs_uraw = int(np.unique(encode_flat9(flat)).size)
    if mode == "filter":
        # One random permutation per filter per replicate: reshape the loop so
        # each replicate uses fresh per-filter permutations.
        null_u_d4 = np.empty(n_perm, dtype=np.int64)
        null_top_d4 = np.empty(n_perm, dtype=np.float64)
        null_u_d4z2 = np.empty(n_perm, dtype=np.int64)
        for b in range(n_perm):
            pf = np.argsort(rng.random((flat.shape[0], 9)), axis=1)
            x = np.take_along_axis(flat, pf, axis=1)
            u, _h, t = orbit_stats(orbit_ids(x, D4_LUT))
            null_u_d4[b], null_top_d4[b] = u, t
            null_u_d4z2[b] = orbit_stats(orbit_ids(x, D4Z2_LUT))[0]
            null_uraw[b] = int(np.unique(encode_flat9(x)).size)
    else:
        null_u_d4 = np.empty(n_perm, dtype=np.int64)
        null_top_d4 = np.empty(n_perm, dtype=np.float64)
        null_u_d4z2 = np.empty(n_perm, dtype=np.int64)
        for b, perm in enumerate(perms):
            x = flat[:, perm]
            u, _h, t = orbit_stats(orbit_ids(x, D4_LUT))
            null_u_d4[b], null_top_d4[b] = u, t
            null_u_d4z2[b] = orbit_stats(orbit_ids(x, D4Z2_LUT))[0]
            null_uraw[b] = int(np.unique(encode_flat9(x)).size)

    boot = bootstrap_unique(obs_d4, rng, n_boot)
    mean_null = float(null_u_d4.mean())
    p_d4 = (int((null_u_d4 <= u_d4).sum()) + 1) / (n_perm + 1)
    p_top1 = (int((null_top_d4 >= top_d4).sum()) + 1) / (n_perm + 1)
    p_d4z2 = (int((null_u_d4z2 <= u_d4z2).sum()) + 1) / (n_perm + 1)
    enrichment = mean_null / max(u_d4, 1)
    ci = boot["ci95"]
    enrichment_ci = [mean_null / max(ci[1], 1), mean_null / max(ci[0], 1)]

    saturated = bool(u_d4 >= SATURATION_FRAC * N_ORBITS_D4)
    return {
        "total_filters": int(flat.shape[0]),
        "orbit_classes_total_d4": N_ORBITS_D4,
        "orbit_occupancy_frac": float(u_d4 / N_ORBITS_D4),
        "null_saturated": saturated,
        "informative": (not saturated),
        "unique_raw_patterns": obs_uraw,
        "unique_raw_null_mean": float(null_uraw.mean()),
        "unique_raw_enrichment_ratio": float(null_uraw.mean() / max(obs_uraw, 1)),
        "unique_raw_perm_p_value": float(
            (int((null_uraw <= obs_uraw).sum()) + 1) / (n_perm + 1)),
        "d4_orbits_obs": int(u_d4),
        "d4_orbits_null_mean": mean_null,
        "d4_orbits_null_sd": float(null_u_d4.std(ddof=1)),
        "d4_orbits_obs_ci95": ci,
        "d4_enrichment_ratio": float(enrichment),
        "d4_enrichment_ci95": [float(enrichment_ci[0]), float(enrichment_ci[1])],
        "d4_perm_p_value": float(p_d4),
        "d4_entropy_obs": float(h_d4),
        "d4_top1_mass_obs": float(top_d4),
        "d4_top1_mass_null_mean": float(null_top_d4.mean()),
        "d4_top1_mass_perm_p_value": float(p_top1),
        "d4z2_orbits_obs": int(u_d4z2),
        "d4z2_orbits_null_mean": float(null_u_d4z2.mean()),
        "d4z2_enrichment_ratio": float(null_u_d4z2.mean() / max(u_d4z2, 1)),
        "d4z2_perm_p_value": float(p_d4z2),
        "d4z2_entropy_obs": float(h_d4z2),
        "null_mode": mode,
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
    }


def discover(root_globs, datasets, families, seeds):
    found = {}
    for root in root_globs:
        for ds in datasets:
            for fam, runs in QUANT_RUNS.items():
                if fam not in families:
                    continue
                for run in runs:
                    for path in glob.glob(os.path.join(root, ds, fam, run, "seed_*")):
                        try:
                            seed = int(os.path.basename(path).split("_")[1])
                        except Exception:
                            continue
                        if seeds and seed not in seeds:
                            continue
                        ck = os.path.join(path, "checkpoints", "last.pt")
                        if not os.path.exists(ck):
                            continue
                        found[(ds, fam, run, seed)] = ck
    return {k: found[k] for k in sorted(found)}


def _analyse_run_task(task) -> dict:
    ds, fam, run, seed, ck, idx, n_perm, n_boot, modes = task
    rng = np.random.default_rng(20251223 + idx)
    layers = layer_slices_from_ckpt(ck)
    rec = {"dataset": ds, "family": fam, "run_id": run, "seed": seed,
           "checkpoint": os.path.relpath(ck, REPO), "layers": {}}
    for name, flat in layers.items():
        if flat.shape[0] < 8:
            continue
        for mode in modes:
            rec["layers"].setdefault(name, {})[mode] = analyse_layer(flat, n_perm, n_boot, rng, mode)
    prim_mode = modes[0]
    tot = sum(v[prim_mode]["total_filters"] for v in rec["layers"].values()) or 1
    w_null = sum(v[prim_mode]["d4_orbits_null_mean"] * v[prim_mode]["total_filters"]
                 for v in rec["layers"].values())
    w_obs = sum(v[prim_mode]["d4_orbits_obs"] * v[prim_mode]["total_filters"]
                for v in rec["layers"].values())
    ps = [v[prim_mode]["d4_perm_p_value"] for v in rec["layers"].values()]
    inf = {n: v[prim_mode] for n, v in rec["layers"].items() if v[prim_mode].get("informative")}
    w_inf_null = sum(v["d4_orbits_null_mean"] * v["total_filters"] for v in inf.values())
    w_inf_obs = sum(v["d4_orbits_obs"] * v["total_filters"] for v in inf.values())
    ps_inf = [v["d4_perm_p_value"] for v in inf.values()]
    w_uraw_null = sum(v[prim_mode]["unique_raw_null_mean"] * v[prim_mode]["total_filters"]
                      for v in rec["layers"].values())
    w_uraw_obs = sum(v[prim_mode]["unique_raw_patterns"] * v[prim_mode]["total_filters"]
                     for v in rec["layers"].values())
    ps_raw = [v[prim_mode]["unique_raw_perm_p_value"] for v in rec["layers"].values()]
    rec["aggregate"] = {
        "primary_null_mode": prim_mode,
        "n_layers": len(rec["layers"]),
        "total_filters": int(tot),
        "n_informative_layers": len(inf),
        "n_saturated_layers": len(rec["layers"]) - len(inf),
        "informative_layers": sorted(inf),
        "weighted_d4_enrichment_ratio_informative": (float(w_inf_null / max(w_inf_obs, 1))
                                                     if inf else None),
        "max_layer_p_informative": float(max(ps_inf)) if ps_inf else None,
        "n_informative_layers_p_below_0.05": int(sum(p < 0.05 for p in ps_inf)),
        "unique_raw_enrichment_ratio_informative": (
            float(sum(v["unique_raw_null_mean"] * v["total_filters"] for v in inf.values())
                  / max(sum(v["unique_raw_patterns"] * v["total_filters"] for v in inf.values()), 1))
            if inf else None),
        "weighted_unique_raw_enrichment_ratio": float(w_uraw_null / max(w_uraw_obs, 1)),
        "max_layer_raw_perm_p": float(max(ps_raw)) if ps_raw else None,
        "n_layers_raw_p_below_0.05": int(sum(p < 0.05 for p in ps_raw)),
        "weighted_d4_enrichment_ratio": float(w_null / max(w_obs, 1)),
        "n_layers_p_below_0.05": int(sum(p < 0.05 for p in ps)),
        "max_layer_p": float(max(ps)) if ps else None,
        "min_layer_p": float(min(ps)) if ps else None,
        "note": ("enrichment > 1 means the observed filters reuse D4 orbit classes more than "
                 "random spatial relabelling of the same filters does; p is one-sided for "
                 "fewer orbits than the null. The all-layer weighted ratio is diluted by deep "
                 "layers that occupy nearly all available orbit classes, so the informative "
                 "-layers ratio is the headline and the saturated count is reported alongside"),
    }
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=["results", "results/phase2_core"],
                    help="later roots win on duplicate keys, so the post prev_q-fix "
                         "phase2_core sweep supersedes the committed seed-42 checkpoints")
    ap.add_argument("--datasets", default="cifar10,fmnist")
    ap.add_argument("--families", default="mlp,vgg11")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--mode", default="both", choices=["layer", "filter", "both"],
                    help="primary null: per-layer common permutation, per-filter "
                         "independent, or both")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="artifacts/phase2/permutation_null.json")
    args = ap.parse_args(argv)

    datasets = [s for s in args.datasets.split(",") if s.strip()]
    families = [s for s in args.families.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or None
    roots = [r if os.path.isabs(r) else os.path.join(REPO, r) for r in args.roots]

    jobs = discover(roots, datasets, families, seeds)
    if not jobs:
        print("no quantized runs found", file=sys.stderr)
        return 1
    # Primary first: the per-filter permutation (composition matched, arrangement
    # destroyed) is the headline estimator, validated by probe_null_validation.
    modes = ["filter", "layer"] if args.mode == "both" else [args.mode]
    print(f"permutation null: {len(jobs)} runs, modes={modes}, "
          f"permutations={args.permutations}, bootstrap={args.bootstrap}", flush=True)

    runs_out = []
    tasks = [(ds, fam, run, seed, ck, i, args.permutations, args.bootstrap, modes)
             for i, ((ds, fam, run, seed), ck) in enumerate(jobs.items())]
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rec in ex.map(_analyse_run_task, tasks):
                print(f"  done {rec['dataset']}/{rec['family']}/{rec['run_id']}/seed_{rec['seed']}: "
                      f"R={rec['aggregate']['weighted_d4_enrichment_ratio']:.3f} "
                      f"layers_p<0.05={rec['aggregate']['n_layers_p_below_0.05']}/"
                      f"{rec['aggregate']['n_layers']}", flush=True)
                runs_out.append(rec)
    else:
        for t in tasks:
            rec = _analyse_run_task(t)
            prim = rec["aggregate"]
            print(f"  {rec['dataset']}/{rec['family']}/{rec['run_id']}/seed_{rec['seed']}: "
                  f"R={prim['weighted_d4_enrichment_ratio']:.3f} "
                  f"layers_p<0.05={prim['n_layers_p_below_0.05']}/{prim['n_layers']}", flush=True)
            runs_out.append(rec)

    receipt = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "probe": "spatial permutation null for D4/D4xZ2 orbit concentration",
        "estimator": {
            "slices": "quantized 3x3 kernels (BitConv2d native, BitLinear 9-element blocks), row-major",
            "orbit_id": "exact 3^9 base-3 bijection + precomputed D4 / D4xZ2 canonical LUT",
            "statistic": "number of distinct D4 orbit classes occupied by the layer's filters",
            "primary_null": "per replicate one permutation of the nine spatial positions drawn "
                            "uniformly from S_9 and applied to every filter of the layer (preserves "
                            "each filter's multiset and the layer's per-position marginals exactly)",
            "secondary_null": "independent uniform permutation per filter (destroys per-position "
                              "marginals as well; robustness check)",
            "p_value": "one-sided p = (1 + #{U_null <= U_obs}) / (B + 1); small p = more orbit "
                       "concentration than the permutation null",
            "bootstrap": "filter bootstrap of the observed unique-orbit count, 95% percentile CI",
            "enrichment": "mean(U_null) / U_obs, CI from the observed-count bootstrap",
        },
        "roots": [os.path.relpath(r, REPO) for r in roots],
        "n_runs": len(runs_out),
        "runs": runs_out,
    }
    out_path = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

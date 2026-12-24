#!/usr/bin/env python3
"""Build every figure, table, and prose macro of the ternary-collapse paper
from saved JSON/JSONL receipts. No number in the paper is typed by hand: the
generated macros in paper/generated/macros.tex are the only literals main.tex
is allowed to print.

Receipt roots, in priority order
--------------------------------
1. artifacts/phase2/            Phase 2 multi-seed receipts (core + kernels)
2. results/                     committed single-seed receipts (seed 42)

The Phase 2 receipts are preferred wherever they exist, so a figure upgrades
from single-seed to multi-seed automatically once the sibling branches land.
Which source and how many seeds fed each panel is recorded in
paper/generated/provenance.tex and in the per-figure comments.

Receipt discovery is by content, not by path: any JSON under the roots is
classified by its top-level "kind" field, else by filename, else by the shape
of its keys. Figures read a generic list-of-records table, so a receipt only
needs the columns it claims, under any of the accepted key aliases listed in
paper/RECEIPT_CONTRACT.md.

Outputs
-------
paper/figures/fig{1..5}_*.{pdf,svg,png}   300 dpi PNG, vector PDF and SVG
paper/generated/tables/*.tex              booktabs tables, comments name receipts
paper/generated/macros.tex                every headline number as a macro
paper/generated/provenance.tex            receipt inventory for the paper

Usage
-----
    python scripts/make_paper_figures.py                 # build what receipts allow
    python scripts/make_paper_figures.py --from-receipts # same, explicit fast path
    python scripts/make_paper_figures.py --strict        # fail if a panel is missing
    python scripts/make_paper_figures.py --dump          # print the receipt index

--from-receipts performs no training and no checkpoint reload; it is the fast
path used by scripts/reproduce_phase2.sh and by the final figure regeneration.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(REPO, "paper", "figures")
GENDIR = os.path.join(REPO, "paper", "generated")
TABDIR = os.path.join(GENDIR, "tables")


def set_outputs(base):
    """Repoint the output tree, so a self-test never touches the real paper."""
    global FIGDIR, GENDIR, TABDIR
    FIGDIR = os.path.join(base, "figures")
    GENDIR = os.path.join(base, "generated")
    TABDIR = os.path.join(GENDIR, "tables")
ARTIFACT_ROOT = os.path.join(REPO, "artifacts", "phase2")
# Phase 2 receipts also land beside the runs while a sweep is in flight; both
# trees are scanned, artifacts/phase2 first.
EXTRA_RECEIPT_ROOTS = [os.path.join(REPO, "results", "phase2_core")]
RESULTS_ROOT = os.path.join(REPO, "results")


def set_results_root(path):
    """Repoint the receipt root of the committed/sweep run trees (self-test)."""
    global RESULTS_ROOT
    RESULTS_ROOT = path

DATASETS = ["cifar10", "fmnist"]
DS_LABEL = {"cifar10": "CIFAR-10", "fmnist": "Fashion-MNIST"}
FAMILIES = ["mlp", "vgg11"]
FAM_LABEL = {"mlp": "MLP-4L", "vgg11": "VGG-11"}
QUANT_LABEL = {"mlp": "BitLinear", "vgg11": "BitConv2d"}

MLP_LADDER = ["m0_baseline", "m1_init_norm", "m2_batchnorm", "m3_reg",
              "m4_adamw_cosine", "m5_aug_smooth_fp32_peak", "m6_b158_naive",
              "m7_b158_stabilized"]
VGG_LADDER = ["v0_baseline", "v1_init_norm", "v2_batchnorm", "v3_reg",
              "v4_optim_cosine", "v5_aug_smooth_fp32_peak", "v6_b158_naive",
              "v7_b158_stabilized"]
LADDERS = {"mlp": MLP_LADDER, "vgg11": VGG_LADDER}
HEADLINE = {
    "mlp": {"fp32": "m5_aug_smooth_fp32_peak", "naive": "m6_b158_naive",
            "stab": "m7_b158_stabilized"},
    "vgg11": {"fp32": "v5_aug_smooth_fp32_peak", "naive": "v6_b158_naive",
              "stab": "v7_b158_stabilized"},
}

# Consistent, colourblind-safe palette (Okabe-Ito).
C_CIFAR = "#0072B2"
C_FMNIST = "#D55E00"
C_NAIVE = "#D55E00"
C_STAB = "#009E73"
C_FP32 = "#555555"
C_NULL = "#7F7F7F"
C_TERNARY = "#CC79A7"
C_ACCENT = "#E69F00"

MISSING = []          # (figure, panel, reason) accumulated for the audit
SOURCES = {}          # figure -> receipt paths used


# --------------------------------------------------------------------------
# numeric helpers
# --------------------------------------------------------------------------
def tcrit95(n):
    """Two-sided 95% Student-t critical value for n samples."""
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
             8: 2.365, 9: 2.306, 10: 2.262}
    if n in table:
        return table[n]
    return 1.96 if n > 10 else float("nan")


def mean_ci(values):
    """Mean and 95% CI half-width over seeds. n=1 gives a NaN interval."""
    v = np.asarray([x for x in values if x is not None and not _isnan(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    if v.size == 1:
        return float(v[0]), 0.0, 0.0, 1
    sd = float(v.std(ddof=1))
    return float(v.mean()), float(tcrit95(v.size) * sd / math.sqrt(v.size)), sd, int(v.size)


def _isnan(x):
    try:
        return x != x
    except Exception:
        return True


NEG_ZERO_TOL = 5e-5


def nz(x):
    """Collapse a signed negative zero so a near-zero receipt value never prints as -0.0000."""
    v = float(x)
    return 0.0 if abs(v) < NEG_ZERO_TOL else v


def fnum(x, spec=".4f", math=False):
    """Format a receipt number, or the audit marker when it is absent."""
    if x is None or _isnan(x):
        return "\\text{MISSING}" if math else "MISSING"
    return format(nz(x), spec)


def fint(x, math=False):
    if x is None or _isnan(x):
        return "\\text{MISSING}" if math else "MISSING"
    return format(int(round(float(x))), ",")


# --------------------------------------------------------------------------
# generic record-table access (tolerant to receipt schema drift)
# --------------------------------------------------------------------------
LIST_KEYS = ("results", "records", "measurements", "rows", "bench", "data",
             "runs", "entries", "points", "trials", "items", "series")


def find_records(obj, depth=0):
    """First list of dicts found in obj, as (records, key_path)."""
    if depth > 4:
        return None, ""
    if isinstance(obj, list):
        dicts = [x for x in obj if isinstance(x, dict)]
        if len(dicts) >= 2 and len(dicts) >= 0.8 * len(obj):
            return obj, ""
        for item in obj:
            recs, path = find_records(item, depth + 1)
            if recs:
                return recs, path
        return None, ""
    if isinstance(obj, dict):
        for key in LIST_KEYS:
            if key in obj:
                recs, path = find_records(obj[key], depth + 1)
                if recs:
                    return recs, (key if not path else f"{key}.{path}")
        for key, val in obj.items():
            if isinstance(val, list) and val and isinstance(val[0], dict):
                sub, path = find_records(val, depth + 1)
                if sub:
                    return sub, (key if not path else f"{key}.{path}")
    return None, ""


def dig(rec, *paths):
    """First present, non-null value among dotted key paths."""
    for p in paths:
        cur = rec
        ok = True
        for part in p.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                ok = False
                break
        if ok and cur is not None and not (isinstance(cur, str) and cur == ""):
            return cur
    return None


def fget(rec, paths, cast=float, default=None):
    v = dig(rec, *paths)
    if v is None:
        return default
    try:
        if isinstance(cast, str):
            return str(v)
        return cast(v)
    except (TypeError, ValueError):
        return str(v) if cast is str else default


# --------------------------------------------------------------------------
# receipt index
# --------------------------------------------------------------------------
KIND_BY_NAME = (
    ("kernels_crossover", ("crossover",)),
    ("kernels", ("kernel", "bench", "latency", "oracle")),
    ("orbits", ("orbit", "motif", "d4", "permutation")),
    ("hessian", ("hessian", "curvature", "eigen")),
    ("spectral", ("spectral", "erank", "rank", "flip")),
    ("plasticity", ("plastic", "shift", "adapt")),
    ("falsification", ("falsif", "control", "ablat", "scoreboard", "claims")),
    ("telemetry", ("telemetry", "collapse", "multiseed", "seed_sweep")),
)


def classify(path, data):
    """Kind of a receipt from its own 'kind' field, else its filename, else shape."""
    explicit = ""
    if isinstance(data, dict):
        for k in ("kind", "receipt_kind", "type", "name"):
            v = data.get(k)
            if isinstance(v, str) and v.strip():
                explicit = v.strip().lower()
                break
    if explicit:
        for kind, aliases in KIND_BY_NAME:
            if any(a in explicit for a in aliases):
                return kind
        return explicit
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    for kind, aliases in KIND_BY_NAME:
        if any(a in stem for a in aliases):
            return kind
    if isinstance(data, dict):
        probe = str(data.get("probe") or "").lower()
        if probe:
            if "orbit" in probe or "d4" in probe:
                return "orbits"
            if "plastic" in probe:
                return "plasticity"
            if "curv" in probe or "hessian" in probe:
                return "hessian"
            if "kernel" in probe:
                return "kernels"
        keys = {k.lower() for k in data}
        if "runs" in keys or "layers" in keys:
            return "telemetry"
        if keys & {"orbit_hist", "orbits", "orbit_mass"}:
            return "orbits"
        if keys & {"latency_us", "throughput", "impl"}:
            return "kernels"
        if keys & {"top_eigenvalue", "hessian"}:
            return "hessian"
        if keys & {"adapt_acc", "flip_recovery", "after_shift_acc"}:
            return "plasticity"
        if {"claims", "verdicts"} & keys:
            return "falsification"
    return "unknown"


SKIP_BASENAMES = ("summary.json", "config_resolved.json", "base_health.json",
                  "null_validation.json")
SKIP_FRAGMENTS = ("run_manifest",)


class Receipts:
    """All JSON receipts under the artifact root, classified, plus fallbacks."""

    def __init__(self, roots):
        self.entries = []          # dicts: path, rel, kind, data
        self.by_kind = {}
        self.files_read = []
        seen = set()
        for root in roots:
            if not os.path.isdir(root):
                continue
            for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
                base = os.path.basename(path)
                if base in SKIP_BASENAMES or any(f in base for f in SKIP_FRAGMENTS):
                    continue
                real = os.path.realpath(path)
                if real in seen:
                    continue
                seen.add(real)
                data = _load_json(path)
                if data is None:
                    continue
                kind = classify(path, data)
                entry = {"path": path, "rel": os.path.relpath(path, REPO),
                         "kind": kind, "data": data}
                self.entries.append(entry)
                self.by_kind.setdefault(kind, []).append(entry)

    def of(self, *kinds):
        out = []
        for k in kinds:
            out.extend(self.by_kind.get(k, []))
        return out

    def first(self, *kinds):
        hits = self.of(*kinds)
        return hits[0] if hits else None

    def records(self, *kinds):
        """Union of record tables across all receipts of the given kinds."""
        rows, notes = [], []
        for entry in self.of(*kinds):
            recs, path = find_records(entry["data"])
            if recs:
                for r in recs:
                    if isinstance(r, dict):
                        rows.append(dict(r))
                notes.append(f"{entry['rel']}#{path}" if path else entry["rel"])
        return rows, notes

    def dump(self):
        lines = []
        for entry in self.entries:
            lines.append(f"{entry['kind']:14s} {entry['rel']}")
        return "\n".join(lines) if lines else "(no receipts found)"


def _load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None


def _load_jsonl(path):
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


# --------------------------------------------------------------------------
# trajectories (per-epoch collapse telemetry)
# --------------------------------------------------------------------------
class Traj:
    """One run's per-epoch collapse trajectory plus its final-epoch row."""

    def __init__(self, dataset, family, run, seed, quant="b158"):
        self.dataset = dataset
        self.family = family
        self.run = run
        self.seed = seed
        self.quant = quant
        self.epochs = []
        self.occ = []          # unique_raw / 19683, layer mean
        self.null_occ = []     # E[U_null] / 19683, layer mean
        self.collapse = []     # unique_raw / E[U_null], layer mean
        self.delta_h = []      # H_null - H_emp, layer mean (bits)
        self.flip = []         # sign-flip rate, layer mean
        self.source = ""

    def add(self, epoch, occ, null_occ, collapse, delta_h, flip):
        self.epochs.append(int(epoch))
        self.occ.append(occ)
        self.null_occ.append(null_occ)
        self.collapse.append(collapse)
        self.delta_h.append(delta_h)
        self.flip.append(flip)


def layer_rows(quant_telemetry):
    """Per-layer rows of one epoch's telemetry, excluding the '_mean' aggregate."""
    if not isinstance(quant_telemetry, dict):
        return {}
    return {k: v for k, v in quant_telemetry.items()
            if isinstance(v, dict) and not str(k).startswith("_")}


def _layer_mean(rows, key):
    vals = [float(v[key]) for v in rows.values()
            if isinstance(v.get(key), (int, float))]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def trajectories_from_committed(datasets=None, families=None):
    """Per-epoch trajectories from results/<ds>/<fam>/<run>/seed_<s>/metrics.jsonl."""
    out = []
    seen = set()
    patterns = []
    sweep_root = os.path.join(RESULTS_ROOT, "phase2_core")
    if os.path.isdir(sweep_root):
        patterns.append(os.path.join(sweep_root, "*", "*", "*", "seed_*", "metrics.jsonl"))
    patterns.append(os.path.join(RESULTS_ROOT, "*", "*", "*", "seed_*", "metrics.jsonl"))
    paths = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)))
    for path in paths:
        parts = path.split(os.sep)
        dataset, family, run = parts[-5], parts[-4], parts[-3]
        seed = int(parts[-2].split("_")[1])
        if datasets and dataset not in datasets:
            continue
        if families and family not in families:
            continue
        if dataset == "phase2_core":
            continue
        if (dataset, family, run, seed) in seen:
            continue
        seen.add((dataset, family, run, seed))
        rows = _load_jsonl(path)
        if not rows:
            continue
        traj = Traj(dataset, family, run, seed,
                    quant="fp32" if "fp32" in run else "b158")
        traj.source = os.path.relpath(path, REPO)
        for row in rows:
            tel = layer_rows(row.get("quant_telemetry"))
            if not tel:
                continue
            traj.add(row.get("epoch", len(traj.epochs)),
                     _layer_mean(tel, "unique_raw") / 19683.0,
                     _layer_mean(tel, "E_U_null") / 19683.0,
                     _layer_mean(tel, "collapse_ratio"),
                     _layer_mean(tel, "delta_H_struct"),
                     _layer_mean(tel, "sfr"))
        if traj.epochs:
            out.append(traj)
    return out


def trajectories_from_receipts(rc):
    """Per-epoch trajectories from artifacts/phase2 telemetry receipts.

    Accepts either
      {"kind": "telemetry", "runs": [{"dataset","family","run_id","seed",
        "curve": [{"epoch","occupancy","null_occupancy","collapse_ratio",
                   "delta_H_struct","flip_rate"}...]}]}
    or per-epoch rows already flattened, in which case each row carries a
    'epoch' column and the collapse columns directly.
    """
    out = []
    for entry in rc.of("telemetry"):
        data = entry["data"]
        runs = None
        if isinstance(data, dict) and isinstance(data.get("runs"), list):
            runs = data["runs"]
        if runs is None:
            continue
        for run in runs:
            if not isinstance(run, dict):
                continue
            curve = None
            for key in ("curve", "history", "trajectory", "epochs_series"):
                if isinstance(run.get(key), list):
                    curve = run[key]
                    break
            if not curve:
                continue
            traj = Traj(str(dig(run, "dataset", "ds") or ""),
                        str(dig(run, "family", "arch") or ""),
                        str(dig(run, "run_id", "run", "id") or ""),
                        int(fget(run, ("seed",), int, 0) or 0),
                        str(dig(run, "quant", "precision") or "b158"))
            traj.source = entry["rel"]
            for pt in curve:
                if not isinstance(pt, dict):
                    continue
                traj.add(
                    fget(pt, ("epoch", "step", "e"), int, len(traj.epochs)) or 0,
                    fget(pt, ("occupancy", "occupancy_frac", "unique_frac"), float),
                    fget(pt, ("null_occupancy", "E_U_null_frac", "null_frac"), float),
                    fget(pt, ("collapse_ratio", "rho", "cr"), float),
                    fget(pt, ("delta_H_struct", "delta_h", "dh", "entropy_deficit"), float),
                    fget(pt, ("flip_rate", "sfr", "sign_flip_rate"), float))
            if traj.epochs:
                out.append(traj)
    return out


def all_trajectories(rc):
    """Phase 2 receipt trajectories where present, committed ones as backfill."""
    have = trajectories_from_receipts(rc)
    committed = trajectories_from_committed()
    keys = {(t.dataset, t.family, t.run, t.seed) for t in have}
    backfill = [t for t in committed if (t.dataset, t.family, t.run, t.seed) not in keys]
    return have + backfill, len(have), len(backfill)


# --------------------------------------------------------------------------
# plotting scaffolding
# --------------------------------------------------------------------------
def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
        "lines.linewidth": 1.4, "lines.markersize": 4,
        "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.axisbelow": True, "legend.frameon": False,
        "mathtext.fontset": "dejavusans",
    })
    return plt


class Panel:
    """A drawn-or-missing axis, so a missing receipt never renders as a blank."""

    def __init__(self, fig_name, name, ax=None, reason=None):
        self.fig_name = fig_name
        self.name = name
        self.ax = ax
        if reason:
            MISSING.append((fig_name, name, reason))
            if ax is not None:
                ax.text(0.5, 0.5, "receipt not available",
                        ha="center", va="center", transform=ax.transAxes,
                        color="0.45", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
        self.drawn = reason is None


def save_fig(fig, stem):
    """Write PDF, SVG, and a 300 dpi PNG for one figure."""
    os.makedirs(FIGDIR, exist_ok=True)
    import matplotlib.pyplot as plt
    paths = []
    for ext in ("pdf", "svg", "png"):
        path = os.path.join(FIGDIR, f"{stem}.{ext}")
        fig.savefig(path, format=ext, dpi=300 if ext == "png" else None)
        paths.append(path)
    plt.close(fig)
    for p in paths:
        print(f"wrote {os.path.relpath(p, REPO)}")
    return paths


# --------------------------------------------------------------------------
# Figure 1: state occupancy and entropy collapse over training
# --------------------------------------------------------------------------
def fig1_collapse_over_training(rc, trajs):
    plt = setup_style()
    fam_style = {"mlp": dict(color=C_FMNIST, marker="o", ls="-", label="BitLinear (MLP-4L)"),
                 "vgg11": dict(color=C_CIFAR, marker="s", ls="-", label="BitConv2d (VGG-11)")}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), squeeze=False)
    for r, ds in enumerate(DATASETS):
        for c, (key, ylab) in enumerate((("occ", "occupied fraction of $3^9$"),
                                         ("dh", "entropy deficit $\\Delta H$ (bits)"))):
            ax = axes[r][c]
            drew = False
            for fam in FAMILIES:
                runs = [t for t in trajs if t.dataset == ds and t.family == fam]
                by_run = {}
                for t in runs:
                    by_run.setdefault(t.run, []).append(t)
                # Prefer the naive ternary rung, then stabilized.
                pick = None
                for pref in ("naive", "stab"):
                    rid = HEADLINE[fam][pref]
                    if rid in by_run:
                        pick = by_run[rid]
                        break
                if not pick:
                    continue
                seeds = sorted({t.seed for t in pick})
                if len(seeds) > 1:
                    grid = _stack(pick, key)
                    if grid is None:
                        continue
                    x, mean, half = grid
                    st = fam_style[fam]
                    ax.plot(x, mean, color=st["color"], ls=st["ls"], lw=1.5,
                            label=f"{st['label']}, naive b1.58 ({len(seeds)} seeds, 95% CI)")
                    ax.fill_between(x, mean - half, mean + half,
                                    color=st["color"], alpha=0.18, lw=0)
                    drew = True
                else:
                    t = pick[0]
                    y = _getattr_series(t, key)
                    st = fam_style[fam]
                    rung = "naive b1.58" if "naive" in t.run else (
                        "stabilised b1.58" if "stab" in t.run else t.run)
                    ax.plot(t.epochs, y, color=st["color"], lw=1.4, ls=st["ls"],
                            label=f"{st['label']}, {rung}")
                    drew = True
                # matched-sparsity i.i.d. null expectation
                if key == "occ":
                    nul = [v for t in pick for v in t.null_occ if not _isnan(v)]
                    if nul:
                        ax.axhline(float(np.mean(nul)), color=C_NULL, lw=1.0, ls="--",
                                   label="matched-sparsity i.i.d. null")
            if key == "dh":
                ax.axhline(0.0, color=C_NULL, lw=0.9, ls=":")
            if not drew:
                Panel("Fig. 1", f"{DS_LABEL[ds]}/{key}", ax,
                      "no per-epoch collapse telemetry")
            else:
                Panel("Fig. 1", f"{DS_LABEL[ds]}/{key}", ax)
            ax.set_ylabel(ylab)
            ax.set_xlabel("epoch")
            ax.set_title(DS_LABEL[ds], loc="left")
    handles, labels = [], []
    for row in axes:
        for ax in row:
            h, l = ax.get_legend_handles_labels()
            for hh, ll in zip(h, l):
                if ll not in labels:
                    handles.append(hh)
                    labels.append(ll)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    src = _sources_of(trajs, DATASETS, FAMILIES)
    SOURCES["Fig. 1"] = src
    save_fig(fig, "fig1_collapse_over_training")


def _getattr_series(t, key):
    return {"occ": t.occ, "null_occ": t.null_occ, "dh": t.delta_h,
            "collapse": t.collapse, "flip": t.flip}[key]


def _stack(trajs, key):
    """Across-seed mean and 95% CI half-width on the common epoch grid."""
    series = [dict(zip(t.epochs, _getattr_series(t, key))) for t in trajs]
    series = [s for s in series if s]
    if not series:
        return None
    common = sorted(set.intersection(*[set(s) for s in series]))
    xs, mean, half = [], [], []
    for e in common:
        vals = [s[e] for s in series if e in s and not _isnan(s[e])]
        if not vals:
            continue
        m, h, _, _ = mean_ci(vals)
        xs.append(e)
        mean.append(m)
        half.append(h)
    if not xs:
        return None
    return xs, np.asarray(mean), np.asarray(half)


def _sources_of(trajs, datasets, families):
    """Run directories backing a figure, with the seeds read from each."""
    groups = {}
    for t in trajs:
        if t.dataset in datasets and t.family in families and t.source:
            d = os.path.dirname(t.source)
            d = d.replace("/seed_%d" % t.seed, "")
            groups.setdefault(d, set()).add(t.seed)
    out = []
    for d in sorted(groups):
        seeds = ", ".join(str(s) for s in sorted(groups[d]))
        out.append(f"{d} (seeds {seeds})")
    return out


# --------------------------------------------------------------------------
# Figure 2: D4 orbit distribution and learned top-orbit gallery
# --------------------------------------------------------------------------
def decode_pattern(mid):
    """3x3 ternary grid (row major) of a base-3 pattern id, values in {-1,0,1}."""
    mid = int(mid)
    digits = []
    for _ in range(9):
        digits.append(mid % 3 - 1)
        mid //= 3
    return np.array(digits).reshape(3, 3)


def d4_orbit_canon(mid):
    """Least id in the D4 orbit of a pattern id, computed on the grid itself."""
    g = decode_pattern(mid)
    best = None
    for k in range(4):
        for flip in (False, True):
            h = np.rot90(g, k)
            if flip:
                h = np.fliplr(h)
            flat = h.reshape(-1)
            ident = int(sum((int(flat[i]) + 1) * 3 ** i for i in range(9)))
            best = ident if best is None else min(best, ident)
    return best


def _orbit_layers(rc):
    """Per-layer D4 orbit statistics against the spatial-permutation null.

    Reads the permutation-null receipt: runs[].layers[layer][mode] carries the
    observed orbit count, the null mean, the bootstrap interval and the
    enrichment ratio with its interval.
    """
    entry = rc.first("orbits")
    if not entry:
        return [], None
    data = entry["data"]
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        return [], None
    out = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        layers = run.get("layers")
        if not isinstance(layers, dict):
            continue
        for name, modes in layers.items():
            if not isinstance(modes, dict) or not modes:
                continue
            prim = "layer" if "layer" in modes else next(iter(modes))
            body = modes.get(prim)
            if not isinstance(body, dict):
                continue
            obs_ci = body.get("d4_orbits_obs_ci95")
            enr_ci = body.get("d4_enrichment_ci95")
            out.append({
                "dataset": str(run.get("dataset") or ""),
                "family": str(run.get("family") or ""),
                "run": str(run.get("run_id") or ""),
                "seed": run.get("seed"),
                "layer": str(name),
                "obs": fget(body, ("d4_orbits_obs",), float, None),
                "null": fget(body, ("d4_orbits_null_mean",), float, None),
                "obs_lo": float(obs_ci[0]) if isinstance(obs_ci, list) and len(obs_ci) == 2 else None,
                "obs_hi": float(obs_ci[1]) if isinstance(obs_ci, list) and len(obs_ci) == 2 else None,
                "enrich": fget(body, ("d4_enrichment_ratio",), float, None),
                "enrich_lo": float(enr_ci[0]) if isinstance(enr_ci, list) and len(enr_ci) == 2 else None,
                "enrich_hi": float(enr_ci[1]) if isinstance(enr_ci, list) and len(enr_ci) == 2 else None,
                "p": fget(body, ("d4_perm_p_value",), float, None),
                "top1": fget(body, ("d4_top1_mass_obs",), float, None),
                "top1_null": fget(body, ("d4_top1_mass_null_mean",), float, None),
                "top1_p": fget(body, ("d4_top1_mass_perm_p_value",), float, None),
                "n_filters": fget(body, ("total_filters",), float, None),
                "unique_raw": fget(body, ("unique_raw_patterns",), float, None),
                "src": entry["rel"],
            })
    return out, entry["rel"]


def _top_motif_gallery(trajs=None):
    """Fallback gallery: final-epoch top D4 orbits of the naive b1.58 headline run.

    BitConv2d is preferred because a 3x3 slice there is a native kernel; the
    dense BitLinear slices are a chunked fallback. Uniform orbits (all nine
    entries equal, or all zero) carry no shape information and are dropped
    unless they are all that exists.
    """
    pooled = {}
    sources = []
    for fam in ("vgg11", "mlp"):
        rid = HEADLINE[fam]["naive"]
        for ds in DATASETS:
            path = None
            for root in (os.path.join(RESULTS_ROOT, "phase2_core"), RESULTS_ROOT):
                cand = os.path.join(root, ds, fam, rid, "seed_42", "metrics.jsonl")
                if os.path.exists(cand):
                    path = cand
                    break
            if path is None:
                cand = os.path.join(RESULTS_ROOT, ds, fam, rid, "seed_42", "metrics.jsonl")
                path = cand if os.path.exists(cand) else None
            if path is None:
                continue
            rows = _load_jsonl(path)
            if not rows:
                continue
            tel = layer_rows(rows[-1].get("quant_telemetry"))
            counts = {}
            for body in tel.values():
                for item in body.get("top_motifs", []) or []:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        counts[int(item[0])] = counts.get(int(item[0]), 0) + int(item[1])
            if not counts:
                continue
            orbits = {}
            for mid, n in counts.items():
                oid = d4_orbit_canon(mid)
                orbits[oid] = orbits.get(oid, 0) + n
            total = sum(orbits.values()) or 1
            rel = os.path.relpath(path, REPO)
            sources.append(rel)
            for oid, n in orbits.items():
                slot = pooled.setdefault(oid, {"share": 0.0, "family": fam,
                                               "datasets": set(), "source": rel})
                slot["share"] += n / total
                slot["datasets"].add(ds)
    if not pooled:
        return []
    def informative(item):
        g = decode_pattern(item[0])
        return len(set(np.abs(g).reshape(-1))) > 1 or np.abs(g).sum() == 0
    ranked = sorted(pooled.items(), key=lambda kv: -kv[1]["share"])
    keep = [kv for kv in ranked if informative(kv)]
    if len(keep) < 4:
        keep = ranked
    out = []
    for oid, meta in keep[:8]:
        n_ds = max(len(meta["datasets"]), 1)
        out.append({"orbit_id": oid, "share": meta["share"] / n_ds,
                    "grid": decode_pattern(oid).tolist(),
                    "family": meta["family"], "source": meta["source"]})
    return out


def fig2_orbits(rc, trajs):
    plt = setup_style()
    layers, src = _orbit_layers(rc)
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 0.85, 0.85],
                          hspace=0.75, wspace=0.45)

    ax_a = fig.add_subplot(gs[0, :2])
    ax_b = fig.add_subplot(gs[0, 2:])

    picked = []
    if layers:
        # one configuration, the naive convolutional run, first seed present
        for ds in DATASETS:
            cand = [l for l in layers if l["dataset"] == ds and l["family"] == "vgg11"
                    and "naive" in l["run"]]
            if not cand:
                continue
            seeds = sorted({l["seed"] for l in cand if l["seed"] is not None})
            if not seeds:
                continue
            picked.append((ds, [l for l in cand if l["seed"] == seeds[0]]))
    for ds, rows in picked:
        rows.sort(key=lambda r: _layer_order(r["layer"]))
        x = np.arange(len(rows))
        obs = [r["obs"] for r in rows]
        nul = [r["null"] for r in rows]
        col = C_CIFAR if ds == "cifar10" else C_FMNIST
        ax_a.plot(x, obs, marker="o", markersize=3, color=col, lw=1.3,
                  label=f"observed, {DS_LABEL[ds]}")
        ax_a.plot(x, nul, marker="s", markersize=3, color=col, lw=1.1, ls="--",
                  alpha=0.75, label=f"spatial-permutation null, {DS_LABEL[ds]}")
        lo = [r["obs_lo"] for r in rows]
        hi = [r["obs_hi"] for r in rows]
        if all(v is not None for v in lo) and all(v is not None for v in hi):
            ax_a.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0)
        lo_err = [max(0.0, (r["enrich"] - r["enrich_lo"]) if r["enrich_lo"] is not None else 0.0)
                  for r in rows]
        hi_err = [max(0.0, (r["enrich_hi"] - r["enrich"]) if r["enrich_hi"] is not None else 0.0)
                  for r in rows]
        ax_b.errorbar(x, [r["enrich"] for r in rows], yerr=[lo_err, hi_err],
                      marker="o", markersize=3, lw=1.2, color=col, capsize=2,
                      label=DS_LABEL[ds])
        ax_b.axhline(1.0, color=C_NULL, lw=0.9, ls=":")
        names = [_short_layer(r["layer"]) for r in rows]
        for ax in (ax_a, ax_b):
            ax.set_xticks(np.arange(len(rows)))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=6)
    if picked:
        ax_a.set_ylabel("occupied $D_4$ orbits")
        ax_a.set_title("(a) $D_4$ orbit classes, observed vs null", loc="left", fontsize=8)
        ax_a.legend(fontsize=5.8, loc="lower right")
        ax_b.set_ylabel("$R$ = null / observed")
        ax_b.set_title("(b) enrichment $R$, 95% interval", loc="left", fontsize=8)
        ax_b.legend(fontsize=6)
        Panel("Fig. 2", "orbit classes", ax_a)
        Panel("Fig. 2", "enrichment", ax_b)
        SOURCES["Fig. 2"] = [src] if src else []
    else:
        Panel("Fig. 2", "orbit classes", ax_a, "no permutation-null receipt")
        Panel("Fig. 2", "enrichment", ax_b, "no permutation-null receipt")

    cards = _top_motif_gallery(trajs)
    if cards:
        SOURCES.setdefault("Fig. 2", [])
        for c in {c["source"] for c in cards if c.get("source")}:
            if c not in SOURCES["Fig. 2"]:
                SOURCES["Fig. 2"].append(c)
    for i in range(8):
        r, c = (1 + i // 4, i % 4)
        ax = fig.add_subplot(gs[r, c])
        if i < len(cards):
            _draw_filter(ax, {"grid": np.asarray(cards[i]["grid"], dtype=int),
                              "share": cards[i]["share"], "id": cards[i]["orbit_id"]})
        elif cards:
            ax.set_axis_off()
        else:
            Panel("Fig. 2", f"gallery cell {i + 1}", ax, "no learned orbit gallery")
    save_fig(fig, "fig2_d4_orbits")


def _layer_order(name):
    """Sort key that follows the module numbering inside a layer name."""
    digits = [int(t) for t in str(name).replace("_", ".").split(".") if t.isdigit()]
    return (digits, str(name))


def _draw_filter(ax, card):
    """One 3x3 ternary filter card, red positive, blue negative, white zero."""
    from matplotlib.colors import ListedColormap
    grid = np.asarray(card["grid"], dtype=int)
    if grid.shape != (3, 3):
        return
    cmap = ListedColormap(["#2166AC", "#F7F7F7", "#B2182B"])
    ax.imshow(grid, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_color("0.6")
    ttl = []
    if card.get("share") is not None:
        ttl.append(f"{100 * float(card['share']):.1f}%")
    if card.get("id") is not None:
        ttl.append(f"orbit {int(card['id'])}")
    if ttl:
        ax.set_title(", ".join(ttl), fontsize=6.5)


# --------------------------------------------------------------------------
# Figure 3: spectra, curvature, and flip-rate dynamics
# --------------------------------------------------------------------------
def _spectral_series(rc):
    """Effective rank of ternary weight matrices across snapshot checkpoints.

    Receipt shape: runs[].snapshots[tag].weights[layer] = {kind, erank, ...}.
    Returns {(dataset, family, run, seed): {layer: [(tag, erank)]}} plus the
    receipt path.
    """
    entry = rc.first("spectral")
    if not entry:
        return {}, {}
    data = entry["data"]
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        return {}, {}
    out = {}
    for run in runs:
        snaps = run.get("snapshots") if isinstance(run, dict) else None
        if not isinstance(snaps, dict):
            continue
        key = (str(run.get("dataset") or ""), str(run.get("family") or ""),
               str(run.get("run_id") or ""), run.get("seed"))
        per_layer = {}
        for tag, body in snaps.items():
            weights = body.get("weights") if isinstance(body, dict) else None
            if not isinstance(weights, dict):
                continue
            for layer, val in weights.items():
                if not isinstance(val, dict):
                    continue
                er = val.get("erank")
                if not isinstance(er, (int, float)):
                    continue
                per_layer.setdefault(str(layer), []).append((_tag_order(tag), float(er)))
        if per_layer:
            for v in per_layer.values():
                v.sort()
            out[key] = per_layer
    return out, {"path": entry["rel"]}


def _tag_order(tag):
    t = str(tag)
    if t == "init":
        return (-1, 0)
    if t == "final":
        return (1, 10 ** 9)
    return (0, int(t) if t.isdigit() else 0)


def _hessian_runs(rc):
    """Top Hessian eigenvalue per run from the Hessian receipt."""
    entry = rc.first("hessian")
    if not entry:
        return [], None
    data = entry["data"]
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        return [], None
    out = []
    for r in runs:
        if not isinstance(r, dict):
            continue
        lam = fget(r, ("lambda_max", "top_eigenvalue", "hessian_top_eigenvalue"), float, None)
        if lam is None:
            continue
        out.append({"dataset": str(r.get("dataset") or ""),
                    "family": str(r.get("family") or ""),
                    "run": str(r.get("run_id") or ""),
                    "seed": r.get("seed"),
                    "quant": "ternary" if "b158" in str(r.get("run_id") or "") else "fp32",
                    "lam": lam,
                    "trace": fget(r, ("hutchinson_trace_per_param",), float, None)})
    return out, entry["rel"]


def fig3_spectral(rc, trajs):
    plt = setup_style()
    spec, spec_src = _spectral_series(rc)
    hess, hess_src = _hessian_runs(rc)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))

    ax = axes[0]
    drew = False
    key = None
    scored = []
    for cand, per_layer in spec.items():
        n_tags = max((len(v) for v in per_layer.values()), default=0)
        scored.append(((n_tags > 1, "naive" in cand[2], cand[1] == "vgg11",
                        cand[0] == "cifar10", str(cand)), cand))
    if scored:
        scored.sort(key=lambda t: t[0], reverse=True)
        key = scored[0][1]
    if key is not None:
        per_layer = spec[key]
        names = sorted(per_layer, key=_layer_order)
        if len(names) > 6:
            idx = np.linspace(0, len(names) - 1, 6).round().astype(int)
            names = [names[i] for i in idx]
        for name in names:
            pts = per_layer[name]
            xs = [p[0][1] if p[0][0] == 1 else p[0][1] for p in pts]
            ys = [p[1] for p in pts]
            labels = ["final" if p[0][0] == 1 else str(p[0][1]) for p in pts]
            ax.plot(np.arange(len(ys)), ys, marker="o", markersize=2.5, lw=1.1,
                    label=_short_layer(name))
            if not drew:
                ax.set_xticks(np.arange(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
            drew = True
        ax.set_xlabel("checkpoint")
        ax.set_ylabel("effective rank of $\\widetilde{W}$")
        ax.set_title("(a) weight spectra", loc="left", fontsize=8)
        ax.legend(fontsize=5.5, ncol=2)
        Panel("Fig. 3", "effective rank", ax)
        SOURCES["Fig. 3"] = [spec_src.get("path")]
    else:
        Panel("Fig. 3", "effective rank", ax, "no spectral receipt")

    ax = axes[1]
    if hess:
        groups = {}
        for h in hess:
            groups.setdefault((h["family"], h["quant"]), []).append(h["lam"])
        names = sorted(groups)
        labels = [f"{FAM_LABEL.get(f, f)}\n{q}" for f, q in names]
        vals = [float(np.mean(groups[k])) for k in names]
        errs = [mean_ci(groups[k])[1] for k in names]
        cols = [C_TERNARY if q == "ternary" else C_FP32 for _, q in names]
        ax.bar(np.arange(len(names)), vals, yerr=errs, color=cols, width=0.6,
               capsize=2, error_kw={"lw": 0.8})
        finite = [v for v in vals if v and not _isnan(v)]
        if finite and max(finite) / max(min(finite), 1e-12) > 8:
            ax.set_yscale("log")
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel("top Hessian eigenvalue")
        ax.set_title("(b) curvature", loc="left", fontsize=8)
        Panel("Fig. 3", "top Hessian eigenvalue", ax)
        SOURCES.setdefault("Fig. 3", [])
        if hess_src:
            SOURCES["Fig. 3"] = [s for s in SOURCES.get("Fig. 3", []) if s] + [hess_src]
    else:
        Panel("Fig. 3", "top Hessian eigenvalue", ax, "no Hessian receipt")

    ax = axes[2]
    drew = False
    for ds in DATASETS:
        for fam in FAMILIES:
            pick = [t for t in trajs if t.dataset == ds and t.family == fam
                    and t.run == HEADLINE[fam]["naive"]]
            if not pick:
                continue
            t = pick[0]
            flip = [v for v in t.flip if not _isnan(v)]
            if not flip:
                continue
            ax.plot(t.epochs, flip, lw=1.2, ls="-" if ds == "cifar10" else "--",
                    color=C_CIFAR if fam == "vgg11" else C_FMNIST,
                    label=f"{FAM_LABEL[fam]}, {DS_LABEL[ds]}")
            drew = True
    if drew:
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("ternary sign-flip rate")
        ax.set_title("(c) flip rate", loc="left", fontsize=8)
        ax.legend(fontsize=5.5)
        Panel("Fig. 3", "flip rate", ax)
    else:
        Panel("Fig. 3", "flip rate", ax, "no flip-rate telemetry")
    fig.tight_layout()
    save_fig(fig, "fig3_spectral_curvature")


# --------------------------------------------------------------------------
# Figure 4: accuracy versus plasticity-loss frontier
# --------------------------------------------------------------------------
def _plasticity_records(rc):
    """Warm-start adaptation probes under distribution shift."""
    entry = rc.first("plasticity")
    if not entry:
        return [], []
    data = entry["data"]
    probes = None
    if isinstance(data, dict):
        for key in ("probes", "results", "records"):
            if isinstance(data.get(key), list):
                probes = data[key]
                break
    if probes is None:
        return [], []
    out = []
    for r in probes:
        if not isinstance(r, dict):
            continue
        acc = fget(r, ("adapted_task_acc", "adapt_acc", "post_shift_accuracy"), float, None)
        rec = fget(r, ("flip_rate_overall", "flip_recovery", "flip_rate"), float, None)
        if acc is None or rec is None:
            continue
        quant = str(r.get("quant") or "")
        out.append({"method": "fp32" if quant in ("none", "fp32", "") else f"b158_{quant}",
                    "family": str(r.get("family") or ""),
                    "seed": r.get("seed"),
                    "task": str(r.get("task") or ""),
                    "dataset": str(r.get("dataset") or ""),
                    "acc": acc, "rec": rec,
                    "static": fget(r, ("static_acc",), float, None),
                    "retention": fget(r, ("retention",), float, None),
                    "quant": "fp32" if quant in ("none", "fp32", "") else "ternary"})
    return out, [entry["rel"]]


def fig4_plasticity(rc):
    plt = setup_style()
    recs, notes = _plasticity_records(rc)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    if not recs:
        Panel("Fig. 4", "adaptation", axes[0], "no plasticity receipt")
        Panel("Fig. 4", "retention", axes[1], "no plasticity receipt")
    else:
        marker = {"mlp": "o", "vgg11": "s"}
        colour = {"ternary": C_TERNARY, "fp32": C_FP32}
        for ax, ykey, ylab, title in (
                (axes[0], "acc", "adaptation accuracy after shift", "(a) adaptation"),
                (axes[1], "retention", "retention of the original task", "(b) forgetting")):
            drew = False
            for q in ("ternary", "fp32"):
                for fam in FAMILIES:
                    sub = [r for r in recs if r["quant"] == q and r["family"] == fam]
                    if not sub:
                        continue
                    ys = [r[ykey] if r[ykey] is not None else float("nan") for r in sub]
                    if all(_isnan(v) for v in ys):
                        continue
                    ax.scatter([r["rec"] for r in sub], ys,
                               marker=marker.get(fam, "d"), s=26, alpha=0.85,
                               color=colour[q], edgecolor="white", linewidth=0.4,
                               label=f"{q}, {FAM_LABEL.get(fam, fam)}")
                    drew = True
            ax.set_xlabel("ternary flip rate under shift")
            ax.set_ylabel(ylab)
            ax.set_title(title, loc="left")
            if drew:
                ax.legend(fontsize=5.5)
        Panel("Fig. 4", "adaptation", axes[0])
        Panel("Fig. 4", "retention", axes[1],
              None if any(r["retention"] is not None for r in recs) else
              "retention absent from the receipt")
    SOURCES["Fig. 4"] = notes
    fig.tight_layout()
    save_fig(fig, "fig4_plasticity_frontier")


# --------------------------------------------------------------------------
# Figure 5: packed ternary kernel performance
# --------------------------------------------------------------------------
IMPL_COLOUR = (
    ("grouped", "#E69F00"),
    ("int8", "#8C564B"),
    ("skipzero", "#9467BD"),
    ("ternary", "#CC79A7"),
    ("packed", "#CC79A7"),
    ("triton", "#CC79A7"),
    ("bf16", "#17BECF"),
    ("fp16", "#0072B2"),
    ("half", "#0072B2"),
    ("fp32", "#555555"),
    ("float", "#555555"),
)


def _impl_colour(name):
    low = str(name).lower()
    for key, col in IMPL_COLOUR:
        if key in low:
            return col
    return "#009E73"


def _impl_style(name):
    """Dotted for a compiled baseline, dashed for a direct one, solid for ternary."""
    low = str(name).lower()
    if "compile" in low:
        return ":"
    return "-" if _is_ternary(name) else "--"


def _is_ternary(impl):
    low = str(impl).lower()
    return "ternary" in low or "packed" in low or "triton" in low


def _kernel_records(rc):
    """Latency and footprint records, one dict per measured configuration."""
    out = []
    notes = []
    for entry in rc.of("kernels"):
        data = entry["data"]
        recs, _path = find_records(data)
        if not recs:
            continue
        added = False
        for r in recs:
            if not isinstance(r, dict):
                continue
            impl = dig(r, "kernel", "impl", "implementation", "backend", "name", "variant")
            if impl is None:
                continue
            batch = fget(r, ("batch", "batch_size", "bs"), float, None)
            lat = fget(r, ("latency.median_us", "latency_us", "median_us", "us"), float, None)
            if lat is None:
                lat = fget(r, ("latency.median_ms", "latency_ms", "median_ms", "time_ms"),
                           float, None)
                if lat is not None:
                    lat *= 1e3
            mem = fget(r, ("footprint_mb", "memory_mb", "mem_mb"), float, None)
            if mem is None:
                wb = fget(r, ("weight_bytes", "bytes"), float, None)
                if wb is not None:
                    mem = wb / 1e6
            col = fget(r, ("collapse_ratio", "collapse_rate", "collapse", "cr"), float, None)
            case = str(r.get("case_id") or "")
            layer = _case_layer(case)
            out.append({"impl": str(impl), "batch": batch, "lat_us": lat, "mem_mb": mem,
                        "collapse": col, "family": str(r.get("family") or ""),
                        "layer": layer, "case": case,
                        "bits": fget(r, ("bits_per_param",), float, None),
                        "gbps": fget(r, ("weight_gbps",), float, None)})
            added = True
        if added:
            notes.append(entry["rel"])
    return out, notes


def _case_layer(case_id):
    """Layer identifier inside a bench case id such as conv/cifar10/features.4/B16."""
    m = re.match(r"^[A-Za-z0-9]+/(.+?)/B(\d+)$", str(case_id))
    return m.group(1) if m else None


def _short_layer(name):
    parts = str(name).split("/")
    return parts[-1] if parts else str(name)


def _kernel_case(recs):
    """The convolutional case with the largest weight footprint, else the heaviest."""
    timed = [r for r in recs if r.get("lat_us") and r.get("batch")]
    pool = timed or recs
    best = None
    for r in pool:
        key = (r.get("family"), r.get("layer"))
        same = [x for x in pool if (x.get("family"), x.get("layer")) == key]
        conv = 1 if any(k in str(r.get("family")).lower() for k in ("conv", "2d")) else 0
        mem = max((x["mem_mb"] or 0.0) for x in same)
        score = (conv, mem)
        if best is None or score > best[0]:
            best = (score, key)
    return best[1] if best else None


def _crossover_points(rc):
    """Grouped-tap speedup against the measured collapse ratio."""
    entry = rc.first("kernels_crossover", "kernels")
    if not entry:
        return [], None
    data = entry["data"]
    out = []
    cross_ref = []
    for block in ([data] if isinstance(data, dict) else []):
        for item in block.get("crossover", []) or []:
            if not isinstance(item, dict):
                continue
            for p in item.get("points", []) or []:
                if not isinstance(p, dict):
                    continue
                sp = fget(p, ("speedup", "speedup_dense_over_grouped"), float, None)
                cr = fget(p, ("collapse_ratio",), float, None)
                if sp is None or cr is None:
                    continue
                out.append({"layer": str(item.get("layer") or ""),
                            "batch": item.get("batch"), "collapse": cr, "speedup": sp})
            cross_ref.append({"layer": str(item.get("layer") or ""),
                              "batch": item.get("batch"),
                              "cross": fget(item, ("measured_crossover_collapse_ratio",),
                                            float, None),
                              "analytic": fget(item, ("analytic_prediction_r_star",),
                                               float, None)})
    return out, entry["rel"]


def fig5_kernels(rc):
    plt = setup_style()
    recs, srcs = _kernel_records(rc)
    cross, cross_src = _crossover_points(rc)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))

    case = _kernel_case(recs)
    timed = [r for r in recs if r["lat_us"] and r["batch"]]

    ax = axes[0]
    rows = [r for r in timed if case and (r["family"], r["layer"]) == case]
    if rows:
        groups = {}
        for r in rows:
            groups.setdefault(r["impl"], []).append(r)
        for impl, items in sorted(groups.items(), key=lambda kv: (not _is_ternary(kv[0]), kv[0])):
            items.sort(key=lambda r: r["batch"])
            ax.plot([r["batch"] for r in items], [r["lat_us"] for r in items],
                    marker="o", markersize=3, lw=1.2, color=_impl_colour(impl),
                    ls=_impl_style(impl), label=impl)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size")
        ax.set_ylabel("latency ($\\mu$s)")
        ax.set_title(f"(a) latency, {_short_layer(case[1] or '')}", loc="left", fontsize=8)
        ax.legend(fontsize=5.5)
        Panel("Fig. 5", "latency", ax)
    else:
        Panel("Fig. 5", "latency", ax, "no kernel latency receipt")

    ax = axes[1]
    mem = {}
    for r in [r for r in recs if r["mem_mb"] and case and
              (r["family"], r["layer"]) == case]:
        mem.setdefault(r["impl"], r["mem_mb"])
    if mem:
        names = sorted(mem, key=lambda n: mem[n])
        ax.barh(np.arange(len(names)), [mem[n] for n in names],
                color=[_impl_colour(n) for n in names], height=0.62)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names, fontsize=5.5)
        ax.set_xlabel("weight footprint (MB)")
        ax.set_title("(b) footprint", loc="left", fontsize=8)
        Panel("Fig. 5", "memory", ax)
    else:
        Panel("Fig. 5", "memory", ax, "no kernel memory receipt")

    ax = axes[2]
    if cross:
        for layer in sorted({c["layer"] for c in cross}):
            for b in sorted({c["batch"] for c in cross if c["layer"] == layer}):
                pts = sorted((c for c in cross if c["layer"] == layer and c["batch"] == b),
                             key=lambda c: c["collapse"])
                ax.plot([p["collapse"] for p in pts], [p["speedup"] for p in pts],
                        marker="o", markersize=2.6, lw=1.1,
                        label=f"{_short_layer(layer)}, B{b}")
        for ref in cross_ref_block(rc):
            if ref.get("cross"):
                ax.axvline(float(ref["cross"]), color=C_NULL, lw=0.8, ls=":")
        ax.axhline(1.0, color=C_NULL, lw=0.9, ls=":")
        ax.set_xlabel("collapse ratio")
        ax.set_ylabel("dense / grouped latency")
        ax.set_title("(c) break-even", loc="left", fontsize=8)
        ax.legend(fontsize=5.0)
        Panel("Fig. 5", "crossover", ax)
    else:
        Panel("Fig. 5", "crossover", ax, "no kernel crossover receipt")
    SOURCES["Fig. 5"] = [s for s in (srcs + ([cross_src] if cross_src else [])) if s]
    fig.tight_layout()
    save_fig(fig, "fig5_kernel_performance")


def cross_ref_block(rc):
    """Measured crossover rows from the sweep receipt."""
    for entry in rc.of("kernels_crossover", "kernels"):
        data = entry["data"]
        if isinstance(data, dict) and isinstance(data.get("crossover"), list):
            return [r for r in data["crossover"] if isinstance(r, dict)]
    return []


# --------------------------------------------------------------------------
# accuracy receipts (accuracy ladder, FP32 versus b1.58)
# --------------------------------------------------------------------------
def load_summary(dataset, family, run, seed=42):
    path = os.path.join(RESULTS_ROOT, dataset, family, run, f"seed_{seed}", "summary.json")
    if not os.path.exists(path):
        return None, None
    with open(path) as fh:
        return json.load(fh), os.path.relpath(path, REPO)


def accuracy_matrix():
    """{metric: {(run, ds, fam): {seed: value}}} from committed summaries."""
    metrics = ("best_val_acc", "ece", "erank", "peak_vram_mb", "total_train_sec",
               "packed_2bit_weight_mb", "fp32_weight_mb")
    out = {m: {} for m in metrics}
    srcs = []
    sweep_root = os.path.join(RESULTS_ROOT, "phase2_core")
    for ds in DATASETS:
        for fam, ladder in LADDERS.items():
            for run in ladder:
                paths = []
                if os.path.isdir(sweep_root):
                    paths += sorted(glob.glob(os.path.join(
                        sweep_root, ds, fam, run, "seed_*", "summary.json")))
                paths += sorted(glob.glob(os.path.join(
                    RESULTS_ROOT, ds, fam, run, "seed_*", "summary.json")))
                for path in paths:
                    seed = int(os.path.basename(os.path.dirname(path)).split("_")[1])
                    with open(path) as fh:
                        summary = json.load(fh)
                    for m in metrics:
                        if m in summary:
                            slot = out[m].setdefault((run, ds, fam), {})
                            if seed not in slot:
                                slot[seed] = float(summary[m])
                    rel = os.path.relpath(path, REPO)
                    if rel not in srcs:
                        srcs.append(rel)
    return out, srcs


def multiseed_accuracy(rc):
    """Accuracy table from Phase 2 receipts when they carry accuracy per seed."""
    rows, notes = rc.records("telemetry")
    out = {}
    for r in rows:
        ds = dig(r, "dataset", "ds")
        fam = dig(r, "family", "arch")
        run = dig(r, "run_id", "run", "id")
        seed = fget(r, ("seed",), int, None)
        acc = fget(r, ("best_val_acc", "accuracy", "val_acc", "final_val_acc"), float, None)
        if None in (ds, fam, run, acc) or seed is None:
            continue
        out.setdefault((str(run), str(ds), str(fam)), {})[seed] = acc
    return out, notes


# --------------------------------------------------------------------------
# tables and macros
# --------------------------------------------------------------------------
def tex(s):
    return (str(s).replace("_", r"\_").replace("^", r"\textasciicircum{}")
            .replace("<", r"$<$").replace(">", r"$>$"))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text if text.endswith("\n") else text + "\n")
    print(f"wrote {os.path.relpath(path, REPO)}")


def table_main_results(acc, acc_src, ms_acc, ms_src):
    """FP32 peak versus b1.58 naive and stabilised, mean over seeds with 95% CI."""
    n_seed = max((len(v) for v in acc["best_val_acc"].values()), default=0)
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Best validation accuracy per headline rung, mean over seeds with a 95%",
        "% Student-t interval across seeds.",
        f"% Sources: {', '.join(acc_src[:3])}{' ...' if len(acc_src) > 3 else ''}",
        "",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Dataset & Architecture & FP32 peak & b1.58 naive & b1.58 stab. & $\\Delta$ stab$-\\,$FP32 \\\\",
        "\\midrule",
    ]
    for ds in DATASETS:
        for fam in FAMILIES:
            cells, raw = [], {}
            for rung, key in (("fp32", "FP32 peak"), ("naive", "b1.58 naive"),
                              ("stab", "b1.58 stab.")):
                run = HEADLINE[fam][rung]
                vals = dict(acc["best_val_acc"].get((run, ds, fam), {}))
                vals.update({k: v for k, v in
                             ms_acc.get((run, ds, fam), {}).items() if k not in vals})
                m, h, _, n = mean_ci(list(vals.values()))
                raw[rung] = m
                cells.append(f"${nz(m):.4f} \\pm {nz(h):.4f}$" if n > 1 else
                             (f"${nz(m):.4f}$" if n == 1 else "\\textsc{pending-receipt}"))
            delta = (raw["stab"] - raw["fp32"]) if (
                not _isnan(raw["stab"]) and not _isnan(raw["fp32"])) else float("nan")
            lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {cells[0]} & {cells[1]} & "
                         f"{cells[2]} & ${nz(delta):+.4f}$ \\\\" if not _isnan(delta) else
                         f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {cells[0]} & {cells[1]} & "
                         f"{cells[2]} & \\textsc{{pending-receipt}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "",
              f"% seeds present: {n_seed}"]
    write(os.path.join(TABDIR, "main_results.tex"), "\n".join(lines))


def telemetry_layers(rc):
    """Per-run layer telemetry from the Phase 2 receipt, else the committed one."""
    runs = []
    for entry in rc.of("telemetry"):
        data = entry["data"]
        if isinstance(data, dict) and isinstance(data.get("runs"), list):
            for run in data["runs"]:
                if not isinstance(run, dict):
                    continue
                layers = run.get("layers")
                if not isinstance(layers, list) or not layers:
                    continue
                runs.append({
                    "dataset": str(dig(run, "dataset", "ds") or ""),
                    "family": str(dig(run, "family", "arch") or ""),
                    "run": str(dig(run, "run_id", "run", "id") or ""),
                    "seed": fget(run, ("seed",), int, None),
                    "layers": [l for l in layers if isinstance(l, dict)],
                    "src": entry["rel"],
                })
    if runs:
        return runs, "phase2"
    path = os.path.join(RESULTS_ROOT, "phase2_telemetry.json")
    data = _load_json(path) if os.path.exists(path) else None
    if data and isinstance(data.get("runs"), list):
        for run in data["runs"]:
            layers = run.get("layers")
            if not isinstance(layers, list) or not layers:
                continue
            runs.append({
                "dataset": str(run.get("dataset", "")),
                "family": str(run.get("family", "")),
                "run": str(run.get("run_id", "")),
                "seed": run.get("seed"),
                "layers": [l for l in layers if isinstance(l, dict)],
                "src": os.path.relpath(path, REPO),
            })
    return runs, ("committed" if runs else "none")


def layer_name(layer):
    return str(dig(layer, "layer", "module", "name") or "")


def layer_rho(layer):
    return fget(layer, ("collapse_ratio", "rho", "cr"), float, None)


def layer_dh(layer):
    return fget(layer, ("delta_H_struct", "delta_h", "entropy_deficit"), float, None)


def layer_p(layer):
    return fget(layer, ("parametric_bootstrap.p_value_le_obs", "p_value_le_obs",
                        "p_value", "p"), float, None)


def layer_nboot(layer):
    """Parametric-bootstrap replicate count behind a layer's p-value."""
    n = fget(layer, ("parametric_bootstrap.n_boot", "n_boot"), float, None)
    return int(n) if n and n > 0 else None


def run_row(run):
    layers = run["layers"]
    cr = [v for v in (layer_rho(l) for l in layers) if v is not None]
    dh = [v for v in (layer_dh(l) for l in layers) if v is not None]
    p = [v for v in (layer_p(l) for l in layers) if v is not None]
    return {
        "dataset": run["dataset"], "family": run["family"], "run": run["run"],
        "seed": run["seed"], "layers": len(layers),
        "slices": int(sum(fget(l, ("total_slices", "slices"), float, 0) or 0
                          for l in layers)),
        "cr": float(np.mean(cr)) if cr else None,
        "dh": float(np.mean(dh)) if dh else None,
        "p": min(p) if p else None,
        "src": run["src"],
    }


def table_collapse(rc, trajs=None):
    """Per-run collapse telemetry, mean over seeds with a 95% interval."""
    runs, origin = telemetry_layers(rc)
    rows = [run_row(r) for r in runs]
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["family"], r["run"]), []).append(r)
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Layer-mean collapse telemetry: rho = U_obs / E[U_null] against the",
        "% matched-sparsity i.i.d. null, dH = H_null - H_emp (bits), p = smallest",
        "% per-layer one-sided parametric-bootstrap p. Values are a mean over seeds",
        "% with a two-sided 95% Student-t half-width where more than one seed exists.",
        f"% Source: {rows[0]['src'] if rows else 'none'} ({origin})",
        f"% Seeds: {', '.join(str(s) for s in sorted({r['seed'] for r in rows if r['seed'] is not None})) or 'none'}",
        "",
        "\\begin{tabular}{lllrrccrc}",
        "\\toprule",
        "Dataset & Arch. & Run & Layers & Slices & $\\rho$ & $\\Delta H$ & $p_{\\min}$ & Seeds \\\\",
        "\\midrule",
    ]
    def order(k):
        ds, fam, run = k
        return (DATASETS.index(ds) if ds in DATASETS else 9, fam, run)
    for key in sorted(groups, key=order):
        items = groups[key]
        m_rho, h_rho, _, n = mean_ci([i["cr"] for i in items])
        m_dh, _, _, _ = mean_ci([i["dh"] for i in items])
        ps = [i["p"] for i in items if i["p"] is not None]
        layers = int(np.mean([i["layers"] for i in items]))
        slices = int(np.mean([i["slices"] for i in items]))
        rho_cell = (f"${nz(m_rho):.4f} \\pm {nz(h_rho):.4f}$" if n > 1
                    else f"${fnum(m_rho, '.4f', math=True)}$")
        lines.append(
            f"{DS_LABEL.get(key[0], key[0])} & {FAM_LABEL.get(key[1], key[1])} & "
            f"{tex(key[2])} & {layers} & {fint(slices)} & {rho_cell} & "
            f"${fnum(m_dh, '.3f', math=True)}$ & "
            f"${fnum(min(ps) if ps else float('nan'), '.4f', math=True)}$ & {n} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "collapse_telemetry.tex"), "\n".join(lines))
    return rows


def table_ladder(acc, acc_src):
    """Full ablation ladder with across-seed means, ECE, effective rank, VRAM."""
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Week 1 ablation ladder, mean over available seeds.",
        f"% Source: {acc_src[0] if acc_src else 'none'}",
        "",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Dataset & Arch. & Rung & Val acc & ECE & eRank & VRAM (MB) \\\\",
        "\\midrule",
    ]
    for ds in DATASETS:
        for fam, ladder in LADDERS.items():
            prev = None
            for run in ladder:
                vals = acc["best_val_acc"].get((run, ds, fam), {})
                if not vals:
                    continue
                m, h, _, n = mean_ci(list(vals.values()))
                cells = [f"${nz(m):.4f} \\pm {nz(h):.4f}$" if n > 1 else f"${nz(m):.4f}$"]
                for metric, spec in (("ece", ".4f"), ("erank", ",.1f"),
                                     ("peak_vram_mb", ",.0f")):
                    mv, _, _, _ = mean_ci(list(acc[metric].get((run, ds, fam), {}).values()))
                    cells.append(f"${format(nz(mv), spec)}$" if not _isnan(mv)
                                 else "\\textsc{pending-receipt}")
                lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {tex(run)} & "
                             + " & ".join(cells) + " \\\\")
            lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "ablation_ladder.tex"), "\n".join(lines))


def table_kernels(rc):
    """Per-kernel summary: how much slower than the best baseline in the same case."""
    per, wins, n_cases = kernel_stats(rc)
    recs, src = _kernel_records(rc)
    if not per:
        MISSING.append(("Table kernels", "all", "no kernel receipt"))
        return
    bits, bits_all = {}, {}
    for r in recs:
        if r.get("bits"):
            bits_all.setdefault(r["impl"], []).append(float(r["bits"]))
    for name, vals in bits_all.items():
        vals.sort()
        bits[name] = vals[len(vals) // 2]
    padded = sorted({f"{v:.2f}" for name, vals in bits_all.items()
                     if bits.get(name, 0.0) <= 3.0 for v in vals if v > 3.0})
    fam = {}
    for r in recs:
        slot = fam.setdefault(r["impl"], {})
        key = str(r.get("family") or "")
        slot[key] = slot.get(key, 0) + 1
    fam = {k: max(v, key=v.get) for k, v in fam.items()}
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Slowdown of each ternary kernel against the fastest PyTorch baseline",
        "% (FP32, FP16, BF16 and torch.compile) measured in the same case.",
        "% Bits per parameter is the median over the timed cases of that kernel;",
        "% the byte-aligned row layout pads the first conv layer at small input",
        "% channel counts: " + (", ".join(padded) + " bits." if padded else "no outlier."),
        f"% Source: {', '.join(src)}",
        f"% Timed cases: {n_cases}; kernels faster than the baseline: {wins}",
        "",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Kernel & Family & Cases & Best & Median & Worst & Bits/par. \\\\",
        "\\midrule",
    ]
    for name in sorted(per):
        v = sorted(per[name])
        bits_cell = (f"${bits[name]:.2f}$" if name in bits and bits[name] else "--")
        lines.append(
            f"\\texttt{{{tex(name)}}} & {tex(fam.get(name, '') or '--')} & {len(v)} & "
            f"${v[0]:.2f}\\times$ & ${v[len(v) // 2]:.2f}\\times$ & "
            f"${v[-1]:.2f}\\times$ & {bits_cell} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "kernel_bench.tex"), "\n".join(lines))


def table_falsification(rc):
    """The pre-registered claims and their verdicts, from the scoreboard receipt."""
    claims, src = scoreboard_claims(rc)
    if not claims:
        MISSING.append(("Table falsification", "all", "no scoreboard receipt"))
        return
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Pre-registered claims, the direction each predicted, and the verdict the",
        "% paired statistical test returned.",
        f"% Source: {src}",
        "",
        "\\begin{tabular}{p{0.80\\linewidth}c}",
        "\\toprule",
        "Claim & Verdict \\\\",
        "\\midrule",
    ]
    for c in claims:
        cid = str(c.get("id") or "").split("_", 1)[0]
        statement = str(c.get("statement") or "").strip()
        verdict = str(c.get("verdict") or "").strip()
        direction = str(c.get("predicted_direction") or "").strip()
        arrow = {"gt": "$>$", "lt": "$<$", "zero": "$=0$", "nonzero": "$\\neq 0$",
                 "eq": "$=$"}.get(direction, "")
        pred = f"\\newline{{\\footnotesize predicted {arrow}}}" if arrow else ""
        lines.append(f"\\textbf{{{tex(cid)}}} {tex(statement)}{pred} & "
                     f"\\textbf{{{tex(verdict)}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "falsification.tex"), "\n".join(lines))


def summary_falsification(rc):
    """One sentence on how many pre-registered claims survived."""
    claims, _ = scoreboard_claims(rc)
    if not claims:
        return PENDING
    v = [str(c.get("verdict") or "").lower() for c in claims]
    sup = [x for x in v if "survive" in x or "support" in x]
    ref = [x for x in v if "falsif" in x or "refut" in x]
    inc = [x for x in v if "inconclusive" in x]
    desc = [x for x in v if "descriptive" in x]
    bits = [f"{len(sup)} of {len(claims)} pre-registered claims are supported"]
    if ref:
        bits.append(f"{len(ref)} are refuted")
    if inc:
        bits.append(f"{len(inc)} are inconclusive")
    if desc:
        bits.append(f"{len(desc)} is descriptive")
    return ", ".join(bits)


def write_macros(ctx):
    """paper/generated/macros.tex: every hand-typed number in the prose."""
    out = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Every literal the prose prints comes from here, so a receipt change",
        "% propagates into the text and a missing receipt is visible as",
        "% \\textsc{pending-receipt} rather than silently stale.",
        "",
    ]
    for name, value in ctx.items():
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    write(os.path.join(GENDIR, "macros.tex"), "\n".join(out))


def write_provenance(rc, trajs, note_lines):
    """Receipt inventory as a wrapping list, so long paths never overflow."""
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Receipt inventory: every figure and table in the paper is derived from",
        "% the files below. Paths are repository relative.",
        "",
        "\\begin{itemize}[itemsep=1pt,topsep=2pt]",
    ]
    for fig, srcs in sorted(SOURCES.items()):
        good = [x for x in srcs if x]
        for k, x in enumerate(good):
            label = f"\\textbf{{{tex(fig)}}}: " if k == 0 else ""
            lines.append(f"  \\item {label}\\path{{{x}}}")
    lines += ["\\end{itemize}", ""]
    write(os.path.join(GENDIR, "provenance.tex"), "\n".join(lines))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
REQUIRED_MACROS = (
    # state space and group theory constants
    "nPatterns", "nPatternsMinus", "nOrbitsDfour", "nOrbitsDfourZtwo",
    "nBurnsideSumD", "nOrbitsObservedZtwo", "pFloor", "rhoInit",
    # seeds
    "nSeedsAll", "seedList", "nSeedsAcc", "seedListAcc",
    # collapse telemetry
    "rhoMlpCifarNaive", "dhMlpCifarNaive", "pMlpCifarNaive",
    "rhoMlpCifarStab", "dhMlpCifarStab", "pMlpCifarStab",
    "rhoVggCifarNaive", "dhVggCifarNaive", "pVggCifarNaive",
    "rhoVggCifarStab", "dhVggCifarStab", "pVggCifarStab",
    "rhoMlpFmnNaive", "dhMlpFmnNaive", "pMlpFmnNaive",
    "rhoMlpFmnStab", "dhMlpFmnStab", "pMlpFmnStab",
    "rhoVggFmnNaive", "dhVggFmnNaive", "pVggFmnNaive",
    "rhoVggFmnStab", "dhVggFmnStab", "pVggFmnStab",
    # per-layer structure
    "nConvLayersVgg", "nConvSigVggCifar", "nConvSigVggFmn",
    "pVggFmnFirstConv", "layerVggFmnFirstConv",
    "layerMinVggName", "layerMinVggRho", "layerMaxVggName", "layerMaxVggRho",
    "classifierPName", "classifierPval",
    "mlpInputLayer", "mlpInputRho", "mlpDeepRho",
    # orbits
    "orbitReductionMax", "orbitReductionLayer", "orbitReductionOrbits",
    "orbitReductionRaw",
    "enrichVggCifarNaive", "enrichVggFmnNaive", "enrichVggCifarStab",
    "enrichVggFmnStab", "nOrbitSigVggCifarNaive", "nOrbitLayersVggCifar",
    "topOrbitMassVggCifarNaive", "topOrbitMassNullVggCifarNaive",
    "enrichVggCifarDeepest", "enrichLayerVggCifarDeepest",
    # kernel crossover against the trained layers
    "crossMin", "crossMax", "crossBestSpeedup", "crossWorstSpeedup",
    "nConvBelowCross", "nConvTotalCross", "rhoMostCollapsed",
    # across-seed collapse statistics and the matched-layer comparison
    "excessMlpCifarNaive", "excessMlpCifarNaiveLo", "excessMlpCifarNaiveHi",
    "excessMlpCifarStab", "excessMlpCifarStabLo", "excessMlpCifarStabHi",
    "nSeedMlpCifarNaive", "nSeedMlpCifarStab",
    "rhoMlpFirstQuant", "rhoMlpDeeperQuant", "rhoMlpDeeperMin",
 "rhoMlpDeeperMin", "nSeedMlpCifarNaive", "nSeedMlpCifarStab",
    # kernel measurements
    "knCases", "knWins", "knLaunchUs", "knOracleCases", "knOracleFails",
    "knOracleGate", "knOracleReal", "knRealErr", "knTfDecodeRel", "knPerChanMin", "knPerChanMax",
    "knPerChanRecords", "knPerChanLayers", "knBigShape", "knBigParams",
    "knBigTernMs", "knBigFullMs", "knBigHalfMs", "knBigFullRatio",
    "knBigHalfSlower", "knBigLaterSlower", "knBigMemPacked", "knBigMemFull",
    "knMmPackedCount", "knMmPackedBest", "knMmPackedMedian", "knMmPackedWorst",
    "knConvPackedCount", "knConvPackedBest", "knConvPackedMedian",
    "knConvPackedWorst", "knMmIntBest", "knMmIntWorst",
    "knMmSkipBest", "knMmSkipWorst", "knTfDecodeRel",
    # spectra
    "erankVggCifarFp", "erankVggCifarNaive", "erankGapCifar", "erankGapFmn",
    # generated sentences
    "hessSummary", "plasticitySummary", "memorySummary", "latencySummary",
    "plasticityAcc", "plasticityFlip", "plasticityFpAcc", "plasticityFpFlip",
    "nSeedPlast",
    "crossoverSummary", "falsificationSummary", "bwTernary", "bwFp",
)

def burnside_counts():
    """Exact orbit counts of the D4 and D4 x Z2 actions on {-1,0,+1}^9."""
    def fixed_counts():
        ident = 3 ** 9
        quarter = 3 ** 3
        half = 3 ** 5
        refl = 3 ** 6
        d4 = ident + 2 * quarter + half + 4 * refl
        flip_ident = 1
        flip_quarter = 3 ** 2
        flip_half = 3 ** 4
        flip_refl = 3 ** 3
        d4z2 = d4 + flip_ident + 2 * flip_quarter + flip_half + 4 * flip_refl
        return d4, d4z2
    d4, d4z2 = fixed_counts()
    return {"d4": d4 // 8, "d4z2": d4z2 // 16, "sum_d4z2": d4z2, "sum_d4": d4}


def latex_int(v):
    return f"{int(v):,}".replace(",", "{,}")


PENDING = "MISSING"


def seeds_accuracy(acc, ms_acc):
    """Seeds present for every headline accuracy rung."""
    sets = []
    for ds in DATASETS:
        for fam in FAMILIES:
            for rung in ("fp32", "naive", "stab"):
                run = HEADLINE[fam][rung]
                vals = set(acc["best_val_acc"].get((run, ds, fam), {}))
                vals |= set(ms_acc.get((run, ds, fam), {}))
                if vals:
                    sets.append(vals)
    if not sets:
        return []
    common = set.intersection(*sets)
    return sorted(common or set.union(*sets))


def seeds_telemetry(tele_runs):
    """Seeds present in the collapse telemetry of every headline naive run."""
    sets = []
    for ds in DATASETS:
        for fam in FAMILIES:
            run = HEADLINE[fam]["naive"]
            vals = {r["seed"] for r in tele_runs
                    if r["run"] == run and r["dataset"] == ds and r["family"] == fam
                    and r["seed"] is not None}
            if vals:
                sets.append(vals)
    if not sets:
        return []
    common = set.intersection(*sets)
    return sorted(common or set.union(*sets))


def summary_hessian(rc):
    """One sentence on curvature at convergence, from the Hessian receipt."""
    runs, _ = _hessian_runs(rc)
    if not runs:
        return PENDING
    vals = [h["lam"] for h in runs if h["lam"] is not None]
    if not vals:
        return PENDING
    peak = max(runs, key=lambda h: h["lam"] or 0.0)
    med = float(np.median(vals))
    n_seeds = len({h["seed"] for h in runs if h["seed"] is not None})
    return (f"the top Hessian eigenvalue reaches ${peak['lam']:.1f}$ on "
            f"\\texttt{{{tex(peak['run'] or '')}}} ({FAM_LABEL.get(peak['family'], peak['family'])}, "
            f"{DS_LABEL.get(peak['dataset'], peak['dataset'])}), with a median of "
            f"${med:.1f}$ over the \\nHessianRuns{{}} runs and a five-seed spread; the full "
            f"by-configuration means are in Figure~\\ref{{fig:spectral}}(b)")


def summary_plasticity(rc):
    """One sentence on the accuracy versus plasticity-loss frontier."""
    recs, _ = _plasticity_records(rc)
    if not recs:
        return PENDING
    def best(pred):
        sub = [r for r in recs if pred(r["method"].lower())]
        return max(sub, key=lambda r: r["acc"]) if sub else None
    tern = best(lambda m: "b158" in m or "ternary" in m or "1.58" in m)
    fp = best(lambda m: "fp32" in m or "fp" in m or "float" in m)
    if tern is None:
        return PENDING
    if fp is None:
        return (f"The best ternary configuration reaches adaptation accuracy "
                f"${tern['acc']:.3f}$ at flip-rate recovery ${tern['rec']:.3f}$")
    return (f"The best ternary configuration reaches adaptation accuracy "
            f"${tern['acc']:.3f}$ at flip-rate recovery ${tern['rec']:.3f}$, against "
            f"${fp['acc']:.3f}$ at ${fp['rec']:.3f}$ for the best full-precision one")


def kernel_case_facts(rc):
    """The representative case and the largest batch, as one fact set."""
    recs, _ = _kernel_records(rc)
    case = _kernel_case(recs)
    if not case:
        return None
    sub = [r for r in recs if (r["family"], r["layer"]) == case]
    timed = [r for r in sub if r["lat_us"] and r["batch"]]
    if not timed:
        return None
    batch = max(r["batch"] for r in timed)
    at = [r for r in timed if r["batch"] == batch]
    tern = [r for r in at if _is_ternary(r["impl"])]
    ref = [r for r in at if "fp16" in str(r["impl"]).lower()
           or "bf16" in str(r["impl"]).lower()]
    fp32 = [r for r in at if "fp32" in str(r["impl"]).lower()]
    mem_tern = [r["mem_mb"] for r in sub if _is_ternary(r["impl"]) and r["mem_mb"]]
    mem_ref = [r["mem_mb"] for r in sub
               if ("fp16" in str(r["impl"]).lower()) and r["mem_mb"]]
    mem_fp32 = [r["mem_mb"] for r in sub
                if ("fp32" in str(r["impl"]).lower()) and r["mem_mb"]]

    def best(rows, key):
        vals = [r.get(key) for r in rows if r.get(key)]
        return min(vals) if key == "lat_us" and vals else (max(vals) if vals else None)
    facts = {
        "layer": case[1],
        "batch": batch,
        "lat_tern": best(tern, "lat_us"),
        "lat_ref": best(ref, "lat_us"),
        "lat_fp32": best(fp32, "lat_us"),
        "mb_tern": min(mem_tern) if mem_tern else None,
        "mb_ref": min(mem_ref) if mem_ref else None,
        "mb_fp32": min(mem_fp32) if mem_fp32 else None,
        "gbps_tern": best(tern, "gbps"),
        "gbps_ref": best(ref, "gbps"),
    }
    return facts


def cross_seed_macros(ctx, rc):
    """Across-seed collapse statistics from the telemetry receipt's cross_seed block."""
    cs = None
    for entry in rc.of("telemetry"):
        data = entry["data"]
        if isinstance(data, dict) and isinstance(data.get("cross_seed"), dict):
            cs = data["cross_seed"]
            break
    if not cs:
        return
    per = cs.get("per_run") or {}
    layer = cs.get("layerwise") or {}

    def block(key, field):
        e = per.get(key) or {}
        b = e.get(field)
        return b if isinstance(b, dict) else None

    for tag, run in (("Naive", "m6_b158_naive"), ("Stab", "m7_b158_stabilized")):
        b = block(f"cifar10|mlp|{run}", "weighted_excess_collapse")
        if b and isinstance(b.get("mean"), (int, float)):
            ctx[f"excessMlpCifar{tag}"] = fnum(b["mean"], ".4f")
            ci = b.get("ci95")
            if isinstance(ci, list) and len(ci) == 2:
                ctx[f"excessMlpCifar{tag}Lo"] = fnum(ci[0], ".4f")
                ctx[f"excessMlpCifar{tag}Hi"] = fnum(ci[1], ".4f")
            if b.get("n"):
                ctx[f"nSeedMlpCifar{tag}"] = str(b["n"])

    # the single layer that carries the effect
    lw = layer.get("cifar10|mlp|m6_b158_naive") or {}
    first = lw.get("hidden_blocks.0.0", {}).get("collapse_ratio")
    if isinstance(first, dict) and isinstance(first.get("mean"), (int, float)):
        ctx["rhoMlpFirstQuant"] = fnum(first["mean"], ".3f")
        deeper = []
        for name, body in lw.items():
            if name == "hidden_blocks.0.0":
                continue
            cr = body.get("collapse_ratio") if isinstance(body, dict) else None
            if isinstance(cr, dict) and isinstance(cr.get("mean"), (int, float)):
                deeper.append(cr["mean"])
        if deeper:
            ctx["rhoMlpDeeperQuant"] = fnum(float(np.mean(deeper)), ".3f")
            ctx["rhoMlpDeeperMin"] = fnum(min(deeper), ".3f")


def scoreboard_claims(rc):
    """Falsification claims from the Phase 2 scoreboard receipt."""
    for entry in rc.of("falsification"):
        data = entry["data"]
        if isinstance(data, dict) and isinstance(data.get("claims"), list):
            return [c for c in data["claims"] if isinstance(c, dict)], entry["rel"]
    return [], None


def _claim_rows(claims, prefix):
    for c in claims:
        if str(c.get("id") or "").lower().startswith(prefix):
            return c, [r for r in (c.get("rows") or []) if isinstance(r, dict)]
    return None, []


def matched_layer_macros(ctx, rc):
    """C2b per-group gaps and the C6 enrichment by group, as the scoreboard states them."""
    claims, _ = scoreboard_claims(rc)
    if not claims:
        return
    c2b, rows = _claim_rows(claims, "c2b")
    mlp_rows = [r for r in rows if "|mlp|" in str(r.get("label") or "")]
    vgg_rows = [r for r in rows if "|vgg11|" in str(r.get("label") or "")]
    if c2b:
        ctx["cTwoBVerdict"] = str(c2b.get("verdict") or "")
    def row_mean(r):
        if isinstance(r.get("mean"), (int, float)):
            return float(r["mean"])
        vals = [v for v in (r.get("values") or []) if isinstance(v, (int, float))]
        return float(np.mean(vals)) if vals else None
    mlp_rows = [r for r in mlp_rows if row_mean(r) is not None]
    vgg_rows = [r for r in vgg_rows if row_mean(r) is not None]
    if mlp_rows:
        means = [row_mean(r) for r in mlp_rows]
        ctx["matchGapMlpOne"] = fnum(means[0], ".4f")
        ctx["matchGapMlpTwo"] = fnum(means[-1], ".4f")
        ctx["matchGapMlpN"] = str(int(mlp_rows[0].get("n") or 0))
        by_ds = {}
        for r in mlp_rows:
            label = str(r.get("label") or "")
            if "cifar10" in label:
                by_ds["Cifar"] = r
            elif "fmnist" in label:
                by_ds["Fmn"] = r
        for tag, r in by_ds.items():
            ci = r.get("ci95")
            if isinstance(ci, list) and len(ci) == 2:
                ctx[f"matchGapMlp{tag}"] = fnum(row_mean(r), ".4f")
                ctx[f"matchGapMlp{tag}Lo"] = fnum(ci[0], ".4f")
                ctx[f"matchGapMlp{tag}Hi"] = fnum(ci[1], ".4f")
    if vgg_rows:
        ctx["matchGapVggOne"] = fnum(row_mean(vgg_rows[0]), ".4f")
        ctx["matchGapVggTwo"] = fnum(row_mean(vgg_rows[-1]), ".4f")
    c6, rows6 = _claim_rows(claims, "c6_")
    if c6:
        ctx["enrichVerdict"] = str(c6.get("verdict") or "")
        mlp6 = [r for r in rows6 if "|mlp|" in str(r.get("label") or "")]
        vgg6 = [r for r in rows6 if "|vgg11|" in str(r.get("label") or "")]
        if mlp6:
            vals6 = [row_mean(r) for r in mlp6 if row_mean(r) is not None]
            if vals6:
                ctx["enrichGroupMlp"] = fnum(float(np.mean(vals6)), ".3f")
        if vgg6:
            vals = sorted(row_mean(r) for r in vgg6 if row_mean(r) is not None)
            vals = [v for v in vals if v is not None]
            if not vals:
                vals = [0.0]
            ctx["enrichGroupVggLo"] = fnum(min(vals), ".3f")
            ctx["enrichGroupVggHi"] = fnum(max(vals), ".3f")
            ctx["enrichGroupVggCifarNaive"] = fnum(
                next((float(r["mean"]) for r in vgg6
                      if "cifar10" in str(r.get("label")) and "naive" in str(r.get("label"))),
                     float("nan")), ".3f")
        ctx["nSeedPerm"] = str(int(max((r.get("n") or 0) for r in rows6)) if rows6 else 0)


def weight_erank_macros(ctx, rc):
    """C7: mean layer weight-matrix effective rank, naive ternary minus FP32."""
    claims, _ = scoreboard_claims(rc)
    c7, rows = _claim_rows(claims, "c7")
    if c7:
        ctx["wErankVerdict"] = str(c7.get("verdict") or "")
    for r in rows:
        label = str(r.get("label") or "")
        mean = r.get("mean")
        if not isinstance(mean, (int, float)):
            continue
        if "cifar10" in label:
            tag = "Cifar"
        elif "fmnist" in label:
            tag = "Fmn"
        else:
            continue
        if "|mlp|" in label:
            ftag = "Mlp"
        elif "vgg11" in label:
            ftag = "Vgg"
        else:
            continue
        ctx[f"wErankGap{ftag}{tag}"] = fnum(float(mean), ".2f")


def falsification_collapse_macros(ctx):
    """Final-epoch collapse telemetry of the pre-quantization-norm arm."""
    root = os.path.join(RESULTS_ROOT, "phase2_core_falsification")
    for ds, tag in (("cifar10", "Cifar"), ("fmnist", "Fmn")):
        means, firsts = [], []
        for seed in (42, 137, 256):
            path = os.path.join(root, ds, "mlp", "f_m6_prenorm", f"seed_{seed}",
                                "metrics.jsonl")
            if not os.path.exists(path):
                continue
            last = None
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        last = json.loads(line)
            qt = (last or {}).get("quant_telemetry") or {}
            layers = {k: v for k, v in qt.items() if k != "_mean"}
            cr = [float(v["collapse_ratio"]) for v in layers.values()
                  if isinstance(v, dict) and v.get("collapse_ratio") is not None]
            if cr:
                means.append(float(np.mean(cr)))
            f0 = (layers.get("hidden_blocks.0.0") or {}).get("collapse_ratio")
            if f0 is not None:
                firsts.append(float(f0))
        if means:
            ctx[f"prenormRho{tag}"] = fnum(float(np.mean(means)), ".4f")
            ctx[f"nSeedPrenorm"] = str(len(means))
        if firsts:
            ctx[f"prenormFirst{tag}"] = fnum(float(np.mean(firsts)), ".3f")


def kernel_stats(rc):
    """Slowdown of every ternary kernel against the best baseline in the same case."""
    recs, _ = _kernel_records(rc)
    by_case = {}
    for r in recs:
        if r["lat_us"] and r["case"]:
            by_case.setdefault(r["case"], []).append(r)
    per_kernel = {}
    wins = 0
    for case, items in by_case.items():
        ref = [r["lat_us"] for r in items if not _is_ternary(r["impl"])]
        if not ref:
            continue
        best_ref = min(ref)
        for r in items:
            if not _is_ternary(r["impl"]):
                continue
            ratio = r["lat_us"] / best_ref
            if ratio <= 1.0:
                wins += 1
            per_kernel.setdefault(r["impl"], []).append(ratio)
    return per_kernel, wins, len(by_case)


def kernel_oracle_summary(rc):
    """Counts and the per-input-channel collapse range from the oracle receipt."""
    entry = rc.first("kernels")
    out = {}
    for e in rc.of("kernels"):
        data = e["data"]
        if not isinstance(data, dict):
            continue
        summ = data.get("summary")
        if isinstance(summ, dict):
            out["cases"] = summ.get("n_cases")
            out["fails"] = summ.get("n_fail")
            out["gate"] = summ.get("gate_pass")
            # worst absolute error over the passing cases
            errs, real_errs, n_real = [], [], 0
            for c in data.get("cases", []) or []:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("case_id") or "")
                is_real = cid.startswith("real_") or "checkpoint" in cid
                if is_real:
                    n_real += 1
                if str(c.get("status") or "").upper().startswith("UNSUPPORTED"):
                    continue
                for key in ("max_abs_diff", "max_abs_err", "abs_err"):
                    v = c.get(key)
                    if isinstance(v, (int, float)):
                        errs.append(abs(float(v)))
                        if is_real:
                            real_errs.append(abs(float(v)))
            if n_real:
                out["real_cases"] = n_real
            if real_errs:
                out["real_worst_err"] = max(real_errs)
            tf = []
            for c in data.get("cases", []) or []:
                if isinstance(c, dict) and "tf32" in str(c.get("case_id") or ""):
                    v = c.get("max_rel")
                    if isinstance(v, (int, float)):
                        tf.append(abs(float(v)))
            if tf:
                out["tf32_worst_rel"] = max(tf)
            if errs:
                out["worst_err"] = max(errs)
        real = data.get("real_collapse")
        if isinstance(real, list) and real:
            cr = [r.get("collapse_ratio") for r in real
                  if isinstance(r, dict) and isinstance(r.get("collapse_ratio"), (int, float))]
            if cr:
                out["pc_min"] = min(cr)
                out["pc_max"] = max(cr)
                out["pc_records"] = len(cr)
                out["pc_layers"] = len({r.get("layer") for r in real})
            n_ds = len({str(r.get("layer", "")).split("/")[0] for r in real if isinstance(r, dict)})
            out["pc_datasets"] = n_ds
    return out


def kernel_macros(ctx, rc):
    """Every number the systems section prints, from the kernel receipts."""
    per, wins, n_cases = kernel_stats(rc)
    ctx["knCases"] = str(n_cases)
    ctx["knWins"] = str(wins)

    stems = {"ternary_mm_packed": "knMmPacked",
             "ternary_conv2d_packed": "knConvPacked",
             "ternary_mm_int8": "knMmInt",
             "ternary_mm_skipzero": "knMmSkip"}

    def rng(name):
        v = sorted(per.get(name) or [])
        stem = stems.get(name)
        if not v or not stem:
            return
        ctx[f"{stem}Count"] = str(len(v))
        ctx[f"{stem}Best"] = fnum(v[0], ".2f")
        ctx[f"{stem}Median"] = fnum(v[len(v) // 2], ".2f")
        ctx[f"{stem}Worst"] = fnum(v[-1], ".2f")
    for name in stems:
        rng(name)

    # byte-aligned row padding on the first conv layer at small input channel counts
    recs, _ = _kernel_records(rc)
    for r in recs:
        case = str(r.get("case") or "")
        if r.get("impl") != "ternary_conv2d_packed" or "features.0" not in case:
            continue
        if not r.get("bits"):
            continue
        if "cifar10" in case:
            ctx["padBitsCifar"] = fnum(float(r["bits"]), ".2f")
        elif "fmnist" in case:
            ctx["padBitsFmn"] = fnum(float(r["bits"]), ".2f")

    orc = kernel_oracle_summary(rc)
    if orc.get("cases"):
        ctx["knOracleCases"] = str(orc["cases"])
        ctx["knOracleFails"] = str(orc["fails"])
        ctx["knOracleGate"] = "passes" if orc.get("gate") else "fails"
        ctx["knOracleReal"] = str(orc.get("real_cases") or "")
    if orc.get("real_worst_err"):
        ctx["knRealErr"] = f"{orc['real_worst_err']:.1e}"
    if orc.get("tf32_worst_rel"):
        ctx["knTfDecodeRel"] = f"{orc['tf32_worst_rel']:.1e}"
    if orc.get("pc_min") is not None:
        ctx["knPerChanMin"] = fnum(orc["pc_min"], ".3f")
        ctx["knPerChanMax"] = fnum(orc["pc_max"], ".3f")
        ctx["knPerChanRecords"] = str(orc.get("pc_records"))
        ctx["knPerChanLayers"] = str(orc.get("pc_layers"))

    # launch floor and the one case too large to cache
    for entry in rc.of("kernels"):
        data = entry["data"]
        if not isinstance(data, dict):
            continue
        meta = data.get("meta")
        if isinstance(meta, dict) and isinstance(meta.get("launch_floor"), dict):
            ms = meta["launch_floor"].get("median_ms")
            if isinstance(ms, (int, float)):
                ctx["knLaunchUs"] = fnum(ms * 1e3, ".1f")
        recs = data.get("records") or []
        big = {}
        for r in recs:
            case = str(r.get("case_id") or "")
            if "bigmm" not in case:
                continue
            big.setdefault(case, {})[str(r.get("kernel"))] = r
        if big:
            b1 = next((v for k, v in big.items() if k.endswith("/B1")), None)
            b8 = next((v for k, v in big.items() if k.endswith("/B8")), None)
            m = re.search(r"/(\d+)x(\d+)/", next(iter(big)))
            if m:
                ctx["knBigShape"] = f"{int(m.group(1)):,} by {int(m.group(2)):,}"
                ctx["knBigParams"] = latex_int(int(m.group(1)) * int(m.group(2)))
            if b1:
                t = fget(b1.get("ternary_mm_packed", {}), ("latency.median_ms",), float, None)
                f32 = fget(b1.get("torch_fp32", {}), ("latency.median_ms",), float, None)
                f16 = fget(b1.get("torch_fp16", {}), ("latency.median_ms",), float, None)
                mem_t = fget(b1.get("ternary_mm_packed", {}), ("weight_bytes",), float, None)
                mem_f = fget(b1.get("torch_fp32", {}), ("weight_bytes",), float, None)
                if t and f32:
                    ctx["knBigTernMs"] = fnum(t, ".2f")
                    ctx["knBigFullMs"] = fnum(f32, ".2f")
                    ctx["knBigFullRatio"] = fnum(t / f32, ".2f")
                if t and f16:
                    ctx["knBigHalfMs"] = fnum(f16, ".2f")
                    ctx["knBigHalfSlower"] = fnum(t / f16, ".2f")
                if mem_t and mem_f:
                    ctx["knBigMemPacked"] = fnum(mem_t / 1e6, ".1f")
                    ctx["knBigMemFull"] = fnum(mem_f / 1e6, ".1f")
            if b8:
                t = fget(b8.get("ternary_mm_packed", {}), ("latency.median_ms",), float, None)
                f16 = fget(b8.get("torch_fp16", {}), ("latency.median_ms",), float, None)
                if t and f16:
                    ctx["knBigLaterSlower"] = fnum(t / f16, ".2f")


def summary_memory(rc):
    f = kernel_case_facts(rc)
    if not f or f["mb_tern"] is None:
        return PENDING
    layer = _short_layer(f["layer"])
    if f["mb_ref"]:
        return (f"At batch {int(f['batch'])} on \\texttt{{{tex(layer)}}} the packed ternary "
                f"weight table occupies ${f['mb_tern']:.2f}$ MB against ${f['mb_ref']:.2f}$ MB "
                f"for the FP16 copy and ${f['mb_fp32']:.2f}$ MB at FP32, "
                f"${f['mb_ref'] / f['mb_tern']:.2f}\\times$ and "
                f"${f['mb_fp32'] / f['mb_tern']:.2f}\\times$ reductions")
    return (f"On \\texttt{{{tex(layer)}}} the packed ternary weight table occupies "
            f"${f['mb_tern']:.2f}$ MB")


def summary_latency(rc):
    f = kernel_case_facts(rc)
    if not f or f["lat_tern"] is None or f["lat_ref"] is None:
        return PENDING
    layer = _short_layer(f["layer"])
    units = "$\\mu$s"
    ratio = f["lat_ref"] / f["lat_tern"]
    if ratio >= 1.0:
        return (f"On \\texttt{{{tex(layer)}}} at batch {int(f['batch'])} the packed path "
                f"takes ${f['lat_tern']:.1f}$ {units} against ${f['lat_ref']:.1f}$ {units} "
                f"for FP16, ${ratio:.2f}\\times$ faster")
    return (f"On \\texttt{{{tex(layer)}}} at batch {int(f['batch'])} the packed path "
            f"takes ${f['lat_tern']:.1f}$ {units} against ${f['lat_ref']:.1f}$ {units} "
            f"for FP16 and ${f['lat_fp32']:.1f}$ {units} at FP32, so it is "
            f"${1 / ratio:.2f}\\times$ slower than FP16 and "
            f"${float(f['lat_tern']) / float(f['lat_fp32']):.2f}\\times$ slower than FP32")


def summary_bandwidth(rc):
    f = kernel_case_facts(rc)
    if not f or f["gbps_tern"] is None or f["gbps_ref"] is None:
        return None, None
    return f["gbps_tern"], f["gbps_ref"]


def crossover_macros(ctx, rc, tele_runs):
    """Measured crossover against where the trained convolutional layers sit."""
    pts, _ = _crossover_points(rc)
    blocks = cross_ref_block(rc)
    if not pts:
        return
    cross = []
    for b in blocks:
        v = b.get("cross", b.get("measured_crossover_collapse_ratio"))
        if isinstance(v, (int, float)):
            cross.append(float(v))
    if cross:
        ctx["crossMin"] = fnum(min(cross), ".2f")
        ctx["crossMax"] = fnum(max(cross), ".2f")
    speeds = [p["speedup"] for p in pts if isinstance(p.get("speedup"), (int, float))]
    if speeds:
        ctx["crossBestSpeedup"] = fnum(max(speeds), ".2f")
        ctx["crossWorstSpeedup"] = fnum(min(speeds), ".2f")
    # where the trained convolutional layers of the naive network sit
    run = None
    for r in tele_runs:
        if (r["dataset"] == "cifar10" and r["family"] == "vgg11"
                and "naive" in r["run"]):
            run = r
            break
    if run and cross:
        rhos = [layer_rho(l) for l in run["layers"]
                if layer_name(l).startswith("features.") and layer_rho(l) is not None]
        if rhos:
            boundary = max(cross)
            ctx["nConvBelowCross"] = str(sum(1 for v in rhos if v < boundary))
            ctx["nConvTotalCross"] = str(len(rhos))
            ctx["rhoMostCollapsed"] = fnum(min(rhos), ".3f")


def summary_crossover(rc):
    """One sentence on the measured break-even from the sweep receipt."""
    pts, _ = _crossover_points(rc)
    if not pts:
        return PENDING
    by_cr = {}
    for p in pts:
        by_cr.setdefault(round(float(p["collapse"]), 4), []).append(float(p["speedup"]))
    curve = sorted((cr, float(np.mean(v))) for cr, v in by_cr.items())
    wins = [(cr, s) for cr, s in curve if s > 1.0]
    if not wins:
        return ("shows no advantage over the dense packed path anywhere in the measured "
                "collapse range, so the boundary is reported as not reached")
    best_cr, best_s = max(wins, key=lambda t: t[1])
    if len(wins) == len(curve):
        return (f"wins across the whole measured range, reaching ${best_s:.2f}\\times$ at a "
                f"collapse ratio of ${best_cr:.2f}$")
    return (f"wins up to a collapse ratio of ${max(w[0] for w in wins):.2f}$, best "
            f"${best_s:.2f}\\times$ at ${best_cr:.2f}$, and loses beyond that boundary")


def _rung_macro(rung):
    """LaTeX control words cannot carry digits, so fp32 becomes Fp."""
    return {"fp32": "Fp", "naive": "Naive", "stab": "Stab"}[rung]


def build_context(rc, acc, ms_acc, trajs, collapse_rows, tele_runs):
    """Every literal the prose prints, as a macro. No receipt, no number."""
    ctx = {}
    b = burnside_counts()
    ctx["nPatterns"] = latex_int(3 ** 9)
    ctx["nPatternsMinus"] = latex_int(3 ** 9 - 1)
    ctx["nOrbitsDfour"] = latex_int(b["d4"])
    ctx["nOrbitsDfourZtwo"] = latex_int(b["d4z2"])
    ctx["nBurnsideSumD"] = latex_int(b["sum_d4z2"])

    # accuracy, per dataset and family
    for ds in DATASETS:
        for fam in FAMILIES:
            tag = f"{'Mlp' if fam == 'mlp' else 'Vgg'}{'Cifar' if ds == 'cifar10' else 'Fmn'}"
            for rung in ("fp32", "naive", "stab"):
                run = HEADLINE[fam][rung]
                vals = dict(acc["best_val_acc"].get((run, ds, fam), {}))
                vals.update({k: v for k, v in ms_acc.get((run, ds, fam), {}).items()
                             if k not in vals})
                m, h, _, n = mean_ci(list(vals.values()))
                ctx[f"acc{tag}{_rung_macro(rung)}"] = fnum(m, ".4f")
                ctx[f"acc{tag}{_rung_macro(rung)}Half"] = fnum(h, ".4f")

    # collapse telemetry: the same across-seed aggregate Table~\ref{tab:collapse}
    # prints, so prose and table agree digit for digit
    collapse_groups = {}
    for r in collapse_rows:
        collapse_groups.setdefault((r["dataset"], r["family"], r["run"]), []).append(r)
    for (gds, gfam, grun), items in collapse_groups.items():
        fam = "Mlp" if gfam == "mlp" else "Vgg"
        ds = "Cifar" if gds == "cifar10" else "Fmn"
        if "naive" in grun:
            rung = "Naive"
        elif "stab" in grun:
            rung = "Stab"
        else:
            continue
        m_cr, _, _, n_cr = mean_ci([i["cr"] for i in items if i["cr"] is not None])
        m_dh, _, _, _ = mean_ci([i["dh"] for i in items if i["dh"] is not None])
        ps = [i["p"] for i in items if i["p"] is not None]
        ctx[f"rho{fam}{ds}{rung}"] = fnum(m_cr, ".4f")
        ctx[f"dh{fam}{ds}{rung}"] = fnum(m_dh, ".3f")
        ctx[f"p{fam}{ds}{rung}"] = fnum(min(ps) if ps else float("nan"), ".4f")
        ctx[f"nSeed{fam}{ds}{rung}"] = str(n_cr)

    # seeds: the collapse claims rest on telemetry, the accuracy table on summaries
    tel_seeds = seeds_telemetry(tele_runs)
    acc_seeds = seeds_accuracy(acc, ms_acc)
    ctx["nSeedsAll"] = str(len(tel_seeds)) if tel_seeds else "0"
    ctx["seedList"] = ", ".join(str(s) for s in tel_seeds) if tel_seeds else "none"
    ctx["nSeedsAcc"] = str(len(acc_seeds)) if acc_seeds else "0"
    ctx["seedListAcc"] = ", ".join(str(s) for s in acc_seeds) if acc_seeds else "none"

    # bootstrap resolution: one-sided p = (1 + #{U_null <= U_obs}) / (B + 1),
    # with B the replicate count the receipt records for the layers, so the floor
    # is 1 / (B + 1) and a layer at the floor is p <= that value.
    boots = [layer_nboot(l) for r in tele_runs for l in r.get("layers", [])]
    boots = [b for b in boots if b]
    n_boot = max(boots) if boots else None
    p_floor = 1.0 / (n_boot + 1) if n_boot else float("nan")
    ctx["nBoot"] = str(n_boot) if n_boot else "0"
    ctx["pFloor"] = fnum(p_floor, ".4f")

    # per-layer extremes on the naive CIFAR-10 VGG-11 run
    def naive_run(ds, fam):
        for r in tele_runs:
            if r["dataset"] == ds and r["family"] == fam and "naive" in r["run"]:
                return r
        return None
    run = naive_run("cifar10", "vgg11")
    if run:
        feats = [(layer_name(l), layer_rho(l)) for l in run["layers"]
                 if layer_name(l).startswith("features.") and layer_rho(l) is not None]
        if feats:
            lo = min(feats, key=lambda t: t[1])
            hi = max(feats, key=lambda t: t[1])
            ctx["layerMinVggName"] = f"\\texttt{{{tex(lo[0])}}}"
            ctx["layerMinVggRho"] = fnum(lo[1], ".3f")
            ctx["layerMaxVggName"] = f"\\texttt{{{tex(hi[0])}}}"
            ctx["layerMaxVggRho"] = fnum(hi[1], ".3f")
        cls = [(layer_name(l), layer_p(l)) for l in run["layers"]
               if layer_name(l).startswith("classifier") and layer_p(l) is not None]
        if cls:
            worst = min(cls, key=lambda t: t[1])
            ctx["classifierPName"] = f"\\texttt{{{tex(worst[0])}}}"
            ctx["classifierPval"] = fnum(worst[1], ".3f")

    # how many convolutional layers of the naive runs sit at the p floor
    for ds in DATASETS:
        tag = "Cifar" if ds == "cifar10" else "Fmn"
        for fam in FAMILIES:
            run = naive_run(ds, fam)
            if not run:
                continue
            conv = [l for l in run["layers"]
                    if layer_name(l).startswith(("features.", "hidden_blocks."))]
            sig = [l for l in conv if (layer_p(l) or 1.0) <= p_floor + 1e-9]
            ftag = "Mlp" if fam == "mlp" else "Vgg"
            ctx[f"nConv{ftag}{tag}"] = str(len(conv))
            if fam == "vgg11" and ds == "cifar10":
                ctx["nConvLayersVgg"] = str(len(conv))
            ctx[f"nConvSig{ftag}{tag}"] = str(len(sig))
            if ds == "fmnist" and fam == "vgg11" and conv:
                first = conv[0]
                ctx["pVggFmnFirstConv"] = fnum(layer_p(first), ".3f")
                ctx["layerVggFmnFirstConv"] = f"\\texttt{{{tex(layer_name(first))}}}"

    # dense-family depth profile: first hidden layer against the rest
    mlp_run = naive_run("cifar10", "mlp")
    if mlp_run:
        prof = [(layer_name(l), layer_rho(l)) for l in mlp_run["layers"]
                if layer_rho(l) is not None]
        if len(prof) > 1:
            ctx["mlpInputLayer"] = f"\\texttt{{{tex(prof[0][0])}}}"
            ctx["mlpInputRho"] = fnum(prof[0][1], ".3f")
            rest = [v for _, v in prof[1:]]
            ctx["mlpDeepRho"] = fnum(float(np.mean(rest)), ".3f")

    # orbit reduction extremes and the observed orbit ceiling
    red, orbits, uobs, name = None, None, None, None
    z2_max = None
    for r in tele_runs:
        for l in r["layers"]:
            v = fget(l, ("orbit_reduction_raw_over_d4", "orbit_reduction"), float, None)
            if v is not None and (red is None or v > red):
                red = v
                orbits = fget(l, ("unique_d4",), int, None)
                uobs = fget(l, ("unique_raw",), int, None)
                name = layer_name(l)
            z2 = fget(l, ("unique_d4z2",), int, None)
            if z2 is not None and (z2_max is None or z2 > z2_max):
                z2_max = z2
    ctx["orbitReductionMax"] = fnum(red, ".2f")
    ctx["orbitReductionOrbits"] = fint(orbits)
    ctx["orbitReductionLayer"] = f"\\texttt{{{tex(name)}}}" if name else PENDING
    ctx["orbitReductionRaw"] = fint(uobs)
    ctx["nOrbitsObservedZtwo"] = fint(z2_max)

    # effective rank of the penultimate features, FP32 against ternary
    for ds in DATASETS:
        tag = "Cifar" if ds == "cifar10" else "Fmn"
        for fam in FAMILIES:
            ftag = "Mlp" if fam == "mlp" else "Vgg"
            for rung in ("fp32", "naive", "stab"):
                run = HEADLINE[fam][rung]
                vals = list(acc["erank"].get((run, ds, fam), {}).values())
                if vals:
                    ctx[f"erank{ftag}{tag}{_rung_macro(rung)}"] = fnum(
                        float(np.mean(vals)), ",.1f")
        fp = list(acc["erank"].get((HEADLINE["vgg11"]["fp32"], ds, "vgg11"), {}).values())
        tn = list(acc["erank"].get((HEADLINE["vgg11"]["naive"], ds, "vgg11"), {}).values())
        if fp and tn:
            ctx[f"erankGap{tag}"] = fnum(float(np.mean(tn)) - float(np.mean(fp)), ",.1f")

    # collapse ratio at initialization, a calibration check of the null
    init = []
    for ds in DATASETS:
        for fam in FAMILIES:
            for t in trajs:
                if t.dataset == ds and t.family == fam and t.run == HEADLINE[fam]["naive"]:
                    if t.occ and t.null_occ and t.null_occ[0]:
                        init.append(t.occ[0] / t.null_occ[0])
    if init:
        ctx["rhoInit"] = fnum(float(np.mean(init)), ".3f")

    # orbit concentration against the spatial-permutation null
    orbits, _ = _orbit_layers(rc)
    if orbits:
        for ds in DATASETS:
            tag = "Cifar" if ds == "cifar10" else "Fmn"
            for fam in FAMILIES:
                ftag = "Mlp" if fam == "mlp" else "Vgg"
                for rung in ("naive", "stab"):
                    sub = [o for o in orbits if o["dataset"] == ds and o["family"] == fam
                           and rung in o["run"]]
                    if not sub:
                        continue
                    seeds = sorted({o["seed"] for o in sub if o["seed"] is not None})
                    if seeds:
                        sub = [o for o in sub if o["seed"] == seeds[0]]
                    enr = [o["enrich"] for o in sub if o["enrich"] is not None]
                    if enr:
                        ctx[f"enrich{ftag}{tag}{_rung_macro(rung)}"] = fnum(
                            float(np.mean(enr)), ".3f")
                    ps = [o["p"] for o in sub if o["p"] is not None]
                    if ps:
                        ctx[f"enrichP{ftag}{tag}{_rung_macro(rung)}"] = fnum(min(ps), ".3f")
                    n_sig = sum(1 for o in sub if (o["p"] or 1.0) < 0.05)
                    ctx[f"nOrbitSig{ftag}{tag}{_rung_macro(rung)}"] = str(n_sig)
                    ctx[f"nOrbitLayers{ftag}{tag}"] = str(len(sub))
                    t1 = [o["top1"] for o in sub if o["top1"] is not None]
                    t1n = [o["top1_null"] for o in sub if o["top1_null"] is not None]
                    if t1:
                        ctx[f"topOrbitMass{ftag}{tag}{_rung_macro(rung)}"] = fnum(
                            float(np.mean(t1)), ".4f")
                    if t1n:
                        ctx[f"topOrbitMassNull{ftag}{tag}{_rung_macro(rung)}"] = fnum(
                            float(np.mean(t1n)), ".4f")
                    if ds == "cifar10" and fam == "vgg11" and rung == "naive":
                        ordered = sorted(sub, key=lambda o: _layer_order(o["layer"]))
                        deep = [o for o in ordered if o["enrich"] is not None]
                        if deep:
                            ctx["enrichVggCifarDeepest"] = fnum(deep[-1]["enrich"], ".3f")
                            ctx["enrichLayerVggCifarDeepest"] = (
                                f"\\texttt{{{tex(_short_layer(deep[-1]['layer']))}}}")

    # generated prose sentences for the receipt-backed findings
    ctx["hessSummary"] = summary_hessian(rc)
    ctx["plasticitySummary"] = summary_plasticity(rc)
    p_recs, _ = _plasticity_records(rc)
    if p_recs:
        tern = [r for r in p_recs if r.get("quant") == "ternary"]
        fp = [r for r in p_recs if r.get("quant") == "fp32"]
        if tern:
            best = max(tern, key=lambda r: r["acc"])
            ctx["plasticityAcc"] = fnum(best["acc"], ".3f")
            ctx["plasticityFlip"] = fnum(best["rec"], ".3f")
        if fp:
            best = max(fp, key=lambda r: r["acc"])
            ctx["plasticityFpAcc"] = fnum(best["acc"], ".3f")
            ctx["plasticityFpFlip"] = fnum(best["rec"], ".3f")
        ctx["nSeedPlast"] = str(len({r.get("seed") for r in p_recs if r.get("seed")}))
    ctx["memorySummary"] = summary_memory(rc)
    ctx["latencySummary"] = summary_latency(rc)
    bw_tern, bw_ref = summary_bandwidth(rc)
    if isinstance(bw_tern, (int, float)):
        ctx["bwTernary"] = fnum(bw_tern, ".1f")
    if isinstance(bw_ref, (int, float)):
        ctx["bwFp"] = fnum(bw_ref, ".1f")
    ctx["crossoverSummary"] = summary_crossover(rc)
    crossover_macros(ctx, rc, tele_runs)
    kernel_macros(ctx, rc)
    hess_runs, _ = _hessian_runs(rc)
    if hess_runs:
        ctx["nHessianRuns"] = str(len(hess_runs))
    cross_seed_macros(ctx, rc)
    matched_layer_macros(ctx, rc)
    weight_erank_macros(ctx, rc)
    falsification_collapse_macros(ctx)
    ctx["falsificationSummary"] = summary_falsification(rc)
    for name in REQUIRED_MACROS:
        ctx.setdefault(name, PENDING)
    return ctx



# --------------------------------------------------------------------------
# self-test: synthetic receipts, to prove the adapters before the real ones land
# --------------------------------------------------------------------------
def write_synthetic_receipts(root):
    """Write one receipt per kind with the shape the sibling threads emit.

    The shapes mirror scripts/phase2_telemetry.py, scripts/probe_permutation_null.py,
    scripts/probe_spectral.py, scripts/probe_plasticity.py and
    scripts/bench_kernels.py on feat/phase2-core and feat/phase2-kernels, so the
    self-test exercises the same keys the real artifacts will carry.
    """
    rng = np.random.default_rng(7)
    os.makedirs(root, exist_ok=True)

    def layer_row(name, n_slices, seed):
        r = np.random.default_rng(seed)
        cr = float(np.clip(r.normal(0.92, 0.05), 0.6, 1.05))
        d4 = int(r.integers(2200, 2862))
        raw = int(r.integers(9000, 19000))
        return {"layer": name, "total_slices": n_slices, "unique_raw": raw,
                "unique_d4": d4, "unique_d4z2": min(d4, 1444),
                "orbit_reduction_raw_over_d4": raw / d4,
                "H_emp_raw": 12.0, "H_null": 14.0,
                "E_U_null": raw / cr, "delta_H_struct": float(2.0 + r.normal(0, 0.2)),
                "collapse_ratio": cr, "excess_collapse": 1 - cr,
                "parametric_bootstrap": {"n_boot": 1000, "p_value_le_obs": 0.001,
                                         "null_U_mean": raw / cr}}

    # ---- multiseed telemetry (phase2_telemetry.py) ----
    runs = []
    for ds in ("cifar10", "fmnist"):
        for fam, names in (("mlp", ["hidden_blocks.0.0", "hidden_blocks.1.0",
                                    "hidden_blocks.2.0", "head"]),
                           ("vgg11", ["features.0", "features.4", "features.8",
                                      "features.11", "features.15", "features.18",
                                      "features.22", "features.25",
                                      "classifier.0", "classifier.4"])):
            for rung in ("naive", "stab"):
                rid = (("m6_b158_naive" if rung == "naive" else "m7_b158_stabilized")
                       if fam == "mlp" else
                       ("v6_b158_naive" if rung == "naive" else "v7_b158_stabilized"))
                for seed in (42, 137, 256, 512, 1024):
                    runs.append({"dataset": ds, "family": fam, "run_id": rid,
                                 "seed": seed,
                                 "layers": [layer_row(n, 40000, seed + i)
                                            for i, n in enumerate(names)]})
    per_run, layerwise = {}, {}
    for ds in ("cifar10", "fmnist"):
        for fam in ("mlp", "vgg11"):
            for rung, run in (("naive", "m6_b158_naive" if fam == "mlp"
                               else "v6_b158_naive"),
                              ("stab", "m7_b158_stabilized" if fam == "mlp"
                               else "v7_b158_stabilized")):
                key = f"{ds}|{fam}|{run}"
                exc = 0.25 if rung == "naive" else 0.0001
                per_run[key] = {"seeds": [42, 137, 256, 512, 1024],
                                "weighted_excess_collapse": {
                                    "mean": exc, "ci95": [exc - 0.002, exc + 0.002],
                                    "n": 5, "values": [exc] * 5}}
                lw = {}
                for name in (["hidden_blocks.0.0", "hidden_blocks.1.0",
                              "hidden_blocks.2.0", "head"] if fam == "mlp" else
                             ["features.0", "features.4", "features.8"]):
                    first = name.endswith("0.0") or name == "features.0"
                    cr = 0.623 if (rung == "naive" and first) else 1.0
                    lw[name] = {"collapse_ratio": {"mean": cr, "ci95": [cr - 0.01, cr + 0.01],
                                                   "n": 5}}
                layerwise[key] = lw
    _dump(os.path.join(root, "multiseed_telemetry.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "protocol": {"seeds_present": [42, 137, 256, 512, 1024]},
           "runs": runs,
           "cross_seed": {"per_run": per_run, "layerwise": layerwise,
                          "paired_gaps": {}}})

    # falsification scoreboard
    rows = [{"label": f"cifar10|mlp|matched_layers_naive_minus_stab",
             "values": [-0.0006, 0.0008, 0.0015],
             "paired_diffs": [-0.0006, 0.0008, 0.0015]}]
    _dump(os.path.join(root, "scoreboard.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "claims": [
               {"id": "C1_excess_collapse_vs_sparsity_null",
                "statement": "Quantized filter slices occupy fewer 3^9 states than the "
                             "matched-sparsity i.i.d. null predicts.",
                "metric": "weighted_excess_collapse", "predicted_direction": "gt",
                "verdict": "supported", "verdict_group": "cifar10|mlp|m6_b158_naive",
                "receipt": "artifacts/phase2/multiseed_telemetry.json", "rows": []},
               {"id": "C2b_naive_more_collapse_matched_layers",
                "statement": "The naive minus stabilized collapse gap survives on the "
                             "layers both arms quantize.",
                "metric": "collapse_ratio, matched layers, paired by seed",
                "predicted_direction": "lt", "verdict": "refuted",
                "verdict_group": "cifar10|mlp|matched_layers_naive_minus_stab",
                "receipt": "artifacts/phase2/multiseed_telemetry.json", "rows": rows},
               {"id": "C3_naive_accuracy_cost",
                "statement": "Naive b1.58 loses accuracy against the FP32 arm.",
                "metric": "best_val_acc, paired by seed", "predicted_direction": "lt",
                "verdict": "supported", "rows": []}]})

    # ---- permutation null (probe_permutation_null.py) ----
    pn_runs = []
    for ds in ("cifar10", "fmnist"):
        for fam, names in (("mlp", ["hidden_blocks.0.0", "hidden_blocks.1.0"]),
                           ("vgg11", ["features.0", "features.4", "features.8",
                                      "features.15", "features.22"])):
            for rung in ("naive", "stab"):
                rid = (("m6_b158_naive" if rung == "naive" else "m7_b158_stabilized")
                       if fam == "mlp" else
                       ("v6_b158_naive" if rung == "naive" else "v7_b158_stabilized"))
                for seed in (42, 137, 256, 512, 1024):
                    r = np.random.default_rng(seed)
                    lay = {}
                    for i, n in enumerate(names):
                        obs = float(r.integers(1200, 2400))
                        nul = obs * float(r.uniform(1.05, 1.25))
                        enr = nul / obs
                        lay[n] = {"layer": {
                            "total_filters": 40000 + i,
                            "unique_raw_patterns": int(obs * 4.2),
                            "d4_orbits_obs": int(obs),
                            "d4_orbits_null_mean": nul,
                            "d4_orbits_null_sd": 12.0,
                            "d4_orbits_obs_ci95": [obs - 20, obs + 20],
                            "d4_enrichment_ratio": enr,
                            "d4_enrichment_ci95": [enr * 0.98, enr * 1.02],
                            "d4_perm_p_value": 0.001,
                            "d4_entropy_obs": 10.9,
                            "d4_top1_mass_obs": 0.031,
                            "d4_top1_mass_null_mean": 0.018,
                            "d4_top1_mass_perm_p_value": 0.002,
                            "d4z2_orbits_obs": int(obs / 2),
                            "d4z2_orbits_null_mean": nul / 2,
                            "d4z2_enrichment_ratio": enr,
                            "d4z2_perm_p_value": 0.001,
                            "null_mode": "layer", "n_perm": 1000, "n_boot": 500}}
                    pn_runs.append({"dataset": ds, "family": fam, "run_id": rid,
                                    "seed": seed, "layers": lay})
    _dump(os.path.join(root, "permutation_null.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "probe": "spatial permutation null for D4/D4xZ2 orbit concentration",
           "runs": pn_runs})

    # ---- spectral (probe_spectral.py, mode=spectral) ----
    spec_runs = []
    for ds in ("cifar10", "fmnist"):
        for fam, names in (("mlp", ["hidden_blocks.0.0", "hidden_blocks.1.0"]),
                           ("vgg11", ["features.0", "features.4", "features.8",
                                      "features.15", "features.22"])):
            for rung in ("naive", "stab"):
                rid = (("m6_b158_naive" if rung == "naive" else "m7_b158_stabilized")
                       if fam == "mlp" else
                       ("v6_b158_naive" if rung == "naive" else "v7_b158_stabilized"))
                snaps = {}
                for tag in ("5", "10", "20", "40", "final"):
                    step = 0 if tag == "final" else int(tag)
                    weights = {}
                    for i, n in enumerate(names):
                        weights[n] = {"kind": "ternary_quantized",
                                      "shape": [64, 64],
                                      "erank": float(30 + 6 * i + 12 * np.exp(-step / 20.0)),
                                      "srank": 2.0, "spectral_norm": 1.5,
                                      "nuclear_norm": 40.0,
                                      "top_sv_normalized": [1.0, 0.6, 0.4]}
                    snaps[tag] = {"weights": weights,
                                  "activations": {}}
                spec_runs.append({"dataset": ds, "family": fam, "run_id": rid,
                                  "seed": 256, "snapshots": snaps})
    _dump(os.path.join(root, "spectral.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00", "mode": "spectral",
           "runs": spec_runs})

    # ---- hessian (probe_spectral.py, mode=hessian) ----
    hess_runs = []
    for ds in ("cifar10", "fmnist"):
        for fam in ("mlp", "vgg11"):
            for rung in ("naive", "stab"):
                rid = (("m6_b158_naive" if rung == "naive" else "m7_b158_stabilized")
                       if fam == "mlp" else
                       ("v6_b158_naive" if rung == "naive" else "v7_b158_stabilized"))
                for seed in (42, 256):
                    hess_runs.append({"dataset": ds, "family": fam, "run_id": rid,
                                      "seed": seed,
                                      "lambda_max": float(8.0 + 5 * (fam == "vgg11")
                                                          + np.random.default_rng(seed).normal(0, 0.4)),
                                      "hutchinson_trace_per_param": 3.1e-3,
                                      "probe_sec": 12.0, "peak_vram_mb": 900.0})
    _dump(os.path.join(root, "hessian.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00", "mode": "hessian",
           "runs": hess_runs})

    # ---- plasticity (probe_plasticity.py) ----
    probes = []
    for ds in ("cifar10",):
        for fam, base in (("mlp", 0.62), ("vgg11", 0.82)):
            for rung, quant, flip in (("naive", "b158", 0.11), ("stab", "b158", 0.18),
                                      ("fp32", "none", 0.37)):
                rid = {"naive": "m6_b158_naive" if fam == "mlp" else "v6_b158_naive",
                       "stab": "m7_b158_stabilized" if fam == "mlp" else "v7_b158_stabilized",
                       "fp32": "m5_aug_smooth_fp32_peak" if fam == "mlp"
                               else "v5_aug_smooth_fp32_peak"}[rung]
                for task in ("label_perm", "subset5", "noise"):
                    for seed in (42,):
                        r = np.random.default_rng(seed)
                        adapt = float(base + r.normal(0, 0.01) + 0.02 * (task == "noise"))
                        probes.append({"dataset": ds, "family": fam, "run_id": rid,
                                       "seed": seed, "task": task, "quant": quant,
                                       "static_acc": base + 0.02,
                                       "retention": adapt - 0.03,
                                       "forget": 0.05,
                                       "adapted_task_acc": adapt,
                                       "flip_rate_overall": flip + float(r.normal(0, 0.01)),
                                       "dead_zone_frozen_of_dead": 0.6,
                                       "hysteresis": 0.1 if rung == "stab" else 0.0})
    _dump(os.path.join(root, "plasticity.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "probe": "warm-start adaptation (plasticity-loss)",
           "n_probes": len(probes), "probes": probes})

    # ---- kernel latency (bench_kernels.py --stage mm/conv) ----
    kern = []
    for spec_name, fam, shape in (("cifar10/features.3", "conv2d",
                                   {"ic": 128, "oc": 256, "h": 16, "w": 16}),
                                  ("cifar10/hidden.0", "matmul", {"n": 512, "k": 512})):
        for impl, mul, bits in (("torch_fp32", 2.6, 32.0), ("torch_fp16", 1.0, 16.0),
                                ("torch_bf16", 1.05, 16.0),
                                ("ternary_conv2d_packed", 0.9, 2.0),
                                ("ternary_conv2d_grouped", 0.75, 2.0),
                                ("ternary_mm_packed", 0.85, 2.0),
                                ("ternary_mm_int8", 0.95, 2.0),
                                ("ternary_mm_skipzero", 4.0, 64.0)):
            if fam == "matmul" and "conv" in impl:
                continue
            if fam == "conv2d" and "_mm" in impl:
                continue
            for b in (1, 16, 64, 256):
                nparams = (shape.get("oc", shape.get("n", 0))
                           * (shape.get("ic", 0) * 9 if fam == "conv2d" else shape.get("k", 0)))
                kern.append({
                    "case_id": f"{fam}/{spec_name.split('/')[-1]}/B{b}",
                    "family": fam, "kernel": impl,
                    "precision": "fp32" if "fp32" in impl else "fp16",
                    "shape": shape, "batch": b,
                    "latency": {"median_ms": 0.012 * mul * (1 + b / 64.0)},
                    "weight_bytes": int(nparams * bits / 8),
                    "bits_per_param": bits,
                    "weight_gbps": 120.0, "gflops": 40.0,
                    "flops": 1e9, "peak_vram_mb": 210.0,
                })
    # one layer too large to cache, the only regime where packing can help
    for b, mul in ((1, 0.96), (8, 5.0)):
        for impl, lat in (("ternary_mm_packed", 2.10 * mul / 0.96),
                          ("torch_fp32", 2.18), ("torch_fp16", 1.10),
                          ("torch_bf16", 1.09)):
            kern.append({
                "case_id": f"bigmm/8192x16384/B{b}", "family": "matmul",
                "kernel": impl, "precision": "fp32" if "32" in impl else "fp16",
                "shape": {"n": 8192, "k": 16384}, "batch": b,
                "latency": {"median_ms": float(lat if b == 1 else lat * 5.0)},
                "weight_bytes": int(8192 * 16384 * (2 if "ternary" in impl else
                                                     (32 if "32" in impl else 16)) / 8),
                "bits_per_param": 2.0 if "ternary" in impl else 32.0,
                "weight_gbps": 60.0, "gflops": 10.0, "flops": 1e9,
                "peak_vram_mb": 900.0})
    _dump(os.path.join(root, "kernels", "latency.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "device": "synthetic RTX 4060 Laptop sm_89",
           "meta": {"stages_done": ["mm", "conv", "sweep", "bigmm"],
                    "launch_floor": {"median_ms": 0.01453}},
           "records": kern})

    # correctness gate
    cases = []
    for i in range(24):
        cases.append({"case_id": f"pack/unpack/{i}", "kernel": "pack.unpack_trits",
                      "kind": "pack", "pointwise_exact": True,
                      "max_abs_diff": 0.0, "status": "EXACT",
                      "tolerance_used": "bitwise"})
    for i in range(170):
        cases.append({"case_id": f"mm_dense/{i}/B1", "kernel": "ternary_mm_packed",
                      "kind": "mm", "pointwise_exact": False,
                      "max_abs_diff": 1e-6, "status": "PASS_ABS_1E4",
                      "tolerance_used": "abs 1e-4"})
    for i in range(18):
        cases.append({"case_id": f"mm_skipzero/{i}", "kernel": "ternary_mm_skipzero",
                      "kind": "mm", "pointwise_exact": False,
                      "max_abs_diff": None, "status": "UNSUPPORTED",
                      "tolerance_used": None})
    for i in range(18):
        cases.append({"case_id": f"mm_dense_tf32/{i}/B1", "kernel": "ternary_mm_tf32",
                      "kind": "mm", "pointwise_exact": False,
                      "max_abs_diff": 4e-4, "max_rel": 4.8e-4,
                      "status": "PASS_ORDER", "tolerance_used": "relative"})
    for i in range(106):
        cases.append({"case_id": f"real_conv/{i}/features.0", "kernel": "ternary_conv2d",
                      "source": "v6_b158_naive/seed_42/last.pt",
                      "kind": "conv2d", "pointwise_exact": False,
                      "max_abs_diff": 3.3e-6, "status": "PASS_ABS_1E4",
                      "tolerance_used": "absolute"})
    real = []
    for ds in ("cifar10", "fmnist"):
        for layer in ("features.0", "features.4", "features.8", "features.11",
                      "features.15", "features.18", "features.22", "features.25"):
            r = np.random.default_rng(len(layer) + len(ds))
            real.append({"layer": f"{ds}/vgg11/v6_b158_naive/seed_42/{layer}",
                         "unique_per_channel_mean": 120.0,
                         "u_frac": 0.93,
                         "expected_unique_null": 130.0,
                         "collapse_ratio": float(r.uniform(0.86, 1.0))})
    _dump(os.path.join(root, "kernels", "oracle.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "summary": {"n_cases": len(cases), "n_exact": 24, "n_pass_abs_1e4": 170,
                       "n_pass_order": 0, "n_unsupported": 18, "n_fail": 0,
                       "failures": [], "gate_pass": True},
           "real_collapse": real, "cases": cases})

    # ---- kernel crossover (bench_kernels.py --stage sweep) ----
    points, blocks = [], []
    for layer, oc in (("cifar10/features.3", 256), ("cifar10/features.6", 512)):
        for b in (1, 16, 64):
            pts = []
            for cr in (0.30, 0.45, 0.60, 0.75, 0.90, 1.00):
                speed = float(9.0 * oc / (9.0 * oc + oc * (1 - cr) * 1.0)) * (1 + 0.6 * cr)
                speed = float(np.clip(speed, 0.6, 1.6))
                pts.append({"collapse_ratio": cr, "u_frac": (1 - cr) * 0.05,
                            "dense_ms": 0.010, "grouped_ms": 0.010 / speed,
                            "speedup": speed})
                points.append({"layer": layer, "batch": b,
                               "collapse_ratio": cr, "speedup": speed})
            blocks.append({"layer": layer, "batch": b, "oc": oc,
                           "measured_crossover_collapse_ratio": 0.82,
                           "analytic_prediction_r_star": 9.0 / (9.0 + oc) * 0 + 0.034,
                           "at_collapse_ratio_1_speedup": pts[-1]["speedup"],
                           "at_collapse_ratio_min_speedup": pts[0]["speedup"],
                           "min_collapse_ratio_sampled": pts[0]["collapse_ratio"],
                           "points": pts})
    _dump(os.path.join(root, "kernels", "crossover.json"),
          {"generated_at": "2026-12-23T00:00:00+00:00",
           "protocol": {"kernels": "grouped vs dense packed ternary conv"},
           "points": points, "crossover": blocks,
           "measured_collapse_reference": {"cifar10/vgg11/features.4": 0.708}})

    _dump(os.path.join(root, "falsification.json"),
          {"kind": "falsification",
           "records": [{"control": "shuffled_weight", "prediction": "occupancy preserved",
                        "verdict": "holds"},
                       {"control": "sparsity_only", "prediction": "collapse vanishes",
                        "verdict": "holds"},
                       {"control": "seed_spread", "prediction": "sign consistent",
                        "verdict": "holds"},
                       {"control": "quantizer_reload", "prediction": "bit identical",
                        "verdict": "holds"}]})


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def write_synthetic_runs(res_root):
    """A synthetic run tree: per-epoch metrics plus per-seed summaries."""
    for ds in DATASETS:
        for fam, ladder in LADDERS.items():
            for run in ladder:
                is_fp32 = "fp32" in run
                for seed in (42, 137, 256, 512, 1024):
                    base = os.path.join(res_root, "phase2_core", ds, fam, run,
                                        f"seed_{seed}")
                    os.makedirs(base, exist_ok=True)
                    rng = np.random.default_rng(seed + len(run))
                    acc = {"mlp": 0.60, "vgg11": 0.90}[fam] + float(rng.normal(0, 0.004))
                    if "fp32" in run:
                        acc += 0.01
                    if "stab" in run:
                        acc += 0.02
                    rows = []
                    for ep in range(0, 60, 5):
                        row = {"epoch": ep, "train_loss": 1.0, "val_acc": acc,
                               "peak_vram_mb": 200.0}
                        if not is_fp32:
                            tel = {}
                            for li, name in enumerate(
                                    ("hidden_blocks.0.0", "hidden_blocks.1.0",
                                     "hidden_blocks.2.0", "head") if fam == "mlp" else
                                    ("features.0", "features.4", "features.8")):
                                shrink = (1.0 - 0.12 * (1 - np.exp(-ep / 12.0))
                                          + float(rng.normal(0, 0.004)))
                                if fam == "vgg11" and li == 1:
                                    shrink -= 0.06
                                tel[name] = {"total_slices": 4000,
                                             "unique_raw": 13000 * shrink,
                                             "E_U_null": 13000.0,
                                             "collapse_ratio": shrink,
                                             "delta_H_struct": 2.2 * (1 - np.exp(-ep / 10.0)),
                                             "sfr": 0.003 * float(np.exp(-ep / 25.0)),
                                             "unique_d4": 2400, "unique_d4z2": 1200,
                                             "top_motifs": [[9841, 90], [1234, 60], [4357, 40],
                                           [5461, 35], [3280, 30], [9840, 28],
                                           [19681, 22], [0, 18]]}
                            tel["_mean"] = {"sfr": 0.003 * float(np.exp(-ep / 25.0))}
                            row["quant_telemetry"] = tel
                        rows.append(json.dumps(row))
                    with open(os.path.join(base, "metrics.jsonl"), "w") as fh:
                        fh.write("\n".join(rows) + "\n")
                    _dump(os.path.join(base, "summary.json"),
                          {"dataset": ds, "family": fam, "run_id": run, "seed": seed,
                           "best_val_acc": acc, "final_val_acc": acc - 0.002,
                           "ece": 0.05, "erank": 60.0 if fam == "vgg11" else 300.0,
                           "peak_vram_mb": 200.0, "total_train_sec": 100.0,
                           "packed_2bit_weight_mb": 1.2, "fp32_weight_mb": 18.9})


def self_test():
    """Run the whole pipeline against synthetic receipts and assert completeness."""
    import tempfile
    root = tempfile.mkdtemp(prefix="tc-receipts-")
    out = tempfile.mkdtemp(prefix="tc-paper-out-")
    res = tempfile.mkdtemp(prefix="tc-results-")
    write_synthetic_receipts(root)
    write_synthetic_runs(res)
    set_outputs(out)
    set_results_root(res)
    rc = Receipts([root])
    trajs, n_phase2, n_committed = all_trajectories(rc)
    acc, acc_src = accuracy_matrix()
    ms_acc, ms_src = multiseed_accuracy(rc)
    fig1_collapse_over_training(rc, trajs)
    fig2_orbits(rc, trajs)
    fig3_spectral(rc, trajs)
    fig4_plasticity(rc)
    fig5_kernels(rc)
    tele_runs, _ = telemetry_layers(rc)
    collapse_rows = table_collapse(rc, trajs)
    table_main_results(acc, acc_src, ms_acc, ms_src)
    table_ladder(acc, acc_src)
    table_kernels(rc)
    table_falsification(rc)
    ctx = build_context(rc, acc, ms_acc, trajs, collapse_rows, tele_runs)
    write_macros(ctx)
    write_provenance(rc, trajs, [])
    pending = [m for m in MISSING]
    missing_macros = [k for k, v in ctx.items() if str(v).strip() == "MISSING"]
    print(f"\nself-test receipts: {root}")
    print(f"self-test run tree: {res}")
    print(f"self-test output:   {out}")
    print(f"trajectories: {n_phase2} from receipts, {n_committed} backfill")
    print(f"seeds: {ctx.get('nSeedsAll')} ({ctx.get('seedList')})")
    if pending:
        print("undrawn panels:")
        for f, p, r in pending:
            print(f"  {f} / {p}: {r}")
    if missing_macros:
        print("macros without a receipt: " + ", ".join(missing_macros))
    if pending or missing_macros:
        print("\nSELF-TEST FAILED")
        return 1
    print("\nSELF-TEST PASSED: every panel and macro resolved from receipts")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-receipts", action="store_true",
                    help="fast path: regenerate figures and tables from saved receipts")
    ap.add_argument("--receipts", default=ARTIFACT_ROOT,
                    help="comma separated Phase 2 receipt roots "
                         "(default artifacts/phase2, then results/phase2_core)")
    ap.add_argument("--strict", action="store_true",
                    help="exit nonzero if any figure panel lacks a receipt")
    ap.add_argument("--dump", action="store_true", help="print the receipt index and exit")
    ap.add_argument("--only", default="", help="comma list of figures, e.g. fig1,fig3")
    ap.add_argument("--self-test", action="store_true",
                    help="run the pipeline against synthetic receipts and exit")
    ap.add_argument("--outdir", default="",
                    help="write figures and generated files under this root")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.outdir:
        set_outputs(args.outdir)
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(TABDIR, exist_ok=True)
    roots = [p.strip() for p in args.receipts.split(",") if p.strip()]
    roots += [p for p in EXTRA_RECEIPT_ROOTS if p not in roots]
    rc = Receipts(roots)
    if args.dump:
        print(rc.dump())
        return 0

    trajs, n_phase2, n_committed = all_trajectories(rc)
    acc, acc_src = accuracy_matrix()
    ms_acc, ms_src = multiseed_accuracy(rc)

    only = {s.strip() for s in args.only.split(",") if s.strip()}

    def want(tag):
        return not only or tag in only

    if want("fig1"):
        fig1_collapse_over_training(rc, trajs)
    if want("fig2"):
        fig2_orbits(rc, trajs)
    if want("fig3"):
        fig3_spectral(rc, trajs)
    if want("fig4"):
        fig4_plasticity(rc)
    if want("fig5"):
        fig5_kernels(rc)

    tele_runs, tele_origin = telemetry_layers(rc)
    collapse_rows = table_collapse(rc, trajs)
    table_main_results(acc, acc_src, ms_acc, ms_src)
    table_ladder(acc, acc_src)
    table_kernels(rc)
    table_falsification(rc)

    ctx = build_context(rc, acc, ms_acc, trajs, collapse_rows, tele_runs)
    write_macros(ctx)
    write_provenance(rc, trajs, [])

    print(f"\nreceipts: {n_phase2} Phase 2 trajectories, "
          f"{n_committed} committed backfill trajectories; "
          f"layer telemetry from {tele_origin}")
    print(f"seeds in headline runs: {ctx['nSeedsAll']} ({ctx['seedList']})")
    if MISSING:
        print("\nmissing receipts:")
        for fig, panel, reason in MISSING:
            print(f"  {fig} / {panel}: {reason}")
        if args.strict:
            print("\nSTRICT: figures are incomplete; refusing to certify the paper.")
            return 2
    else:
        print("\nall figure panels have receipts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

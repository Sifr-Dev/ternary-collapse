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
RESULTS_ROOT = os.path.join(REPO, "results")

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


def fnum(x, spec=".4f", math=False):
    """Format a receipt number, or the audit marker when it is absent."""
    if x is None or _isnan(x):
        return "\\text{MISSING}" if math else "MISSING"
    return format(float(x), spec)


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
    ("kernels", ("kernel", "bench")),
    ("orbits", ("orbit", "motif", "d4")),
    ("hessian", ("hessian", "curvature", "eigen")),
    ("spectral", ("spectral", "erank", "rank", "flip")),
    ("plasticity", ("plastic", "shift", "adapt")),
    ("falsification", ("falsif", "control", "ablat")),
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
    return "unknown"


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
    for path in sorted(glob.glob(os.path.join(RESULTS_ROOT, "*", "*", "*", "seed_*",
                                              "metrics.jsonl"))):
        parts = path.split(os.sep)
        dataset, family, run = parts[-5], parts[-4], parts[-3]
        seed = int(parts[-2].split("_")[1])
        if datasets and dataset not in datasets:
            continue
        if families and family not in families:
            continue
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
    out = []
    for t in trajs:
        if t.dataset in datasets and t.family in families and t.source:
            tag = f"{t.source} (seed {t.seed})"
            if tag not in out:
                out.append(tag)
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


def _orbit_payload(rc):
    """Orbit histogram and gallery records from the Phase 2 orbit receipt."""
    entry = rc.first("orbits")
    if not entry:
        return None, None
    data = entry["data"]
    hist = None
    for key in ("orbit_hist", "orbits", "orbit_mass", "histogram", "bins"):
        cand = data.get(key) if isinstance(data, dict) else None
        if isinstance(cand, list) and cand:
            hist = cand
            break
    gallery = None
    for key in ("top_orbits", "gallery", "archetypes", "top_motifs"):
        cand = data.get(key) if isinstance(data, dict) else None
        if isinstance(cand, list) and cand:
            gallery = cand
            break
    return hist, (gallery, entry["rel"])


def _top_motif_gallery(trajs):
    """Fallback gallery: final-epoch top D4 orbits of the naive b1.58 headline run.

    BitConv2d is preferred because a 3x3 slice there is a native kernel; the
    dense BitLinear slices are a chunked fallback. Uniform orbits (all nine
    entries equal or all zero) carry no shape information and are dropped
    unless they are all that exists.
    """
    pooled = {}
    sources = []
    for fam in ("vgg11", "mlp"):
        rid = HEADLINE[fam]["naive"]
        for ds in DATASETS:
            path = os.path.join(RESULTS_ROOT, ds, fam, rid, "seed_42", "metrics.jsonl")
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
    hist, gallery = _orbit_payload(rc)
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 0.92, 0.92],
                          hspace=0.62, wspace=0.32)

    ax_r = fig.add_subplot(gs[0, :2])
    drawn = False
    if hist:
        emp = _hist_curve(hist, "empirical")
        nul = _hist_curve(hist, "null")
        if emp is not None:
            ax_r.plot(emp[0], emp[1], color=C_TERNARY, lw=1.6,
                      label="empirical ternary filters")
            drawn = True
        if nul is not None:
            ax_r.plot(nul[0], nul[1], color=C_NULL, lw=1.4, ls="--",
                      label="spatial-permutation null")
            drawn = True
        ax_r.set_xscale("log")
        ax_r.set_yscale("log")
        ax_r.set_xlabel("D4 orbit rank")
        ax_r.set_ylabel("orbit mass (share)")
        ax_r.set_title("(a) D4 orbit mass, empirical versus permutation null", loc="left")
        ax_r.legend()
        SOURCES["Fig. 2"] = [gallery[1]] if gallery and gallery[1] else []
    Panel("Fig. 2", "orbit mass", ax_r, None if drawn else "no D4 orbit receipt")

    ax_c = fig.add_subplot(gs[0, 2:])
    if drawn and hist:
        emp = _hist_curve(hist, "empirical")
        nul = _hist_curve(hist, "null")
        if emp is not None and nul is not None:
            m = min(len(emp[0]), len(nul[0]))
            ax_c.plot(np.arange(1, m + 1), np.asarray(emp[1][:m]) / np.maximum(nul[1][:m], 1e-12),
                      color=C_ACCENT, lw=1.5)
            ax_c.axhline(1.0, color=C_NULL, lw=0.9, ls=":")
            ax_c.set_xscale("log")
            ax_c.set_xlabel("D4 orbit rank")
            ax_c.set_ylabel("empirical / null mass")
            ax_c.set_title("(b) orbit concentration excess over the null", loc="left")
            Panel("Fig. 2", "concentration excess", ax_c)
        else:
            Panel("Fig. 2", "concentration excess", ax_c, "null histogram absent")
    else:
        Panel("Fig. 2", "concentration excess", ax_c, "no D4 orbit receipt")

    cards = []
    if gallery and isinstance(gallery[0], list) and gallery[0] and isinstance(gallery[0][0], dict):
        for item in gallery[0][:8]:
            grid = dig(item, "grid", "pattern", "matrix")
            share = fget(item, ("share", "mass", "freq", "count"), float, None)
            oid = fget(item, ("orbit_id", "orbit", "id", "motif_id"), int, None)
            if grid is not None:
                cards.append({"grid": np.asarray(grid, dtype=int), "share": share,
                              "id": oid})
    if not cards:
        cards = [{"grid": np.asarray(c["grid"], dtype=int), "share": c["share"],
                  "id": c["orbit_id"]} for c in _top_motif_gallery(trajs)]
        srcs = sorted({c.get("source") for c in _top_motif_gallery(trajs)
                       if c.get("source")})
        if srcs:
            SOURCES["Fig. 2"] = srcs
    for i in range(8):
        r, c = (1 + i // 4, i % 4)
        ax = fig.add_subplot(gs[r, c])
        if i < len(cards):
            _draw_filter(ax, cards[i])
        else:
            Panel("Fig. 2", f"gallery cell {i + 1}", ax, "no learned orbit gallery")
    save_fig(fig, "fig2_d4_orbits")


def _hist_curve(hist, which):
    """(ranks, mass) curve of one wave from an orbit histogram receipt."""
    rows = [r for r in hist if isinstance(r, dict)
            and str(dig(r, "wave", "kind", "series", "source") or "").lower().startswith(
                which[:4])]
    if not rows:
        rows = hist if which == "empirical" else []
    pairs = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        rank = fget(r, ("rank", "orbit_rank", "k"), int, None)
        mass = fget(r, ("mass", "share", "count", "freq", "occupancy", "n"), float, None)
        if mass is None:
            continue
        pairs.append((rank if rank is not None else -1, mass))
    if not pairs:
        return None
    pairs.sort(key=lambda p: (-p[1], p[0]))
    mass = np.asarray([p[1] for p in pairs], dtype=float)
    if mass.max() > 1.0:
        mass = mass / mass.sum()
    return np.arange(1, len(mass) + 1), mass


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
# Figure 3: spectral geometry and curvature trajectories
# --------------------------------------------------------------------------
def _layer_series(rc):
    """Per-layer trajectory records: {key: {layer: (epochs, values)}}."""
    rows, notes = rc.records("spectral", "hessian")
    out = {}
    for r in rows:
        layer = dig(r, "layer", "module", "name")
        if layer is None:
            continue
        epoch = fget(r, ("epoch", "step"), float, None)
        for key, paths in (
            ("erank", ("erank", "effective_rank", "erank_raw")),
            ("hess", ("top_eigenvalue", "hessian_top_eigenvalue", "lambda_max",
                      "hessian.top_eigenvalue")),
            ("flip", ("flip_rate", "sfr", "sign_flip_rate")),
        ):
            val = fget(r, paths, float, None)
            if val is None:
                continue
            slot = out.setdefault(key, {}).setdefault(str(layer), ([], []))
            slot[0].append(epoch if epoch is not None else len(slot[0]))
            slot[1].append(val)
    return out, notes


def fig3_spectral(rc, trajs):
    plt = setup_style()
    series, notes = _layer_series(rc)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))

    ax = axes[0]
    if series.get("erank"):
        for layer, (xs, ys) in _pick_layers(series["erank"]):
            ax.plot(xs, ys, lw=1.3, marker="o", markersize=2.5, label=layer)
        ax.set_xlabel("epoch")
        ax.set_ylabel("effective rank")
        ax.set_title("(a) spectral geometry", loc="left")
        ax.legend(fontsize=6)
        Panel("Fig. 3", "effective rank", ax)
    else:
        Panel("Fig. 3", "effective rank", ax, "no spectral receipt")

    ax = axes[1]
    if series.get("hess"):
        layers = sorted(series["hess"])
        vals = [np.mean(series["hess"][l][1]) for l in layers]
        order = np.argsort(layers)
        ax.plot(np.arange(len(layers)), [vals[i] for i in order], marker="o",
                color=C_ACCENT, lw=1.3)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(layers)))
        ax.set_xticklabels([layers[i] for i in order], rotation=45, ha="right",
                           fontsize=6)
        ax.set_ylabel("top Hessian eigenvalue")
        ax.set_title("(b) curvature by depth", loc="left")
        Panel("Fig. 3", "top Hessian eigenvalue", ax)
    else:
        Panel("Fig. 3", "top Hessian eigenvalue", ax, "no Hessian receipt")

    ax = axes[2]
    drawn = False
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
            ax.plot(t.epochs, flip, lw=1.3, ls="-" if ds == "cifar10" else "--",
                    color=C_CIFAR if fam == "vgg11" else C_FMNIST,
                    label=f"{FAM_LABEL[fam]}, {DS_LABEL[ds]}")
            drawn = True
    if drawn:
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("sign-flip rate")
        ax.set_title("(c) latent flip rate", loc="left")
        ax.legend(fontsize=6)
        Panel("Fig. 3", "flip rate", ax)
    else:
        Panel("Fig. 3", "flip rate", ax, "no flip-rate telemetry")
    SOURCES["Fig. 3"] = notes + _sources_of(
        [t for t in trajs if t.family in FAMILIES], DATASETS, FAMILIES)
    fig.tight_layout()
    save_fig(fig, "fig3_spectral_curvature")


def _pick_layers(slot, limit=6):
    """Up to `limit` layers, evenly spaced in the module ordering."""
    names = sorted(slot)
    if len(names) > limit:
        idx = np.linspace(0, len(names) - 1, limit).round().astype(int)
        names = [names[i] for i in idx]
    return [(n, slot[n]) for n in names]


# --------------------------------------------------------------------------
# Figure 4: accuracy versus plasticity-loss frontier
# --------------------------------------------------------------------------
def _plasticity_records(rc):
    rows, notes = rc.records("plasticity")
    out = []
    for r in rows:
        method = dig(r, "method", "impl", "label", "quant", "variant", "name")
        fam = dig(r, "family", "arch", "architecture")
        acc = fget(r, ("adapt_acc", "after_shift_acc", "shift_acc", "accuracy",
                       "post_shift_accuracy"), float, None)
        rec = fget(r, ("flip_recovery", "recovery", "flip_rate_recovery",
                       "recovered_flip_rate", "delta_flip"), float, None)
        base = fget(r, ("base_acc", "pretrain_acc", "clean_acc"), float, None)
        if acc is None or rec is None:
            continue
        out.append({"method": str(method or "?"), "family": str(fam or "?"),
                    "acc": acc, "rec": rec, "base": base})
    return out, notes


def fig4_plasticity(rc):
    plt = setup_style()
    recs, notes = _plasticity_records(rc)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    if not recs:
        Panel("Fig. 4", "frontier", ax, "no plasticity receipt")
    else:
        marker = {"mlp": "o", "vgg11": "s"}
        colour = {"ternary": C_TERNARY, "fp32": C_FP32, "b158": C_TERNARY,
                  "1.58": C_TERNARY, "full": C_FP32, "fp": C_FP32}
        groups = {}
        for r in recs:
            key = (r["method"].lower(), r["family"].lower())
            groups.setdefault(key, []).append(r)
        for (method, fam), items in sorted(groups.items()):
            xs = [i["rec"] for i in items]
            ys = [i["acc"] for i in items]
            col = next((v for k, v in colour.items() if k in method), C_ACCENT)
            ax.scatter(xs, ys, marker=marker.get(fam, "d"), s=34, alpha=0.85,
                       color=col, edgecolor="white", linewidth=0.4,
                       label=f"{method} / {FAM_LABEL.get(fam, fam)}")
            if len(items) > 1:
                ax.plot(xs, ys, color=col, lw=0.7, alpha=0.5, ls=":")
        ax.set_xlabel("flip-rate recovery under shift")
        ax.set_ylabel("adaptation accuracy")
        ax.legend(fontsize=6, ncol=1)
        ax.set_title("Accuracy versus plasticity-loss frontier", loc="left")
        Panel("Fig. 4", "frontier", ax)
    SOURCES["Fig. 4"] = notes
    fig.tight_layout()
    save_fig(fig, "fig4_plasticity_frontier")


# --------------------------------------------------------------------------
# Figure 5: packed ternary kernel performance
# --------------------------------------------------------------------------
IMPL_COLOUR = {"packed": C_TERNARY, "ternary": C_TERNARY, "triton": C_TERNARY,
               "cuda": C_ACCENT, "fp16": C_CIFAR, "half": C_CIFAR,
               "fp32": C_FP32, "float": C_FP32}


def _impl_colour(name):
    low = str(name).lower()
    for key, col in IMPL_COLOUR.items():
        if key in low:
            return col
    return C_ACCENT


def _kernel_records(rc):
    entry = rc.first("kernels")
    if not entry:
        return [], None
    recs, path = find_records(entry["data"])
    out = []
    for r in (recs or []):
        if not isinstance(r, dict):
            continue
        impl = dig(r, "impl", "implementation", "kernel", "variant", "backend", "name")
        batch = fget(r, ("batch", "batch_size", "bs", "B"), float, None)
        lat = fget(r, ("latency_us", "median_us", "us", "time_us", "latency.latency_us",
                       "latency.median_us", "latency_us_median"), float, None)
        if lat is None:
            lat = fget(r, ("latency_ms", "median_ms", "time_ms"), float, None)
            if lat is not None:
                lat *= 1e3
        mem = fget(r, ("footprint_mb", "memory_mb", "mem_mb", "bytes"), float, None)
        if mem is not None and mem > 1e6:      # bytes
            mem /= 1e6
        col = fget(r, ("collapse_rate", "collapse", "density_collapse", "cr"), float, None)
        out.append({"impl": str(impl or "?"), "batch": batch, "lat_us": lat,
                    "mem_mb": mem, "collapse": col})
    return out, entry["rel"]


def fig5_kernels(rc):
    plt = setup_style()
    recs, src = _kernel_records(rc)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))

    ax = axes[0]
    timed = [r for r in recs if r["lat_us"] and r["batch"]]
    if timed:
        groups = {}
        for r in timed:
            groups.setdefault(r["impl"], []).append(r)
        for impl, items in sorted(groups.items()):
            items.sort(key=lambda r: r["batch"])
            ax.plot([r["batch"] for r in items], [r["lat_us"] for r in items],
                    marker="o", markersize=3, color=_impl_colour(impl), label=impl)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size")
        ax.set_ylabel("latency ($\\mu$s)")
        ax.set_title("(a) latency versus batch", loc="left")
        ax.legend(fontsize=6)
        Panel("Fig. 5", "latency", ax)
    else:
        Panel("Fig. 5", "latency", ax, "no kernel latency receipt")

    ax = axes[1]
    mem = [r for r in recs if r["mem_mb"]]
    if mem:
        best = {}
        for r in mem:
            key = r["impl"]
            if key not in best or r["mem_mb"] > best[key]["mem_mb"]:
                best[key] = r
        names = sorted(best)
        vals = [best[n]["mem_mb"] for n in names]
        ax.bar(np.arange(len(names)), vals,
               color=[_impl_colour(n) for n in names], width=0.62)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=6)
        ax.set_ylabel("weight footprint (MB)")
        ax.set_title("(b) memory footprint", loc="left")
        Panel("Fig. 5", "memory", ax)
    else:
        Panel("Fig. 5", "memory", ax, "no kernel memory receipt")

    ax = axes[2]
    cross = [r for r in recs if r["collapse"] is not None and r["lat_us"] and r["batch"]]
    if cross:
        by_collapse = {}
        for r in cross:
            by_collapse.setdefault(r["collapse"], []).append(r)
        xs, ys = [], []
        for cr, items in sorted(by_collapse.items()):
            tern = [r for r in items if "packed" in r["impl"].lower()
                    or "ternary" in r["impl"].lower() or "triton" in r["impl"].lower()]
            ref = [r for r in items if r not in tern]
            if not tern or not ref:
                continue
            t = np.mean([r["lat_us"] for r in tern])
            f = np.mean([r["lat_us"] for r in ref])
            xs.append(cr)
            ys.append(f / t)
        if xs:
            ax.plot(xs, ys, marker="o", markersize=3, color=C_TERNARY)
            ax.axhline(1.0, color=C_NULL, lw=0.9, ls=":")
            ax.set_xlabel("collapse rate")
            ax.set_ylabel("reference / ternary latency")
            ax.set_title("(c) break-even crossover", loc="left")
            Panel("Fig. 5", "crossover", ax)
        else:
            Panel("Fig. 5", "crossover", ax, "no paired baseline at equal collapse")
    else:
        Panel("Fig. 5", "crossover", ax, "no kernel crossover receipt")
    SOURCES["Fig. 5"] = [src] if src else []
    fig.tight_layout()
    save_fig(fig, "fig5_kernel_performance")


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
    for ds in DATASETS:
        for fam, ladder in LADDERS.items():
            for run in ladder:
                for path in sorted(glob.glob(os.path.join(
                        RESULTS_ROOT, ds, fam, run, "seed_*", "summary.json"))):
                    seed = int(os.path.basename(os.path.dirname(path)).split("_")[1])
                    with open(path) as fh:
                        s = json.load(fh)
                    for m in metrics:
                        if m in s:
                            out[m].setdefault((run, ds, fam), {})[seed] = float(s[m])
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
    return str(s).replace("_", r"\_")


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
                cells.append(f"${m:.4f} \\pm {h:.4f}$" if n > 1 else
                             (f"${m:.4f}$" if n == 1 else "\\textsc{pending-receipt}"))
            delta = (raw["stab"] - raw["fp32"]) if (
                not _isnan(raw["stab"]) and not _isnan(raw["fp32"])) else float("nan")
            lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {cells[0]} & {cells[1]} & "
                         f"{cells[2]} & ${delta:+.4f}$ \\\\" if not _isnan(delta) else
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
    """Per-run collapse telemetry: layer-mean collapse ratio and entropy deficit."""
    runs, origin = telemetry_layers(rc)
    rows = [run_row(r) for r in runs]
    rows.sort(key=lambda r: (DATASETS.index(r["dataset"]) if r["dataset"] in DATASETS else 9,
                             r["family"], r["run"], r["seed"] or 0))
    seeds = sorted({r["seed"] for r in rows if r["seed"] is not None})
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Layer-mean collapse telemetry per run: rho = U_obs / E[U_null] against the",
        "% matched-sparsity i.i.d. null, dH = H_null - H_emp (bits), p = minimum",
        "% per-layer one-sided parametric-bootstrap p.",
        f"% Source: {rows[0]['src'] if rows else 'none'} ({origin})",
        f"% Seeds present: {', '.join(str(s) for s in seeds) if seeds else 'none'}",
        "",
        "\\begin{tabular}{lllrrcccc}",
        "\\toprule",
        "Dataset & Arch. & Run & Seed & Layers & Slices & $\\rho$ & $\\Delta H$ & $p_{\\min}$ \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{DS_LABEL.get(r['dataset'], r['dataset'])} & "
            f"{FAM_LABEL.get(r['family'], r['family'])} & "
            f"{tex(r['run'])} & {fint(r['seed'], math=True)} & {r['layers']} & "
            f"{fint(r['slices'])} & "
            f"${fnum(r['cr'], '.4f', math=True)}$ & "
            f"${fnum(r['dh'], '.3f', math=True)}$ & "
            f"${fnum(r['p'], '.3f', math=True)}$ \\\\")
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
                cells = [f"${m:.4f} \\pm {h:.4f}$" if n > 1 else f"${m:.4f}$"]
                for metric, spec in (("ece", ".4f"), ("erank", ",.1f"),
                                     ("peak_vram_mb", ",.0f")):
                    mv, _, _, _ = mean_ci(list(acc[metric].get((run, ds, fam), {}).values()))
                    cells.append(f"${format(mv, spec)}$" if not _isnan(mv)
                                 else "\\textsc{pending-receipt}")
                lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {tex(run)} & "
                             + " & ".join(cells) + " \\\\")
            lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "ablation_ladder.tex"), "\n".join(lines))


def table_kernels(rc):
    recs, src = _kernel_records(rc)
    if not recs:
        MISSING.append(("Table kernels", "all", "no kernel receipt"))
        return
    rows = [r for r in recs if r["batch"] or r["mem_mb"]]
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        f"% Source: {src}",
        "",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Implementation & Batch & Collapse & Latency ($\\mu$s) & Footprint (MB) \\\\",
        "\\midrule",
    ]
    for r in rows[:40]:
        lines.append(
            f"{tex(r['impl'])} & {fint(r['batch']) if r['batch'] else '--'} & "
            f"{fnum(r['collapse'], '.2f') if r['collapse'] is not None else '--'} & "
            f"{fnum(r['lat_us'], ',.1f') if r['lat_us'] else '--'} & "
            f"{fnum(r['mem_mb'], ',.2f') if r['mem_mb'] else '--'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "kernel_bench.tex"), "\n".join(lines))


def table_falsification(rc):
    rows, notes = rc.records("falsification")
    if not rows:
        MISSING.append(("Table falsification", "all", "no falsification receipt"))
        return
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        f"% Sources: {', '.join(notes)}",
        "",
        "\\begin{tabular}{llc}",
        "\\toprule",
        "Control & Prediction & Verdict \\\\",
        "\\midrule",
    ]
    for r in rows:
        name = dig(r, "control", "name", "label", "hypothesis") or "?"
        pred = dig(r, "prediction", "expected", "claim") or "--"
        verdict = dig(r, "verdict", "result", "outcome", "status") or "--"
        lines.append(f"{tex(name)} & {tex(pred)} & {tex(verdict)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(TABDIR, "falsification.tex"), "\n".join(lines))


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
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Receipt inventory: every figure and table in the paper is derived from",
        "% the files below. Paths are repository relative.",
        "",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "Artifact & Receipt \\\\",
        "\\midrule",
    ]
    for fig, srcs in sorted(SOURCES.items()):
        for s in srcs:
            if s:
                lines.append(f"{fig} & \\texttt{{{tex(s)}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(os.path.join(GENDIR, "provenance.tex"), "\n".join(lines))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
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
    """One sentence on curvature from the Hessian receipt."""
    rows, _ = rc.records("hessian")
    best = (None, -1.0)
    vals = {}
    for r in rows:
        layer = layer_name(r)
        val = fget(r, ("top_eigenvalue", "hessian_top_eigenvalue", "lambda_max",
                       "hessian.top_eigenvalue"), float, None)
        if layer is None or val is None:
            continue
        vals[layer] = max(vals.get(layer, 0.0), val)
        if val > best[1]:
            best = (layer, val)
    if best[0] is None:
        return PENDING
    med = float(np.median(list(vals.values())))
    return (f"The top Hessian eigenvalue peaks at $\\lambda_{{\\max}}={best[1]:.3g}$ "
            f"in \\texttt{{{tex(best[0])}}}, against a median of ${med:.3g}$ over "
            f"layers")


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


def summary_memory(rc):
    recs, _ = _kernel_records(rc)
    mem = [r for r in recs if r["mem_mb"]]
    if not mem:
        return PENDING

    def find(*keys):
        for r in mem:
            if any(k in r["impl"].lower() for k in keys):
                return r["mem_mb"]
        return None
    packed = find("packed", "ternary", "triton")
    ref = find("fp16", "half")
    if packed is None:
        return PENDING
    if ref is None:
        return f"The packed ternary weight table occupies ${packed:.2f}$ MB"
    return (f"The packed ternary weight table occupies ${packed:.2f}$ MB against "
            f"${ref:.2f}$ MB for the FP16 copy, a ${ref / packed:.2f}\\times$ "
            f"reduction")


def summary_latency(rc):
    recs, _ = _kernel_records(rc)
    timed = [r for r in recs if r["lat_us"] and r["batch"]]
    if not timed:
        return PENDING
    big = max(timed, key=lambda r: r["batch"])
    same = [r for r in timed if r["batch"] == big["batch"]]
    ref = [r for r in same if "fp16" in r["impl"].lower() or "half" in r["impl"].lower()]
    tern = [r for r in same if any(k in r["impl"].lower()
                                  for k in ("packed", "ternary", "triton"))]
    if not ref or not tern:
        return (f"At batch {int(big['batch'])} the fastest measured path is "
                f"\\texttt{{{tex(big['impl'])}}} at ${big['lat_us']:.1f}$ $\\mu$s")
    t = min(r["lat_us"] for r in tern)
    f = min(r["lat_us"] for r in ref)
    verdict = "faster" if t < f else "slower"
    return (f"at batch {int(big['batch'])} the packed path takes ${t:.1f}$ us against "
            f"${f:.1f}$ us for FP16, so it is ${f / t:.2f}\\times$ {verdict}")


def summary_crossover(rc):
    recs, _ = _kernel_records(rc)
    cross = [r for r in recs if r["collapse"] is not None and r["lat_us"]]
    if not cross:
        return PENDING
    wins, losses = [], []
    by_cr = {}
    for r in cross:
        by_cr.setdefault(round(float(r["collapse"]), 4), []).append(r)
    for cr, items in sorted(by_cr.items()):
        tern = [r["lat_us"] for r in items if any(k in r["impl"].lower()
                                                 for k in ("packed", "ternary", "triton"))]
        ref = [r["lat_us"] for r in items if not any(
            k in r["impl"].lower() for k in ("packed", "ternary", "triton"))]
        if not tern or not ref:
            continue
        ratio = float(np.mean(ref)) / float(np.mean(tern))
        (wins if ratio > 1.0 else losses).append((cr, ratio))
    if not wins:
        return ("holds no advantage over a dense baseline anywhere in the measured "
                "range, so we report the boundary as not reached")
    return (f"wins up to a collapse rate of ${max(w[0] for w in wins):.2f}$ with a best "
            f"measured ratio of ${max(w[1] for w in wins):.2f}\\times$, and loses beyond "
            f"that")


def summary_falsification(rc):
    rows, _ = rc.records("falsification")
    if not rows:
        return PENDING
    held = [r for r in rows if "hold" in str(dig(r, "verdict", "result", "outcome",
                                                 "status") or "").lower()
            or "pass" in str(dig(r, "verdict", "result", "outcome", "status") or "").lower()]
    total = len(rows)
    return (f"Of the {total} controls, {len(held)} returned the prediction of the "
            f"collapse account; the remainder are reported in the table without "
            f"adjustment")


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

    # collapse telemetry
    for r in collapse_rows:
        fam = "Mlp" if r["family"] == "mlp" else "Vgg"
        ds = "Cifar" if r["dataset"] == "cifar10" else "Fmn"
        if "naive" in r["run"]:
            rung = "Naive"
        elif "stab" in r["run"]:
            rung = "Stab"
        else:
            continue
        ctx[f"rho{fam}{ds}{rung}"] = fnum(r["cr"], ".4f")
        ctx[f"dh{fam}{ds}{rung}"] = fnum(r["dh"], ".3f")
        ctx[f"p{fam}{ds}{rung}"] = fnum(r["p"], ".3f")

    # seeds: the collapse claims rest on telemetry, the accuracy table on summaries
    tel_seeds = seeds_telemetry(tele_runs)
    acc_seeds = seeds_accuracy(acc, ms_acc)
    ctx["nSeedsAll"] = str(len(tel_seeds)) if tel_seeds else "0"
    ctx["seedList"] = ", ".join(str(s) for s in tel_seeds) if tel_seeds else "none"
    ctx["nSeedsAcc"] = str(len(acc_seeds)) if acc_seeds else "0"
    ctx["seedListAcc"] = ", ".join(str(s) for s in acc_seeds) if acc_seeds else "none"

    # bootstrap floor from the smallest observed p
    ps = [r["p"] for r in collapse_rows if r["p"] is not None]
    ctx["pFloor"] = fnum(min(ps), ".3f") if ps else PENDING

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
            sig = [l for l in conv if (layer_p(l) or 1.0) <= 0.002]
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

    # generated prose sentences for the receipt-backed findings
    ctx["hessSummary"] = summary_hessian(rc)
    ctx["plasticitySummary"] = summary_plasticity(rc)
    ctx["memorySummary"] = summary_memory(rc)
    ctx["latencySummary"] = summary_latency(rc)
    ctx["crossoverSummary"] = summary_crossover(rc)
    ctx["falsificationSummary"] = summary_falsification(rc)
    return ctx



# --------------------------------------------------------------------------
# self-test: synthetic receipts, to prove the adapters before the real ones land
# --------------------------------------------------------------------------
def write_synthetic_receipts(root):
    """Write one receipt per kind with the shape paper/RECEIPT_CONTRACT.md states."""
    rng = np.random.default_rng(7)
    os.makedirs(root, exist_ok=True)

    def layer(name, n_slices, seed):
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
                "zero_frac": 0.34, "pos_frac": 0.33, "neg_frac": 0.33,
                "parametric_bootstrap": {"p_value_le_obs": 0.001}}

    runs = []
    for ds in ("cifar10", "fmnist"):
        for fam, layers in (("mlp", ["hidden_blocks.0.0", "hidden_blocks.1.0",
                                     "hidden_blocks.2.0", "head"]),
                            ("vgg11", ["features.0", "features.4", "features.8",
                                       "features.11", "features.15", "features.18",
                                       "features.22", "features.25",
                                       "classifier.0", "classifier.4"])):
            for rung in ("naive", "stab"):
                rid = ("m6_b158_naive" if rung == "naive" else "m7_b158_stabilized") \
                    if fam == "mlp" else \
                    ("v6_b158_naive" if rung == "naive" else "v7_b158_stabilized")
                for seed in (42, 137, 256, 512, 1024):
                    curve = []
                    for ep in range(0, 61, 5):
                        f = 1.0 - 0.10 * (1 - np.exp(-ep / 12.0))
                        f += float(rng.normal(0, 0.002))
                        curve.append({"epoch": ep,
                                      "occupancy": 0.70 * f,
                                      "null_occupancy": 0.70 * 1.0,
                                      "collapse_ratio": f,
                                      "delta_H_struct": 2.2 * (1 - np.exp(-ep / 10.0)),
                                      "flip_rate": 0.003 * float(np.exp(-ep / 25.0))})
                    runs.append({"dataset": ds, "family": fam, "run_id": rid,
                                 "seed": seed,
                                 "layers": [layer(n, 40000, seed + i)
                                            for i, n in enumerate(layers)],
                                 "curve": curve})
    _dump(os.path.join(root, "multiseed_telemetry.json"),
          {"kind": "telemetry", "runs": runs})

    hist = []
    for wave, scale in (("empirical", 1.0), ("null", 0.55)):
        for rank in range(1, 61):
            hist.append({"wave": wave, "rank": rank,
                         "mass": float(scale * 0.6 / rank ** 1.1)})
    gallery = []
    for i, gid in enumerate((9841, 1234, 4357, 19681, 5461, 0, 3280, 9840)):
        gallery.append({"orbit_id": gid, "share": float(0.10 / (i + 1)),
                        "grid": decode_pattern(gid).tolist()})
    _dump(os.path.join(root, "orbit_hist.json"),
          {"kind": "orbits", "orbit_hist": hist, "top_orbits": gallery,
           "protocol": {"null_definition": "per-filter multiset permuted over the "
                                           "nine cells, independently per slice"}})

    spec, hess = [], []
    for i, name in enumerate(("features.0", "features.4", "features.8",
                              "features.15", "features.22")):
        for ep in range(0, 41, 5):
            spec.append({"layer": name, "epoch": ep,
                         "erank": float(40 + 20 * i * 0.2 + 10 * np.exp(-ep / 15.0)),
                         "flip_rate": float(0.003 * np.exp(-ep / 20.0))})
            hess.append({"layer": name, "epoch": ep,
                         "top_eigenvalue": float(3.0 + 6.0 * i + 4 * np.exp(-ep / 12.0))})
    _dump(os.path.join(root, "spectral_probe.json"),
          {"kind": "spectral", "records": spec})
    _dump(os.path.join(root, "hessian_probe.json"),
          {"kind": "hessian", "records": hess})

    plast = []
    for method, base, rec in (("b158_naive_mlp", 0.62, 0.11),
                              ("b158_naive_conv", 0.78, 0.07),
                              ("b158_stab_conv", 0.83, 0.19),
                              ("fp32_mlp", 0.64, 0.34),
                              ("fp32_conv", 0.86, 0.41)):
        fam = "mlp" if "mlp" in method else "vgg11"
        for seed in (42, 137, 256, 512, 1024):
            r = np.random.default_rng(seed)
            plast.append({"method": method, "family": fam,
                          "adapt_acc": float(base + r.normal(0, 0.01)),
                          "flip_recovery": float(rec + r.normal(0, 0.01))})
    _dump(os.path.join(root, "plasticity_probe.json"),
          {"kind": "plasticity", "records": plast})

    kern = []
    for impl, mul in (("packed_ternary", 1.0), ("fp16_cublas", 1.35 * 32 / 32),
                      ("fp32_cublas", 2.6)):
        for collapse in (0.0, 0.25, 0.5, 0.75, 0.9):
            for batch in (1, 8, 32, 128, 512):
                lat = 12.0 * mul * (1.0 + batch / 64.0) * (1.35 - 0.5 * collapse)
                kern.append({"impl": impl, "batch": batch, "collapse_rate": collapse,
                             "latency_us": float(lat),
                             "footprint_mb": float(1.21 * mul / 1.2)})
    _dump(os.path.join(root, "kernels", "bench.json"),
          {"kind": "kernels", "device": "synthetic RTX 4060 Laptop sm_89",
           "results": kern})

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


def self_test():
    """Run the whole pipeline against synthetic receipts and assert completeness."""
    import tempfile
    root = tempfile.mkdtemp(prefix="tc-receipts-")
    out = tempfile.mkdtemp(prefix="tc-paper-out-")
    write_synthetic_receipts(root)
    set_outputs(out)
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
                    help="Phase 2 receipt root (default artifacts/phase2)")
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
    rc = Receipts([args.receipts])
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

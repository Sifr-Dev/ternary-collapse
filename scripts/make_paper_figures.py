#!/usr/bin/env python3
"""Generate publication-grade vector figures and LaTeX tables for the
ternary-collapse paper, directly from the committed receipts.

Inputs (raw receipts, no hand transcription):
  * results/<dataset>/<family>/<run>/seed_42/summary.json  (accuracy ladder,
    best/final val acc, ECE, eRank, VRAM, final_quant_summary telemetry)
  * results/phase2_telemetry.csv                            (Phase 2 collapse
    telemetry + null-model statistical tests, from phase2_telemetry.py)

Outputs:
  * paper/figures/accuracy_ladder.pdf   (week1 ladder, MLP + VGG panels)
  * paper/figures/collapse_by_layer.pdf (per-layer collapse_ratio, VGG)
  * paper/figures/occupancy_vs_null.pdf (observed unique_raw vs null E_U_null)
  * paper/tables/main_results.tex       (b1.58 vs FP32 peak accuracy)
  * paper/tables/collapse_telemetry.tex (per-run collapse + statistical tests)
  * paper/tables/ablation_ladder.tex    (full week1 accuracy ladder)

Usage:
    uv run python scripts/make_paper_figures.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

DATASETS = ["cifar10", "fmnist"]
FAMILIES = ["mlp", "vgg11"]
MLP_LADDER = ["m0_baseline", "m1_init_norm", "m2_batchnorm", "m3_reg",
              "m4_adamw_cosine", "m5_aug_smooth_fp32_peak", "m6_b158_naive",
              "m7_b158_stabilized"]
VGG_LADDER = ["v0_baseline", "v1_init_norm", "v2_batchnorm", "v3_reg",
              "v4_optim_cosine", "v5_aug_smooth_fp32_peak", "v6_b158_naive",
              "v7_b158_stabilized"]
# Headline runs for the main-results table.
HEADLINE = {
    "mlp": ("m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"),
    "vgg11": ("v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"),
}
DS_LABEL = {"cifar10": "CIFAR-10", "fmnist": "Fashion-MNIST"}
FAM_LABEL = {"mlp": "MLP-4L", "vgg11": "VGG-11"}

FIGDIR = os.path.join(REPO, "paper", "figures")
TABDIR = os.path.join(REPO, "paper", "tables")


def load_summary(dataset: str, family: str, run: str, seed: int = 42):
    p = os.path.join(REPO, "results", dataset, family, run, f"seed_{seed}", "summary.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "lines.linewidth": 1.6, "lines.markersize": 5, "figure.dpi": 150,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, format="pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, REPO)}")


def placeholder(path, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_title(title)
    ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    save_fig(fig, path)


def acc_ladder_figure():
    """Week1 accuracy ladder: MLP and VGG panels, cifar10/fmnist lines."""
    import matplotlib.pyplot as plt
    data = {}
    for fam, ladder in (("mlp", MLP_LADDER), ("vgg11", VGG_LADDER)):
        for ds in DATASETS:
            vals = []
            for run in ladder:
                s = load_summary(ds, fam, run)
                vals.append(s["best_val_acc"] if s else np.nan)
            data[(fam, ds)] = vals
    if all(np.all(np.isnan(v)) for v in data.values()):
        return placeholder(os.path.join(FIGDIR, "accuracy_ladder.pdf"), "Accuracy ladder")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), squeeze=False)
    x = np.arange(len(MLP_LADDER))
    colors = {"cifar10": "#0072B2", "fmnist": "#D55E00"}
    for ax, fam, ladder in ((axes[0, 0], "mlp", MLP_LADDER), (axes[0, 1], "vgg11", VGG_LADDER)):
        for ds in DATASETS:
            y = data[(fam, ds)]
            ax.plot(x, y, marker="o", color=colors[ds], label=DS_LABEL[ds])
        # Mark the b1.58 rungs (last two).
        for i in (len(ladder) - 2, len(ladder) - 1):
            ax.axvline(i, color="0.7", linewidth=0.7, linestyle=":")
        ax.set_xticks(x)
        short = [r.split("_", 1)[0] for r in ladder]
        ax.set_xticklabels(short, rotation=45, ha="right")
        ax.set_ylabel("Best val accuracy")
        ax.set_title(FAM_LABEL[fam])
        ax.set_ylim(0, 1.0)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Week 1 accuracy ladder (seed 42); dotted lines mark the b1.58 rungs",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_fig(fig, os.path.join(FIGDIR, "accuracy_ladder.pdf"))


def collapse_by_layer_figure():
    """Per-layer collapse_ratio for VGG naive (v6) vs stabilized (v7), cifar10."""
    import matplotlib.pyplot as plt
    csv_path = os.path.join(REPO, "results", "phase2_telemetry.csv")
    if not os.path.exists(csv_path):
        return placeholder(os.path.join(FIGDIR, "collapse_by_layer.pdf"), "Collapse by layer")
    rows = list(csv.DictReader(open(csv_path)))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    plotted = False
    colors = {"v6_b158_naive": "#D55E00", "v7_b158_stabilized": "#009E73"}
    labels = {"v6_b158_naive": "naive b1.58 (v6)", "v7_b158_stabilized": "stabilized b1.58 (v7)"}
    for ds in DATASETS:
        for run in ("v6_b158_naive", "v7_b158_stabilized"):
            sub = [r for r in rows if r["dataset"] == ds and r["run_id"] == run
                   and r["layer"].startswith("features.")]
            if not sub:
                continue
            sub.sort(key=lambda r: int(r["layer"].split(".")[1]))
            xs = [r["layer"] for r in sub]
            ys = [float(r["collapse_ratio"]) for r in sub]
            style = "-" if ds == "cifar10" else "--"
            ax.plot(range(len(xs)), ys, marker="o", linestyle=style,
                    color=colors[run], label=f"{labels[run]}, {DS_LABEL[ds]}")
            plotted = True
    if not plotted:
        return placeholder(os.path.join(FIGDIR, "collapse_by_layer.pdf"), "Collapse by layer")
    # Use cifar10 layer names for x ticks (same VGG-11 structure).
    sub0 = [r for r in rows if r["dataset"] == "cifar10" and r["run_id"] == "v6_b158_naive"
            and r["layer"].startswith("features.")]
    sub0.sort(key=lambda r: int(r["layer"].split(".")[1]))
    ax.set_xticks(range(len(sub0)))
    ax.set_xticklabels([r["layer"] for r in sub0], rotation=45, ha="right")
    ax.axhline(1.0, color="0.4", linewidth=0.8, linestyle=":")
    ax.set_ylabel("collapse ratio = unique_raw / E[U_null]")
    ax.set_title("Filter collapse by VGG-11 layer (solid CIFAR-10, dashed Fashion-MNIST)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, os.path.join(FIGDIR, "collapse_by_layer.pdf"))


def occupancy_vs_null_figure():
    """Observed unique_raw vs matched-sparsity null E_U_null per layer (log-log)."""
    import matplotlib.pyplot as plt
    csv_path = os.path.join(REPO, "results", "phase2_telemetry.csv")
    if not os.path.exists(csv_path):
        return placeholder(os.path.join(FIGDIR, "occupancy_vs_null.pdf"), "Occupancy vs null")
    rows = list(csv.DictReader(open(csv_path)))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    markers = {"mlp": "o", "vgg11": "s"}
    for ds in DATASETS:
        for fam in FAMILIES:
            sub = [r for r in rows if r["dataset"] == ds and r["family"] == fam]
            if not sub:
                continue
            xs = [float(r["E_U_null"]) for r in sub]
            ys = [float(r["unique_raw"]) for r in sub]
            ax.scatter(xs, ys, marker=markers[fam], s=30, alpha=0.8,
                       label=f"{FAM_LABEL[fam]}, {DS_LABEL[ds]}")
    lims = ax.get_xlim()
    ax.plot([0, max(lims[1], 20000)], [0, max(lims[1], 20000)], color="0.4",
            linewidth=0.8, linestyle=":", label="iid null (unique = E[U])")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("null expectation E[U_null]")
    ax.set_ylabel("observed unique 3^9 patterns")
    ax.set_title("Observed 3^9 occupancy vs matched-sparsity null")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, os.path.join(FIGDIR, "occupancy_vs_null.pdf"))


def fmt(x, spec=",.4f"):
    return format(float(x), spec)


def tex(s):
    """Escape LaTeX special characters in a text field (run ids carry '_')."""
    return str(s).replace("_", r"\_")


def main_results_table():
    """b1.58 (naive/stabilized) vs FP32 peak best-val-acc, per dataset/family."""
    os.makedirs(TABDIR, exist_ok=True)
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Best validation accuracy from results/**/seed_42/summary.json (single seed;",
        "% multi-seed confirmation is the gap in PHASE2_GAP_CHECKLIST.md).",
        "",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "Dataset & Architecture & FP32 peak & b1.58 naive & b1.58 stab. \\\\",
        "\\hline",
    ]
    for ds in DATASETS:
        for fam in FAMILIES:
            fp32, naive, stab = HEADLINE[fam]
            s_fp32 = load_summary(ds, fam, fp32)
            s_naive = load_summary(ds, fam, naive)
            s_stab = load_summary(ds, fam, stab)
            def acc(s):
                return fmt(s["best_val_acc"]) if s else "--"
            lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {acc(s_fp32)} & "
                         f"{acc(s_naive)} & {acc(s_stab)} \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    p = os.path.join(TABDIR, "main_results.tex")
    with open(p, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.relpath(p, REPO)}")


def collapse_telemetry_table():
    """Per-run aggregated collapse telemetry + null-model statistical tests."""
    os.makedirs(TABDIR, exist_ok=True)
    csv_path = os.path.join(REPO, "results", "phase2_telemetry.csv")
    if not os.path.exists(csv_path):
        print("WARNING: phase2_telemetry.csv missing; run scripts/phase2_telemetry.py first",
              file=sys.stderr)
        return
    rows = list(csv.DictReader(open(csv_path)))
    # Aggregate per run. collapse_ratio and delta_H_struct use the LAYER MEAN
    # (each layer weighted equally), matching the committed summary.json
    # "layer-mean, final epoch" telemetry convention so the numbers are
    # comparable to the README/summary receipts. p_min is the most significant
    # per-layer parametric-bootstrap p-value.
    agg = {}
    for r in rows:
        key = (r["dataset"], r["family"], r["run_id"], int(r["seed"]))
        a = agg.setdefault(key, {"slices": 0, "cr_sum": 0.0, "dh_sum": 0.0,
                                 "minp": 1.0, "ud4": 0, "uraw": 0, "layers": 0})
        a["slices"] += int(r["total_slices"])
        a["cr_sum"] += float(r["collapse_ratio"])
        a["dh_sum"] += float(r["delta_H_struct"])
        a["minp"] = min(a["minp"], float(r["p_value_le_obs"]))
        a["ud4"] += int(r["unique_d4"])
        a["uraw"] += int(r["unique_raw"])
        a["layers"] += 1
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Per-run Phase 2 collapse telemetry (layer mean over layers) from",
        "% results/phase2_telemetry.csv. cr = unique_raw / E[U_null] (matched-sparsity",
        "% i.i.d. null); p = min per-layer parametric-bootstrap one-sided p (collapse",
        "% beyond i.i.d.); dH = H_null - H_emp (bits). Recomputed from checkpoints",
        "% (standard quantizer). Single seed 42; multi-seed is a listed gap.",
        "",
        "\\begin{tabular}{lllrrccc}",
        "\\hline",
        "Dataset & Arch. & Run & Layers & $\\sum$ slices & cr & $\\Delta H$ & $p_{\\min}$ \\\\",
        "\\hline",
    ]
    order = sorted(agg.keys(), key=lambda k: (DATASETS.index(k[0]), k[1], k[2]))
    for key in order:
        ds, fam, run, seed = key
        a = agg[key]
        cr = a["cr_sum"] / a["layers"] if a["layers"] else float("nan")
        dh = a["dh_sum"] / a["layers"] if a["layers"] else float("nan")
        lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {tex(run)} & {a['layers']} & "
                     f"{a['slices']:,} & {fmt(cr, '.4f')} & {fmt(dh, '.3f')} & "
                     f"{fmt(a['minp'], '.4f')} \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    p = os.path.join(TABDIR, "collapse_telemetry.tex")
    with open(p, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.relpath(p, REPO)}")


def ablation_ladder_table():
    """Full week1 accuracy ladder (like the README table), from receipts."""
    os.makedirs(TABDIR, exist_ok=True)
    lines = [
        "% Generated by scripts/make_paper_figures.py -- do not edit by hand.",
        "% Week 1 accuracy ladder (seed 42) from results/**/seed_42/summary.json.",
        "",
        "\\begin{tabular}{lllccccc}",
        "\\hline",
        "Dataset & Arch. & Rung & Val Acc & $\\Delta$ prev (pp) & ECE & eRank & VRAM (MB) \\\\",
        "\\hline",
    ]
    for ds in DATASETS:
        for fam, ladder in (("mlp", MLP_LADDER), ("vgg11", VGG_LADDER)):
            prev = None
            for run in ladder:
                s = load_summary(ds, fam, run)
                if not s:
                    continue
                acc = s["best_val_acc"]
                d = "--" if prev is None else f"{(acc - prev) * 100:+.2f}"
                prev = acc
                lines.append(f"{DS_LABEL[ds]} & {FAM_LABEL[fam]} & {tex(run)} & {fmt(acc)} & "
                             f"{d} & {fmt(s['ece'])} & {fmt(s['erank'], ',.1f')} & "
                             f"{fmt(s['peak_vram_mb'], ',.0f')} \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    p = os.path.join(TABDIR, "ablation_ladder.tex")
    with open(p, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.relpath(p, REPO)}")


def main():
    setup_style()
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(TABDIR, exist_ok=True)
    acc_ladder_figure()
    collapse_by_layer_figure()
    occupancy_vs_null_figure()
    main_results_table()
    collapse_telemetry_table()
    ablation_ladder_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

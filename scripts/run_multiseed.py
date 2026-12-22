#!/usr/bin/env python3
"""Ready-to-run multi-seed confirmation for the camera-ready ternary-collapse
study.

The committed results are single-seed (seed 42). Camera-ready claims about the
1.58-bit filter-collapse study and the stabilized-vs-naive / b1.58-vs-FP32
comparisons need multi-seed confirmation (mean and spread across seeds). Those
heavy GPU training runs are the gap tracked in PHASE2_GAP_CHECKLIST.md; this
script is the single ready-to-run entry point to fill them.

It runs the headline runs only (not the full week1 ladder):
  MLP:  m5_aug_smooth_fp32_peak (FP32 reference), m6_b158_naive, m7_b158_stabilized
  VGG:  v5_aug_smooth_fp32_peak (FP32 reference), v6_b158_naive, v7_b158_stabilized
on cifar10 and fmnist, for each seed in --seeds (default 0,1,2; the committed
run is seed 42). Existing valid summaries are skipped unless --no-resume.

This script does NOT touch Kaggle and does not run here by default; it is for
the user to execute on a free GPU (local CUDA or a later Kaggle session):

    uv run python scripts/run_multiseed.py --seeds 0,1,2            # resume
    uv run python scripts/run_multiseed.py --seeds 0,1,2 --smoke    # 2-epoch smoke
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_multiseed.py

Each VGG-11 run is roughly 10-30 min on an RTX 4060 laptop GPU; MLP runs a few
minutes. Full default sweep (6 runs x 2 datasets x 3 seeds = 36 runs) is many
GPU-hours, which is why it is a listed gap rather than run inline.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Headline runs per family: FP32 peak reference + naive b1.58 + stabilized b1.58.
HEADLINE = {
    "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
}
CONFIG_DIR = {"mlp": "week1_mlp", "vgg11": "week1_vgg"}
DATASETS = ["cifar10", "fmnist"]


def summary_path(family: str, run: str, dataset: str, seed: int, smoke: bool) -> Path:
    base = ROOT / "results" / ("smoke" if smoke else "") / dataset / family / run / f"seed_{seed}"
    return base / "summary.json"


def valid_summary(p: Path) -> bool:
    import json
    try:
        if not p.exists() or p.stat().st_size == 0:
            return False
        d = json.loads(p.read_text())
        return "best_val_acc" in d and "final_val_acc" in d
    except Exception:
        return False


def planned(seeds, smoke):
    jobs = []
    for dataset in DATASETS:
        for family, runs in HEADLINE.items():
            for run in runs:
                for seed in seeds:
                    jobs.append((CONFIG_DIR[family], run, dataset, seed))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2",
                    help="comma-separated seeds (committed run is seed 42)")
    ap.add_argument("--smoke", action="store_true", help="2-epoch smoke runs")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-run even if a valid summary already exists")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("no seeds given")

    from tcollapse.engine.train import run_training

    jobs = planned(seeds, args.smoke)
    print(f"multiseed sweep: seeds={seeds} datasets={DATASETS} "
          f"runs/family={ {k: len(v) for k, v in HEADLINE.items()} } "
          f"total_jobs={len(jobs)} smoke={args.smoke}", flush=True)

    failures = []
    done = 0
    for i, (cfg_dir, run, dataset, seed) in enumerate(jobs, 1):
        cfg_path = ROOT / "configs" / cfg_dir / f"{run}.toml"
        family = "mlp" if cfg_dir == "week1_mlp" else "vgg11"
        sp = summary_path(family, run, dataset, seed, args.smoke)
        if not args.no_resume and valid_summary(sp):
            print(f"[{i}/{len(jobs)}] SKIP (exists) {dataset}/{family}/{run}/seed_{seed}", flush=True)
            continue
        if not cfg_path.exists():
            failures.append((dataset, run, seed, f"missing config {cfg_path}"))
            print(f"[{i}/{len(jobs)}] MISSING CONFIG {cfg_path}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] RUN {dataset}/{family}/{run} seed={seed}", flush=True)
        try:
            s = run_training(cfg_path, dataset, seed=seed, smoke=args.smoke)
            done += 1
            print(f"[row] {dataset} {run} seed={seed}: best={s['best_val_acc']:.4f} "
                  f"final={s['final_val_acc']:.4f} ece={s['ece']:.4f} "
                  f"peak={s['peak_vram_mb']:.0f}MB", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            failures.append((dataset, run, seed, repr(e)))
            print(f"[FAILED] {dataset}/{run} seed={seed}: {e}", flush=True)

    print(f"multiseed done: ran={done} skipped={len(jobs)-done-len(failures)} "
          f"failures={len(failures)}", flush=True)
    for f in failures:
        print("FAIL:", f, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# Sweep runner: uv run python scripts/run_sweep.py --suite week1_all --seed 42 [--smoke] [--resume]
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MLP_RUNS = [
    "m0_baseline", "m1_init_norm", "m2_batchnorm", "m3_reg",
    "m4_adamw_cosine", "m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized",
]
VGG_RUNS = [
    "v0_baseline", "v1_init_norm", "v2_batchnorm", "v3_reg",
    "v4_optim_cosine", "v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized",
]


def planned_jobs(suite: str):
    jobs = []
    if suite == "week1_cifar10":
        datasets = ["cifar10"]
    elif suite == "week1_fmnist":
        datasets = ["fmnist"]
    else:
        datasets = ["cifar10", "fmnist"]
    for ds in datasets:
        for run in MLP_RUNS:
            jobs.append((ROOT / "configs" / "week1_mlp" / f"{run}.toml", ds))
        for run in VGG_RUNS:
            jobs.append((ROOT / "configs" / "week1_vgg" / f"{run}.toml", ds))
    return jobs


def summary_path(cfg_path: Path, dataset: str, seed: int, smoke: bool) -> Path:
    import tomllib
    with open(cfg_path, "rb") as f:
        cfg = tomllib.load(f)
    family = cfg.get("model", {}).get("family", "mlp")
    base = ROOT / "results" / ("smoke" if smoke else "") / dataset / family / cfg_path.stem / f"seed_{seed}"
    return base / "summary.json"


def valid_summary(p: Path) -> bool:
    try:
        if not p.exists() or p.stat().st_size == 0:
            return False
        d = json.loads(p.read_text())
        return "best_val_acc" in d and "final_val_acc" in d
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="week1_all", choices=["week1_all", "week1_cifar10", "week1_fmnist"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from tcollapse.engine.train import run_training

    jobs = planned_jobs(args.suite)
    print(f"sweep {args.suite} seed={args.seed} smoke={args.smoke} jobs={len(jobs)}", flush=True)
    failures = []
    for i, (cfg_path, ds) in enumerate(jobs, 1):
        sp = summary_path(cfg_path, ds, args.seed, args.smoke)
        if args.resume and valid_summary(sp):
            print(f"[{i}/{len(jobs)}] SKIP (resume) {ds}/{cfg_path.stem}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] RUN {ds}/{cfg_path.stem} config={cfg_path}", flush=True)
        try:
            s = run_training(cfg_path, ds, seed=args.seed, smoke=args.smoke)
            print(
                f"[row] {ds} {cfg_path.stem}: best={s['best_val_acc']:.4f} final={s['final_val_acc']:.4f} "
                f"ece={s['ece']:.4f} erank={s['erank']:.2f} peak={s['peak_vram_mb']:.0f}MB",
                flush=True,
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            failures.append((ds, cfg_path.stem, repr(e)))
            print(f"[FAILED] {ds}/{cfg_path.stem}: {e}", flush=True)
    print(f"sweep done failures={len(failures)}")
    for f in failures:
        print("FAIL:", f)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

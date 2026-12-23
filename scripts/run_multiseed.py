#!/usr/bin/env python3
"""Resumable multi-seed sweep driver for the ternary-collapse Phase 2 sprint.

The committed results are single-seed (seed 42). Phase 2 needs five seeds
{42, 137, 256, 512, 1024} on both datasets for the six headline runs:

  MLP:  m5_aug_smooth_fp32_peak (FP32 reference), m6_b158_naive, m7_b158_stabilized
  VGG:  v5_aug_smooth_fp32_peak (FP32 reference), v6_b158_naive, v7_b158_stabilized

This driver owns the sweep bookkeeping:

  * a resumable manifest (artifacts/phase2/run_manifest.json) with one record
    per run: git sha, seed, dataset, family/run id, hyperparameter hash, wall
    seconds, peak VRAM, status and receipt paths;
  * completed runs are skipped on re-entry, failed or interrupted runs are
    restarted cleanly (a training run is atomic: it rewrites its own run dir);
  * a living artifacts/phase2/PROGRESS.md so a compacted continuation knows
    exactly where the sweep is;
  * every training run is launched as a separate subprocess wrapped in
    `flock -w 3600 /home/sifr/.cache/ternary-gpu.lock`, so the shared GPU is
    held for exactly one training run at a time and released in between for
    the kernels thread.

Runs write to <out-root>/<dataset>/<family>/<run>/seed_<seed>/, which keeps the
committed seed-42 results under results/ untouched as provenance. Seed 42 is
re-run in the sweep so all five seeds share one code version (the committed
seed-42 stabilized checkpoints predate the prev_q persistence fix).

Usage:
    uv run --offline python scripts/run_multiseed.py --seeds 42,137,256,512,1024
    uv run --offline python scripts/run_multiseed.py --seeds 42 --datasets cifar10 --fams vgg11 --runs v6_b158_naive
    uv run --offline python scripts/run_multiseed.py --seeds 0 --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HEADLINE = {
    "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
}
# Falsification suite: the naive b1.58 arm at 2x and 0.5x learning rate
# (learning-rate / optimizer sensitivity confounder). Kept out of the headline
# manifest, with its own root, manifest and progress file.
FALSIFICATION = {
    # Learning-rate sensitivity of the naive arm, plus a pre-quantization
    # activation-norm arm that isolates the first-layer collapse mechanism: the
    # stabilized arm never quantizes the first layer, so it cannot say whether
    # normalization or non-quantization is responsible.
    "mlp": ["f_m6_lr2x", "f_m6_lr05x", "f_m6_prenorm"],
    "vgg11": ["f_v6_lr2x", "f_v6_lr05x"],
}
SUITES = {"headline": HEADLINE, "falsification": FALSIFICATION}
CONFIG_DIR = {"headline": {"mlp": "week1_mlp", "vgg11": "week1_vgg"},
              "falsification": {"mlp": "falsification", "vgg11": "falsification"}}
EPOCHS = {("mlp", "cifar10"): 60, ("mlp", "fmnist"): 35,
          ("vgg11", "cifar10"): 80, ("vgg11", "fmnist"): 40}
GPU_LOCK = "/home/sifr/.cache/ternary-gpu.lock"
ARTIFACTS = ROOT / "artifacts" / "phase2"


def rel(p: Path) -> str:
    # Repo-relative when possible, absolute otherwise (e.g. a /tmp smoke log).
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(p).resolve())


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cfg_hash(config_path: Path, dataset: str) -> str:
    h = hashlib.sha256()
    h.update(config_path.read_bytes())
    h.update((ROOT / "configs" / "datasets" / f"{dataset}.toml").read_bytes())
    return h.hexdigest()[:16]


def git_head() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def load_manifest(path: Path, code_sha: str, out_root: Path, protocol: dict) -> dict:
    if path.exists():
        try:
            man = json.loads(path.read_text())
        except Exception:
            man = {}
    else:
        man = {}
    man.setdefault("created_at", now())
    man["updated_at"] = now()
    man["code_sha"] = code_sha
    man["out_root"] = str(out_root)
    man["protocol"] = protocol
    man.setdefault("runs", {})
    return man


def valid_summary(p: Path) -> dict | None:
    try:
        if not p.exists() or p.stat().st_size == 0:
            return None
        d = json.loads(p.read_text())
        if "best_val_acc" in d and "final_val_acc" in d:
            return d
    except Exception:
        return None
    return None


def plan(seeds, datasets, fams, run_filter, suite="headline") -> list[tuple]:
    jobs = []
    for dataset in datasets:
        for family, runs in SUITES[suite].items():
            if family not in fams:
                continue
            for run in runs:
                if run_filter and not any(f in run for f in run_filter):
                    continue
                for seed in seeds:
                    jobs.append((dataset, family, run, seed, CONFIG_DIR[suite][family], run))
    seen, uniq = set(), []
    for j in jobs:
        k = f"{j[0]}/{j[1]}/{j[2]}/seed_{j[3]}"
        if k not in seen:
            seen.add(k)
            uniq.append(j)
    return uniq


def progress_md(man: dict, out_root: Path) -> str:
    runs = man["runs"]
    done = [r for r in runs.values() if r["status"] == "done"]
    failed = [r for r in runs.values() if r["status"] == "failed"]
    pending = [r for r in runs.values() if r["status"] in ("pending", "running")]
    walls = [r["wall_s"] for r in done if r.get("wall_s")]
    mean_wall = sum(walls) / len(walls) if walls else 0.0
    lines = [
        "# Phase 2 core sweep progress",
        "",
        f"Updated: {now()}  ",
        f"Code sha: {man.get('code_sha')}  ",
        f"Results root: `{rel(out_root)}`",
        "",
        f"- done: {len(done)} / {len(runs)}",
        f"- failed: {len(failed)}",
        f"- pending/running: {len(pending)}",
        f"- mean wall per finished run: {mean_wall / 60:.1f} min",
        f"- GPU-hours so far: {sum(walls) / 3600:.2f}",
    ]
    if pending and mean_wall:
        lines.append(f"- rough ETA for remaining: {len(pending) * mean_wall / 3600:.2f} GPU-hours")
    if failed:
        lines += ["", "## Failed runs", ""]
        for key, r in runs.items():
            if r["status"] == "failed":
                lines.append(f"- {key}: attempt {r.get('attempts')}, `{r.get('error', '')[:200]}`")
    lines += ["", "## Table", "",
              "| run | status | best | wall min | peak MB |", "|---|---|---|---:|---:|"]
    for key in sorted(runs):
        r = runs[key]
        best = f"{r['best_val_acc']:.4f}" if r.get("best_val_acc") is not None else ""
        wall = f"{r['wall_s'] / 60:.1f}" if r.get("wall_s") else ""
        peak = f"{r['peak_vram_mb']:.0f}" if r.get("peak_vram_mb") else ""
        lines.append(f"| {key} | {r['status']} | {best} | {wall} | {peak} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="42,137,256,512,1024")
    ap.add_argument("--datasets", default="cifar10,fmnist")
    ap.add_argument("--fams", default="mlp,vgg11")
    ap.add_argument("--runs", default="", help="substring filter on run ids, e.g. v6_b158_naive")
    ap.add_argument("--suite", default="headline", choices=["headline", "falsification"])
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--progress", default=None)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--snapshot-seed", type=int, default=None,
                    help="seed whose runs also save checkpoints_seq snapshots for the spectral probe")
    ap.add_argument("--snapshot-fracs", default="0.0,0.1,0.25,0.5,0.75,1.0",
                    help="epoch fractions (of the run) snapshotted for --snapshot-seed")
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-gpu-lock", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    datasets = [s for s in args.datasets.split(",") if s.strip()]
    fams = [s for s in args.fams.split(",") if s.strip()]
    run_filter = [s for s in args.runs.split(",") if s.strip()]
    if args.suite == "falsification":
        suf = "_falsification"
    else:
        suf = ""
    args.out_root = args.out_root or str(ROOT / "results" / f"phase2_core{suf}")
    args.manifest = args.manifest or str(ARTIFACTS / f"run_manifest{suf}.json")
    args.progress = args.progress or str(ARTIFACTS / f"PROGRESS{suf}.md")
    args.log_dir = args.log_dir or str(ARTIFACTS / f"logs{suf}")
    out_root = Path(args.out_root)
    if args.smoke:
        # train.py forces results/smoke for smoke runs; keep the driver in step.
        out_root = ROOT / "results" / "smoke"
    manifest_path = Path(args.manifest)
    progress_path = Path(args.progress)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = plan(seeds, datasets, fams, run_filter, args.suite)
    if not jobs:
        print("no jobs selected", file=sys.stderr)
        return 1

    code_sha = git_head()
    protocol = {
        "suite": args.suite,
        "purpose": ("Phase 2 five-seed headline sweep (re-runs seed 42 post prev_q fix)"
                    if args.suite == "headline" else
                    "Falsification: learning-rate sensitivity of the collapse (naive b1.58 arm)"),
        "seeds": seeds, "datasets": datasets, "families": fams,
        "configs_unchanged": True,
        "gpu_lock": None if args.no_gpu_lock else GPU_LOCK,
        "one_process_per_run": True,
        "snapshot_seed": args.snapshot_seed,
        "snapshot_fracs": args.snapshot_fracs if args.snapshot_seed is not None else None,
        "baseline_committed_results_untouched": "results/<dataset>/<family>/<run>/seed_42",
    }
    man = load_manifest(manifest_path, code_sha, out_root, protocol)

    print(f"multiseed sweep: {len(jobs)} jobs, seeds={seeds} datasets={datasets} "
          f"fams={fams} out_root={out_root}", flush=True)

    ran = skipped = failed = 0
    for i, (dataset, family, run_id, seed, cfg_dir, _run) in enumerate(jobs, 1):
        key = f"{dataset}/{family}/{run_id}/seed_{seed}"
        cfg_path = ROOT / "configs" / cfg_dir / f"{run_id}.toml"
        run_dir = out_root / dataset / family / run_id / f"seed_{seed}"
        summary_p = run_dir / "summary.json"
        rec = man["runs"].setdefault(key, {
            "dataset": dataset, "family": family, "run_id": run_id, "seed": seed,
            "config_path": str(cfg_path.relative_to(ROOT)),
            "config_hash": cfg_hash(cfg_path, dataset) if cfg_path.exists() else None,
            "epochs": None if args.smoke else EPOCHS[(family, dataset)],
            "attempts": 0, "status": "pending",
        })
        rec["git_sha"] = rec.get("git_sha") or code_sha
        rec["run_dir"] = str(run_dir)

        if not cfg_path.exists():
            rec["status"] = "failed"
            rec["error"] = f"missing config {cfg_path}"
            failed += 1
            write_json_atomic(manifest_path, man)
            continue

        if not args.no_resume and rec["status"] == "done":
            summary = valid_summary(summary_p)
            if summary is not None:
                rec["best_val_acc"] = float(summary["best_val_acc"])
                rec["final_val_acc"] = float(summary["final_val_acc"])
                skipped += 1
                print(f"[{i}/{len(jobs)}] SKIP done {key}", flush=True)
                continue
            rec["status"] = "pending"  # receipt vanished: re-run

        if rec.get("attempts", 0) >= args.max_attempts:
            rec["status"] = "failed"
            rec["error"] = rec.get("error") or "max attempts reached"
            failed += 1
            write_json_atomic(manifest_path, man)
            print(f"[{i}/{len(jobs)}] GIVE UP {key}", flush=True)
            continue

        snaps = []
        if args.snapshot_seed is not None and seed == args.snapshot_seed:
            n_ep = EPOCHS[(family, dataset)]
            fracs = [float(x) for x in args.snapshot_fracs.split(",") if x.strip()]
            eps = sorted({max(0, min(n_ep - 1, int(round(f * (n_ep - 1))))) for f in fracs})
            snaps = [-1, *eps]

        cmd = [sys.executable, "-m", "tcollapse.engine.train",
               "--config", str(cfg_path), "--dataset", dataset, "--seed", str(seed),
               "--out-root", str(out_root)]
        if args.smoke:
            cmd.append("--smoke")
        if snaps:
            cmd += [f"--snapshot-epochs={','.join(str(s) for s in snaps)}"]
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        if args.no_gpu_lock:
            full = cmd
        else:
            flock_bin = shutil.which("flock")
            if not flock_bin:
                raise SystemExit("flock not found; use --no-gpu-lock only for a smoke test")
            full = [flock_bin, "-w", "3600", GPU_LOCK, *cmd]

        rec["status"] = "running"
        rec["attempts"] = rec.get("attempts", 0) + 1
        rec["started_at"] = now()
        rec["snapshot_epochs"] = snaps
        write_json_atomic(manifest_path, man)
        progress_path.write_text(progress_md(man, out_root))
        print(f"[{i}/{len(jobs)}] RUN {key} attempt={rec['attempts']}", flush=True)

        t0 = time.time()
        log_p = log_dir / (key.replace("/", "__") + f".attempt{rec['attempts']}.log")
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.run(full, cwd=str(ROOT), env=env, stdout=lf,
                                  stderr=subprocess.STDOUT, text=True)
        wall = time.time() - t0
        rec["wall_s"] = round(wall, 1)
        rec["log"] = rel(log_p)
        summary = valid_summary(summary_p)
        if proc.returncode == 0 and summary is not None:
            rec["status"] = "done"
            rec["finished_at"] = now()
            rec["best_val_acc"] = float(summary["best_val_acc"])
            rec["final_val_acc"] = float(summary["final_val_acc"])
            rec["best_epoch"] = int(summary.get("best_epoch", -1))
            rec["peak_vram_mb"] = float(summary.get("peak_vram_mb", 0.0))
            rec["epochs_completed"] = rec.get("epochs")
            rec["receipts"] = {
                "summary": rel(summary_p),
                "metrics": rel(run_dir / "metrics.jsonl"),
                "config_resolved": rel(run_dir / "config_resolved.json"),
                "checkpoints": rel(run_dir / "checkpoints"),
                "checkpoints_seq": (rel(run_dir / "checkpoints_seq")
                                    if (run_dir / "checkpoints_seq").exists() else None),
            }
            rec.pop("error", None)
            ran += 1
            print(f"[{i}/{len(jobs)}] DONE {key} best={rec['best_val_acc']:.4f} "
                  f"wall={wall/60:.1f}min peak={rec['peak_vram_mb']:.0f}MB", flush=True)
        else:
            tail = ""
            try:
                tail = "\n".join(log_p.read_text().splitlines()[-12:])
            except Exception:
                pass
            rec["status"] = "failed"
            rec["error"] = f"rc={proc.returncode}; {tail[-1500:]}"
            failed += 1
            print(f"[{i}/{len(jobs)}] FAILED {key} rc={proc.returncode}", flush=True)
        write_json_atomic(manifest_path, man)
        progress_path.write_text(progress_md(man, out_root))

    man["updated_at"] = now()
    man["summary"] = {"done": sum(1 for r in man["runs"].values() if r["status"] == "done"),
                      "failed": sum(1 for r in man["runs"].values() if r["status"] == "failed"),
                      "pending": sum(1 for r in man["runs"].values() if r["status"] in ("pending", "running")),
                      "gpu_hours": round(sum(r.get("wall_s", 0) or 0 for r in man["runs"].values()) / 3600, 3)}
    write_json_atomic(manifest_path, man)
    progress_path.write_text(progress_md(man, out_root))
    print(f"multiseed done: ran={ran} skipped={skipped} failed={failed} "
          f"manifest={manifest_path}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

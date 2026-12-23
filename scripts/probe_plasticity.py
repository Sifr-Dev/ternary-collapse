#!/usr/bin/env python3
"""Plasticity-loss probe: warm-start adaptation of trained checkpoints (Phase 2).

For each trained headline checkpoint we warm-start a short adaptation to a new
task and measure how much of the old behaviour survives (retention) and how far
the ternary weights actually move (plasticity). This maps the static-accuracy
versus plasticity frontier for FP32, naive b1.58 and stabilized b1.58.

Tasks (all applied to the training and test splits of the same dataset):
  * label_perm  : a fixed random permutation of the ten class labels. Nothing
                  else changes, so a plastic model should reach the same
                  accuracy on the permuted task and forget the original one.
  * subset5     : keep only classes 0-4 (no renumbering, head stays 10-way).
                  Class-incremental style narrowing of the data distribution.
  * noise       : additive Gaussian noise (sigma = 0.3 in normalized units) on
                  both splits, a cheap covariate shift.

Protocol per probe:
  1. Load the checkpoint, measure pre-adaptation accuracy on the ORIGINAL test
     split (static accuracy) and record the quantized weight state.
  2. Fine-tune for --epochs epochs on the adapted training split with the run's
     own optimizer settings (fresh optimizer state, same lr / wd / momentum).
  3. Measure:
       retention          : accuracy on the ORIGINAL (unmodified, clean) test
                            split after adaptation
       adapted_task_acc   : accuracy on the adapted test split
       forget             : static accuracy - retention
       flip_rate          : fraction of quantized weights whose value changed
                            versus the pre-adaptation state (all quantized layers)
       dead_zone_freeze   : fraction of weights that did not change and whose
                            normalized magnitude |u| sits inside the hysteresis
                            dead zone [0.5-delta, 0.5+delta] (0 when delta = 0)
       dead_zone_frac     : fraction of |u| inside the dead zone
     plus per-layer flip rates, and the run's peak VRAM for the probe batch.

GPU work: run under the crew GPU lock.
    flock -w 3600 /home/sifr/.cache/ternary-gpu.lock \
      uv run python scripts/probe_plasticity.py --seeds 42 --epochs 5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import tomllib
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from tcollapse.engine.datasets import build_transforms  # noqa: E402
from tcollapse.engine.train import build_model, build_optimizer  # noqa: E402
from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int  # noqa: E402
from tcollapse.telemetry.dynamics import find_quant_layers  # noqa: E402
from tcollapse.utils.seeding import num_workers, set_seed  # noqa: E402

ARMS = {
    "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
}
TASKS = ["label_perm", "subset5", "noise"]


def base_dataset(dataset: str, ds_cfg: dict):
    from torchvision import datasets
    root = os.path.join(REPO, "data")
    _tr_tf, val_tf = build_transforms(dataset, ds_cfg, augment=False, normalize=True)
    if dataset == "cifar10":
        tr = datasets.CIFAR10(root=root, train=True, download=False, transform=val_tf)
        te = datasets.CIFAR10(root=root, train=False, download=False, transform=val_tf)
    else:
        tr = datasets.FashionMNIST(root=root, train=True, download=False, transform=val_tf)
        te = datasets.FashionMNIST(root=root, train=False, download=False, transform=val_tf)
    return tr, te


class TaskView(torch.utils.data.Dataset):
    """Applies a task transform to a torchvision dataset: label permutation,
    class subset, and/or additive input noise."""

    def __init__(self, base, task: str, perm=None, keep_classes=None, noise_sigma=0.0, seed=0):
        self.base = base
        self.task = task
        self.perm = perm
        self.noise_sigma = noise_sigma
        self.rng_seed = seed
        if keep_classes is not None:
            keep = set(keep_classes)
            self.idx = [i for i in range(len(base)) if int(base[i][1]) in keep]
        else:
            self.idx = list(range(len(base)))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x, y = self.base[self.idx[i]]
        y = int(y)
        if self.task == "label_perm" and self.perm is not None:
            y = int(self.perm[y])
        if self.noise_sigma > 0:
            gen = torch.Generator().manual_seed(self.rng_seed * 100003 + self.idx[i])
            x = x + torch.randn(x.shape, generator=gen) * self.noise_sigma
        return x, y


def make_loaders(dataset, ds_cfg, task, bs, seed):
    tr, te = base_dataset(dataset, ds_cfg)
    perm = np.random.default_rng(99).permutation(10).tolist()
    keep = list(range(5)) if task == "subset5" else None
    sigma = 0.3 if task == "noise" else 0.0
    kwargs = dict(task=task, perm=perm, keep_classes=keep, noise_sigma=sigma, seed=seed)
    trv = TaskView(tr, **kwargs)
    tev = TaskView(te, **kwargs)
    nw = num_workers()
    trl = torch.utils.data.DataLoader(trv, batch_size=bs, shuffle=True, num_workers=nw,
                                      pin_memory=True, persistent_workers=False)
    tel = torch.utils.data.DataLoader(tev, batch_size=256, shuffle=False, num_workers=nw,
                                      pin_memory=True, persistent_workers=False)
    return trl, tel, {"label_perm_map": perm, "keep_classes": keep, "noise_sigma": sigma,
                      "n_train": len(trv), "n_test": len(tev)}


@torch.no_grad()
def evaluate(model, loader, device, is_vgg, max_batches=None) -> float:
    model.eval()
    correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        if is_vgg:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(1) == y).sum().item())
        total += int(y.size(0))
    return correct / max(total, 1)


def quant_state(model) -> dict:
    st = {}
    for name, mod in find_quant_layers(model).items():
        W = mod.weight.detach()
        gamma = compute_gamma(W, mod.scale_mode, EPS)
        st[name] = standard_quantize_int(W, gamma, EPS).cpu()
    return st


def capture_weights(model) -> dict:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)) or mod.__class__.__name__ in ("BitLinear", "BitConv2d"):
            w = getattr(mod, "weight", None)
            if w is not None:
                out[name] = w.detach().float().cpu().clone()
    return out


def weight_drift(model, before: dict) -> dict:
    """Precision-independent plasticity: relative L2 drift of every weight
    tensor. Defined for FP32 arms too, where no ternary flip rate exists."""
    per = {}
    num = den = 0.0
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is None or name not in before:
            continue
        a = w.detach().float().cpu()
        b = before[name]
        num += float(((a - b) ** 2).sum().item())
        den += float((b ** 2).sum().item())
        per[name] = {"rel_drift": float((a - b).norm().item() / (b.norm().item() + 1e-12))}
    return {"rel_weight_drift_overall": float(np.sqrt(num) / (np.sqrt(den) + 1e-12)), "layers": per}


def dead_zone_stats(model, prev_q: dict) -> dict:
    per = {}
    tot_flip = tot_w = 0
    tot_frozen_dead = 0
    tot_dead = 0
    for name, mod in find_quant_layers(model).items():
        W = mod.weight.detach()
        gamma = compute_gamma(W, mod.scale_mode, EPS)
        q = standard_quantize_int(W, gamma, EPS).cpu()
        p = prev_q[name]
        u = (W / (gamma + EPS)).abs().cpu()
        delta = float(getattr(mod, "hysteresis", 0.0))
        changed = (q != p)
        flip = float(changed.float().mean().item())
        if delta > 0:
            dead = ((u >= 0.5 - delta) & (u <= 0.5 + delta))
            frozen_dead = float((dead & ~changed).float().sum().item())
            dead_frac = float(dead.float().mean().item())
        else:
            frozen_dead = 0.0
            dead_frac = 0.0
        per[name] = {"flip_rate": flip, "dead_zone_frac": dead_frac,
                     "dead_zone_frozen_frac": frozen_dead / max(dead_frac, 1e-12) if dead_frac > 0 else 0.0,
                     "hysteresis": delta}
        tot_flip += int(changed.sum().item())
        tot_w += int(changed.numel())
        tot_frozen_dead += frozen_dead
        tot_dead += int(dead.float().sum().item()) if delta > 0 else 0
    return {
        "flip_rate_overall": tot_flip / max(tot_w, 1),
        "dead_zone_frozen_of_dead": (tot_frozen_dead / tot_dead) if tot_dead > 0 else 0.0,
        "layers": per,
    }


def run_probe(ckpt_path, dataset, task, epochs, seed, lr_scale=1.0,
              device: str | None = None) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    with open(os.path.join(REPO, "configs", "datasets", f"{dataset}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    family = str(cfg["model"].get("family", "mlp"))
    model = build_model(cfg["model"], ds_cfg).to(device)
    if family == "vgg11":
        model = model.to(memory_format=torch.channels_last)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if not (k.endswith(".prev_q") or k.endswith("._prev_q_initialized"))]
    if bad or unexpected:
        raise SystemExit(f"{ckpt_path}: state_dict mismatch {bad} {unexpected}")
    is_vgg = family == "vgg11"

    bs = int(cfg.get("train", {}).get("batch_size", 128))
    trl, tel, task_meta = make_loaders(dataset, ds_cfg, task, bs, seed)
    _otr, ote, _ometa = make_loaders(dataset, ds_cfg, "none", bs, seed)

    static_acc = evaluate(model, ote, device, is_vgg)
    prev_q = quant_state(model)
    w_before = capture_weights(model)

    opt_cfg = dict(cfg.get("optimizer", {}))
    if lr_scale != 1.0:
        opt_cfg["lr"] = float(opt_cfg.get("lr", 0.01)) * lr_scale
    opt_cfg["scheduler"] = "none"
    optimizer = build_optimizer(model, opt_cfg)
    ls = float(cfg.get("train", {}).get("label_smoothing", 0.0))
    crit = nn.CrossEntropyLoss(label_smoothing=ls)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, y in trl:
            x = x.to(device, non_blocking=True)
            if is_vgg:
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            loss = crit(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    adapt_sec = time.time() - t0

    dq = dead_zone_stats(model, prev_q)
    drift = weight_drift(model, w_before)
    retention = evaluate(model, ote, device, is_vgg)
    task_acc = evaluate(model, tel, device, is_vgg)
    peak = (float(torch.cuda.max_memory_allocated() / 1e6)
            if torch.cuda.is_available() else 0.0)
    del model
    torch.cuda.empty_cache()
    return {
        "static_acc": static_acc,
        "retention": retention,
        "forget": static_acc - retention,
        "adapted_task_acc": task_acc,
        "flip_rate_overall": dq["flip_rate_overall"],
        "dead_zone_frozen_of_dead": dq["dead_zone_frozen_of_dead"],
        "rel_weight_drift_overall": drift["rel_weight_drift_overall"],
        "n_quant_layers": len(prev_q),
        "layers": dq["layers"],
        "drift_layers": {k: v["rel_drift"] for k, v in drift["layers"].items()},
        "adapt_epochs": epochs,
        "adapt_sec": round(adapt_sec, 1),
        "peak_vram_mb": peak,
        "task_meta": task_meta,
        "lr_used": float(opt_cfg.get("lr", 0.01)),
        "quant": cfg["model"].get("quant", "none"),
        "hysteresis": float(cfg["model"].get("hysteresis", 0.0)),
    }


def discover(roots, datasets, families, seeds):
    found = {}
    for root in roots:
        for ds in datasets:
            for fam in families:
                for run in ARMS[fam]:
                    for path in glob.glob(os.path.join(root, ds, fam, run, "seed_*")):
                        try:
                            seed = int(os.path.basename(path).split("_")[1])
                        except Exception:
                            continue
                        if seeds and seed not in seeds:
                            continue
                        ck = os.path.join(path, "checkpoints", "last.pt")
                        if os.path.exists(ck):
                            found[(ds, fam, run, seed)] = ck
    return dict(sorted(found.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=["results", "results/phase2_core"],
                    help="later roots win on duplicate keys, so the post prev_q-fix "
                         "phase2_core sweep supersedes the committed seed-42 checkpoints")
    ap.add_argument("--datasets", default="cifar10,fmnist")
    ap.add_argument("--families", default="mlp,vgg11")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--tasks", default="label_perm,subset5,noise")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="cpu is for smoke validation only, the headline run uses the GPU")
    ap.add_argument("--out", default="artifacts/phase2/plasticity.json")
    args = ap.parse_args(argv)

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    roots = [r if os.path.isabs(r) else os.path.join(REPO, r) for r in args.roots]
    datasets = [s for s in args.datasets.split(",") if s.strip()]
    families = [s for s in args.families.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tasks = [s for s in args.tasks.split(",") if s.strip()]
    jobs = discover(roots, datasets, families, seeds)
    print(f"plasticity: {len(jobs)} checkpoints x {len(tasks)} tasks", flush=True)

    recs = []
    for (ds, fam, run, seed), ck in jobs.items():
        for task in tasks:
            set_seed(seed)
            res = run_probe(ck, ds, task, args.epochs, seed, device=device)
            rec = {"dataset": ds, "family": fam, "run_id": run, "seed": seed,
                   "checkpoint": os.path.relpath(ck, REPO), "task": task, **res}
            recs.append(rec)
            print(f"  {ds}/{fam}/{run}/seed_{seed} {task}: static={res['static_acc']:.4f} "
                  f"retention={res['retention']:.4f} task_acc={res['adapted_task_acc']:.4f} "
                  f"flip={res['flip_rate_overall']:.4f} drift={res['rel_weight_drift_overall']:.4f} "
                  f"({res['adapt_sec']:.0f}s)", flush=True)

    out = {"generated_at": datetime.now(timezone.utc).isoformat(),
           "probe": "warm-start adaptation (plasticity-loss)",
           "protocol": {
               "tasks": {
                   "label_perm": "fixed random permutation of the ten class labels "
                                 "(numpy default_rng(99) permutation, identical for every probe)",
                   "subset5": "training and evaluation restricted to classes 0-4, head stays 10-way",
                   "noise": "additive Gaussian noise sigma=0.3 (normalized units) on both splits",
               },
               "adaptation": f"{args.epochs} epochs, the run's own optimizer settings and lr "
                             "(fresh optimizer state, no scheduler, no augmentation)",
               "retention": "accuracy on the ORIGINAL clean test split after adaptation",
               "flip_rate": "fraction of quantized weights changed vs the pre-adaptation standard-quantized state "
                            "(undefined for the FP32 arm, reported as 0 with n_quant_layers = 0)",
               "rel_weight_drift": "relative L2 change of all weight tensors, ||W'-W||/||W||, defined for every "
                                   "precision so the FP32 and b1.58 arms sit on one plasticity axis",
               "dead_zone_frozen": "of the weights inside the hysteresis dead zone, the fraction that did not change",
           },
           "n_probes": len(recs),
           "probes": recs}
    p = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=2)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

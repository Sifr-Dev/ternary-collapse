#!/usr/bin/env python3
"""Spectral geometry and Hessian probes (Phase 2).

Two probe families, both run on saved checkpoints:

1. Spectral geometry (--mode spectral)
   For every checkpoint in the probe set:
     * layer weight spectra: each quantized (or FP32) layer's weight is
       reshaped to a matrix (BitConv2d: (Cout, Cin*3*3); BitLinear: (out, in)).
       Reported per layer: effective rank erank = exp(H(p)) with
       p_i = sigma_i / sum_j sigma_j (the same estimator the run summaries use
       on features), stable rank srank = sum_i sigma_i^2 / sigma_1^2, spectral
       norm, nuclear norm, and the leading 10 normalized singular values.
     * post-activation representation spectra: on a fixed 512-image slice of the
       test split, every ReLU output (post-activation) is flattened to an
       (N x D) matrix and given the same erank / srank / leading-spectrum
       treatment, plus its zero fraction (activation sparsity). The penultimate
       feature block is reported separately because that is the matrix the run
       summaries' erank is computed from.
   Checkpoints span init, early, mid and final when a run was trained with
   --snapshot-epochs (checkpoints_seq/ep_*.pt), otherwise only best.pt/last.pt.

2. Hessian probes (--mode hessian)
   On trained checkpoints, over one fixed subsampled batch set (8 batches of 64
   training images, drawn once with a fixed seed and reused for every model):
     * lambda_max by power iteration (20 iterations) on the empirical-risk
       Hessian's Hessian-vector product, batch loss averaged over the set;
     * Hutchinson trace estimate with 16 Rademacher probes: mean(v^T H v).
   Reported in absolute terms and per parameter.

Both modes are GPU work and must be run under the crew GPU lock.

Usage (bounded probe batch, one GPU process):
    flock -w 3600 /home/sifr/.cache/ternary-gpu.lock \
      uv run python scripts/probe_spectral.py --mode both \
        --roots results/phase2_core --snapshot-seed 256 --hessian-seeds 42,256
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import tomllib
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from tcollapse.engine.train import build_model  # noqa: E402
from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int  # noqa: E402
from tcollapse.telemetry.dynamics import find_quant_layers  # noqa: E402
from tcollapse.utils.seeding import set_seed  # noqa: E402

ARMS = {
    "mlp": ["m5_aug_smooth_fp32_peak", "m6_b158_naive", "m7_b158_stabilized"],
    "vgg11": ["v5_aug_smooth_fp32_peak", "v6_b158_naive", "v7_b158_stabilized"],
}
DATASETS = ["cifar10", "fmnist"]


def load_model(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ds_name = os.path.normpath(ckpt_path).split(os.sep)[-6]
    with open(os.path.join(REPO, "configs", "datasets", f"{ds_name}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    model = build_model(ck["config"]["model"], ds_cfg)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if not (k.endswith(".prev_q") or k.endswith("._prev_q_initialized"))]
    if bad or unexpected:
        raise SystemExit(f"{ckpt_path}: state_dict mismatch {bad} {unexpected}")
    return model.to(device), ck, ds_cfg


def eff_rank(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    s = s[s > 0]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def srank(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    if s.size == 0 or s[0] <= 0:
        return 0.0
    return float((s ** 2).sum() / (s[0] ** 2))


def spectrum_block(mat: np.ndarray, topk: int = 10) -> dict:
    if mat.size == 0 or min(mat.shape) == 0:
        return {"shape": list(mat.shape), "erank": 0.0, "srank": 0.0}
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    er = eff_rank(s)
    min_dim = int(min(mat.shape))
    return {
        "shape": list(mat.shape),
        "erank": er,
        # A feature matrix with fewer rows than columns cannot exceed rank n_rows,
        # so erank saturates at min(shape) for wide activation maps. The fraction
        # of that cap makes the saturation visible instead of looking like a
        # genuine full-rank result.
        "erank_frac_of_min_dim": float(er / min_dim) if min_dim else 0.0,
        "srank": srank(s),
        "spectral_norm": float(s[0]) if s.size else 0.0,
        "nuclear_norm": float(s.sum()),
        "top_sv_normalized": [float(v) for v in (s[:topk] / s[0])] if s.size else [],
    }


def weight_matrices(model, quant_only: bool) -> dict:
    out = {}
    quant_names = set(find_quant_layers(model))
    for name, mod in model.named_modules():
        # BitLinear / BitConv2d are not nn.Linear / nn.Conv2d subclasses, so the
        # quantized layers must be matched by name before the plain check.
        if name in quant_names:
            W = mod.weight.detach()
            gamma = compute_gamma(W, mod.scale_mode, EPS)
            arr = standard_quantize_int(W, gamma, EPS).float()
            kind = "ternary_quantized"
        elif isinstance(mod, (nn.Linear, nn.Conv2d)):
            if quant_only:
                continue
            arr = mod.weight.detach()
            kind = "fp32"
        else:
            continue
        a = arr.detach().cpu().numpy()
        if a.ndim == 4:
            a = a.reshape(a.shape[0], -1)
        out[name] = {"kind": kind, **spectrum_block(a)}
    return out


def activation_spectra(model, loader, device, n_images: int, is_vgg: bool) -> dict:
    """Post-activation (ReLU output) and penultimate representation spectra on a
    fixed slice of the evaluation split."""
    acts: dict[str, list] = {}
    handles = []

    def make_hook(name):
        def hook(_m, _inp, out):
            if isinstance(out, torch.Tensor) and out.dim() >= 2:
                arr = out.detach().float()
                acts.setdefault(name, []).append(arr)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.ReLU):
            handles.append(mod.register_forward_hook(make_hook(name)))

    feats = []
    model.eval()
    seen = 0
    with torch.no_grad():
        for x, _y in loader:
            if seen >= n_images:
                break
            take = min(x.shape[0], n_images - seen)
            x = x[:take].to(device, non_blocking=True)
            if is_vgg:
                x = x.to(memory_format=torch.channels_last)
            logits, pen = model(x, return_features=True)
            feats.append(pen.detach().float().cpu())
            seen += take
    for h in handles:
        h.remove()

    out = {}
    for name, chunks in acts.items():
        a = torch.cat(chunks, dim=0)
        flat = a.reshape(a.shape[0], -1).cpu().numpy()
        out[name] = {"zero_frac": float((flat == 0).mean()), **spectrum_block(flat)}
    pen = torch.cat(feats, dim=0).numpy()
    out["penultimate"] = {"zero_frac": float((pen == 0).mean()), **spectrum_block(pen)}
    return out


def fixed_batches(dataset: str, ds_cfg: dict, n_batches: int = 8, bs: int = 64):
    from tcollapse.engine.datasets import get_dataloaders
    set_seed(1234)
    tr, _va = get_dataloaders(dataset, ds_cfg, bs, augment=False, normalize=True)
    batches = []
    for i, (x, y) in enumerate(tr):
        batches.append((x, y))
        if i + 1 >= n_batches:
            break
    return batches


def hvp(loss_fn, params, vecs):
    grads = torch.autograd.grad(loss_fn(), params, create_graph=True, retain_graph=True)
    dot = None
    for g, v in zip(grads, vecs):
        term = (g * v).sum()
        dot = term if dot is None else dot + term
    return torch.autograd.grad(dot, params, retain_graph=False)


def _peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / 1e6)


def power_and_trace(params, loss_fn, device, n_power: int = 20, n_hutch: int = 16,
                    seed: int = 7) -> dict:
    """Dominant-curvature and trace estimators on the loss given by loss_fn.

    Power iteration converges to the eigenvalue of largest magnitude, which for
    an empirical-risk Hessian need not be the largest algebraic eigenvalue; the
    returned Rayleigh quotient keeps its sign, so a negative value reports the
    dominant negative curvature instead. The trace estimate is the mean of
    v^T H v over Rademacher probes.
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    g = torch.Generator(device=device).manual_seed(seed)
    v = [torch.randn(p.shape, generator=g, device=device) for p in params]
    nrm = torch.sqrt(sum((vi ** 2).sum() for vi in v))
    v = [vi / nrm for vi in v]
    lam = 0.0
    for _ in range(n_power):
        hv = hvp(loss_fn, params, v)
        lam = float(sum((a * b).sum() for a, b in zip(v, hv)))
        hn = torch.sqrt(sum((b ** 2).sum() for b in hv)) + 1e-12
        v = [b / hn for b in hv]
    hv = hvp(loss_fn, params, v)
    lam = float(sum((a * b).sum() for a, b in zip(v, hv)))

    tr_vals = []
    for _k in range(n_hutch):
        r = [torch.randint(0, 2, p.shape, generator=g, device=device).float() * 2 - 1
             for p in params]
        hr = hvp(loss_fn, params, r)
        tr_vals.append(float(sum((a * b).sum() for a, b in zip(r, hr))))
    n_param = int(sum(p.numel() for p in params))
    return {
        "lambda_max": lam,
        "lambda_max_per_param": lam / n_param,
        "hutchinson_trace": float(np.mean(tr_vals)),
        "hutchinson_trace_per_param": float(np.mean(tr_vals)) / n_param,
        "hutchinson_trace_sd": float(np.std(tr_vals, ddof=1)) if len(tr_vals) > 1 else 0.0,
        "n_power_iter": int(n_power),
        "n_hutchinson": int(n_hutch),
        "n_params": n_param,
        "probe_sec": round(time.time() - t0, 1),
        "peak_vram_mb": _peak_vram_mb(),
    }


def hessian_probe(model, batches, device, is_vgg, n_power: int = 20, n_hutch: int = 16, seed: int = 7) -> dict:
    crit = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    model.eval()

    def loss_fn():
        total = 0.0
        n = 0
        for x, y in batches:
            x = x.to(device, non_blocking=True)
            if is_vgg:
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            total = total + crit(model(x), y) * x.shape[0]
            n += x.shape[0]
        return total / n

    out = power_and_trace(params, loss_fn, device, n_power=n_power, n_hutch=n_hutch, seed=seed)
    out["n_batches"] = int(len(batches))
    out["batch_size"] = int(batches[0][0].shape[0])
    return out


def discover(roots, datasets, families, seeds, which="last"):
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
                        ck = os.path.join(path, "checkpoints", f"{which}.pt")
                        if os.path.exists(ck):
                            found[(ds, fam, run, seed)] = ck
    return dict(sorted(found.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="both", choices=["spectral", "hessian", "both"])
    ap.add_argument("--roots", nargs="+", default=["results", "results/phase2_core"],
                    help="later roots win on duplicate keys, so the post prev_q-fix "
                         "phase2_core sweep supersedes the committed seed-42 checkpoints")
    ap.add_argument("--datasets", default="cifar10,fmnist")
    ap.add_argument("--families", default="mlp,vgg11")
    ap.add_argument("--snapshot-seed", type=int, default=256,
                    help="seed whose checkpoints_seq snapshots feed the spectral trajectory")
    ap.add_argument("--spectral-seeds", default="",
                    help="comma list of seeds for the spectral probe (overrides --snapshot-seed)")
    ap.add_argument("--merge-spectral", action="store_true",
                    help="merge resulting runs into an existing --out-spectral receipt")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip runs already present in the merge target")
    ap.add_argument("--hessian-seeds", default="42,256")
    ap.add_argument("--hessian-datasets", default="cifar10,fmnist")
    ap.add_argument("--n-images", type=int, default=512)
    ap.add_argument("--power-iters", type=int, default=20)
    ap.add_argument("--hutchinson", type=int, default=16)
    ap.add_argument("--out-spectral", default="artifacts/phase2/spectral.json")
    ap.add_argument("--out-hessian", default="artifacts/phase2/hessian.json")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = [r if os.path.isabs(r) else os.path.join(REPO, r) for r in args.roots]
    datasets = [s for s in args.datasets.split(",") if s.strip()]
    families = [s for s in args.families.split(",") if s.strip()]

    if args.mode in ("spectral", "both"):
        spec_seeds = ([int(s) for s in args.spectral_seeds.split(",") if s.strip()]
                      if args.spectral_seeds else [args.snapshot_seed])
        p = args.out_spectral if os.path.isabs(args.out_spectral) else os.path.join(REPO, args.out_spectral)
        existing = {}
        if args.merge_spectral and os.path.exists(p):
            existing = {(r["dataset"], r["family"], r["run_id"], r["seed"]): r
                        for r in json.load(open(p)).get("runs", [])}
        spec_roots = discover(roots, datasets, families, spec_seeds)
        if args.skip_existing:
            spec_roots = {k: v for k, v in spec_roots.items() if k not in existing}
        recs = []
        print(f"spectral: {len(spec_roots)} runs for seeds {spec_seeds}", flush=True)
        for (ds, fam, run, seed), ck in spec_roots.items():
            run_dir = os.path.dirname(os.path.dirname(ck))
            snaps = [("final", ck)]
            seq_dir = os.path.join(run_dir, "checkpoints_seq")
            if os.path.isdir(seq_dir):
                seq = sorted(glob.glob(os.path.join(seq_dir, "ep_*.pt")),
                             key=lambda p: os.path.getmtime(p))
                snaps = [(os.path.basename(p)[3:-3], p) for p in seq] + [("final", ck)]
            model, run_ck, ds_cfg = load_model(ck, device)
            quant_run = run_ck["config"]["model"].get("quant") == "b158"
            from tcollapse.engine.datasets import get_dataloaders
            _tr, va = get_dataloaders(ds, ds_cfg, 64, augment=False, normalize=True)
            rec = {"dataset": ds, "family": fam, "run_id": run, "seed": seed,
                   "checkpoint": os.path.relpath(ck, REPO), "snapshots": {}}
            for tag, path in snaps:
                m, _c, _cfg = load_model(path, device)
                if fam == "vgg11":
                    m = m.to(memory_format=torch.channels_last)
                rec["snapshots"][tag] = {
                    "weights": weight_matrices(m, quant_only=quant_run),
                    "activations": activation_spectra(m, va, device, args.n_images, fam == "vgg11"),
                }
                del m
                torch.cuda.empty_cache()
                print(f"  {ds}/{fam}/{run}/seed_{seed} snapshot={tag} done", flush=True)
            recs.append(rec)
            del model
            torch.cuda.empty_cache()
        out = {"generated_at": datetime.now(timezone.utc).isoformat(), "mode": "spectral",
               "protocol": {
                   "erank": "exp(H(p)), p_i = sigma_i / sum_j sigma_j (same estimator as run summaries)",
                   "srank": "sum_i sigma_i^2 / sigma_1^2",
                   "weights": "per layer; BitConv2d reshaped (Cout, Cin*9), BitLinear (out, in); "
                              "ternary layers use the standard quantizer",
                   "activations": f"post-ReLU outputs and penultimate features on a fixed {args.n_images}-image "
                                  "evaluation slice",
                   "snapshot_seeds": spec_seeds,
                   "snapshot_trajectory_seed": 256,
               },
               "runs": list(existing.values()) + recs}
        if existing and args.merge_spectral:
            merged = {}
            for r in out["runs"]:
                merged[(r["dataset"], r["family"], r["run_id"], r["seed"])] = r
            out["runs"] = list(merged.values())
        out["runs"].sort(key=lambda r: (r["dataset"], r["family"], r["run_id"], r["seed"]))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(out, open(p, "w"), indent=2)
        print(f"wrote {p}")

    if args.mode in ("hessian", "both"):
        seeds = [int(s) for s in args.hessian_seeds.split(",") if s.strip()]
        hds = [s for s in args.hessian_datasets.split(",") if s.strip()]
        jobs = discover(roots, hds, families, seeds)
        print(f"hessian: {len(jobs)} trained checkpoints", flush=True)
        recs = []
        cache: dict[str, list] = {}
        for (ds, fam, run, seed), ck in jobs.items():
            model, _ck, ds_cfg = load_model(ck, device)
            if fam == "vgg11":
                model = model.to(memory_format=torch.channels_last)
            if ds not in cache:
                cache[ds] = fixed_batches(ds, ds_cfg)
            res = hessian_probe(model, cache[ds], device, fam == "vgg11",
                                n_power=args.power_iters, n_hutch=args.hutchinson)
            rec = {"dataset": ds, "family": fam, "run_id": run, "seed": seed,
                   "checkpoint": os.path.relpath(ck, REPO), **res}
            recs.append(rec)
            print(f"  {ds}/{fam}/{run}/seed_{seed}: lambda_max={res['lambda_max']:.3f} "
                  f"trace/param={res['hutchinson_trace_per_param']:.3e} "
                  f"({res['probe_sec']}s, peak={res['peak_vram_mb']:.0f}MB)", flush=True)
            del model
            torch.cuda.empty_cache()
        out = {"generated_at": datetime.now(timezone.utc).isoformat(), "mode": "hessian",
               "protocol": {
                   "batches": "8 fixed batches of 64 training images (no augmentation, "
                              "normalized), drawn once with seed 1234 and reused for every model",
                   "lambda_max": f"power iteration, {args.power_iters} iterations, Rayleigh quotient at the "
                                 "converged vector. It is the dominant eigenvalue by magnitude, so a negative "
                                 "value reports dominant negative curvature rather than a maximum. Validated "
                                 "against a known quadratic in tests/test_spectral_probe.py",
                   "trace": f"Hutchinson estimator with {args.hutchinson} Rademacher probes (mean v^T H v)",
                   "curvature": "empirical-risk Hessian of the cross-entropy at the saved weights. Ternary "
                                "layers use straight-through estimator gradients, so their curvature is the "
                                "STE pseudo-Hessian, not the Hessian of a piecewise constant function (which "
                                "is zero almost everywhere)",
               },
               "runs": recs}
        p = args.out_hessian if os.path.isabs(args.out_hessian) else os.path.join(REPO, args.out_hessian)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(out, open(p, "w"), indent=2)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

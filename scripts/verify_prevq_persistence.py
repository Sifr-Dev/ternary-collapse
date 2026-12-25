#!/usr/bin/env python3
"""End-to-end verification of the prev_q persistence fix.

Checks, in order:
  1. A post-fix stabilized checkpoint saved by run_training / run_multiseed.py
     carries the prev_q and _prev_q_initialized buffers in its state_dict;
     reloading it restores them, and every stabilized layer's
     get_quantized_weight() serves the persisted prev_q bit-for-bit (and, for
     layers where the two differ, differs from a standard-quantizer
     recomputation, proving prev_q rather than W drives inference).
  2. A pre-fix committed checkpoint (seed 42, buffer keys absent) still loads
     through scripts/analyze_telemetry.load_run, falling back to the standard
     quantizer as documented.

The smoke checkpoints for check 1 come from:
    uv run python scripts/run_multiseed.py --seeds <s> --smoke
(results/smoke/ is gitignored, so run that first if the checkpoint is absent.)

Usage:
    uv run python scripts/verify_prevq_persistence.py \
        [--smoke-ckpt results/smoke/fmnist/vgg11/v7_b158_stabilized/seed_998/checkpoints/last.pt] \
        [--old-run results/cifar10/mlp/m7_b158_stabilized/seed_42]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tomllib

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from tcollapse.engine.train import build_model  # noqa: E402
from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int  # noqa: E402
from tcollapse.telemetry.dynamics import find_quant_layers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-ckpt",
                    default=os.path.join(
                        REPO, "results/smoke/fmnist/vgg11/"
                        "v7_b158_stabilized/seed_998/checkpoints/last.pt"))
    ap.add_argument("--old-run",
                    default=os.path.join(
                        REPO, "results/cifar10/mlp/m7_b158_stabilized/seed_42"))
    ap.add_argument("--dataset", default="fmnist")
    args = ap.parse_args()

    # ---- 1. post-fix checkpoint ----
    if not os.path.exists(args.smoke_ckpt):
        print(f"FAIL: smoke checkpoint not found: {args.smoke_ckpt}", file=sys.stderr)
        print("run first: uv run python scripts/run_multiseed.py --seeds <s> --smoke",
              file=sys.stderr)
        return 1
    ck = torch.load(args.smoke_ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    prevq_keys = [k for k in sd if k.endswith(".prev_q")]
    init_keys = [k for k in sd if k.endswith("._prev_q_initialized")]
    print(f"post-fix checkpoint: {os.path.relpath(args.smoke_ckpt, REPO)}")
    print(f"  buffer keys in state_dict: prev_q={len(prevq_keys)}, "
          f"_prev_q_initialized={len(init_keys)}")
    if not prevq_keys or len(prevq_keys) != len(init_keys):
        print("FAIL: post-fix checkpoint does not carry persistent prev_q buffers",
              file=sys.stderr)
        return 1

    with open(os.path.join(REPO, "configs", "datasets", f"{args.dataset}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    model = build_model(ck["config"]["model"], ds_cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"FAIL: unexpected keys on reload: {unexpected}", file=sys.stderr)
        return 1
    allowed = (".prev_q", "._prev_q_initialized")
    bad = [k for k in missing if not k.endswith(allowed)]
    if bad:
        print(f"FAIL: missing unexpected keys: {bad}", file=sys.stderr)
        return 1
    print(f"  reload check: missing={len(missing)} (buffer keys only), "
          f"unexpected={len(unexpected)}")

    n_checked = n_differs = 0
    for name, mod in find_quant_layers(model).items():
        if mod.hysteresis <= 0.0:
            continue
        n_checked += 1
        if not bool(mod._prev_q_initialized.item()):
            print(f"FAIL: {name}: prev_q not restored", file=sys.stderr)
            return 1
        q, _g = mod.get_quantized_weight()
        if not torch.equal(q, mod.prev_q):
            print(f"FAIL: {name}: get_quantized_weight != prev_q", file=sys.stderr)
            return 1
        gamma_std = compute_gamma(mod.weight, mod.scale_mode, EPS)
        q_std = standard_quantize_int(mod.weight, gamma_std, EPS)
        if not torch.equal(q, q_std):
            n_differs += 1
    print(f"  stabilized layers: {n_checked}; all serve persisted prev_q "
          f"bit-for-bit; {n_differs} differ from a standard-quantizer "
          f"recomputation (proving prev_q, not W, drives inference)")
    if n_checked == 0:
        print("FAIL: no stabilized layers found in the smoke checkpoint",
              file=sys.stderr)
        return 1

    # ---- 2. pre-fix checkpoint compatibility ----
    spec = importlib.util.spec_from_file_location(
        "analyze_telemetry", os.path.join(REPO, "scripts", "analyze_telemetry.py"))
    p2t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p2t)
    model_old, ck_old, _cfg, _ds = p2t.load_run(args.old_run)
    has_prevq = any(k.endswith(".prev_q") for k in ck_old["state_dict"])
    print(f"pre-fix checkpoint ({os.path.relpath(args.old_run, REPO)}): loads via "
          f"analyze_telemetry.load_run; checkpoint_has_prev_q={has_prevq} (expected False)")
    if has_prevq:
        print("FAIL: expected the committed checkpoint to predate the fix",
              file=sys.stderr)
        return 1

    print("PREV_Q VERIFICATION: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

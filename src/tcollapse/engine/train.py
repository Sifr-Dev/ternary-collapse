# Training engine: single-run trainer with telemetry, checkpointing, and
# resumable artifacts under results/<dataset>/<family>/<run_id>/seed_<seed>/.
# CLI: uv run python -m tcollapse.engine.train --config <toml> --dataset <cifar10|fmnist> --seed 42 [--smoke]
import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

from ..models.mlp import MLP4L
from ..models.vgg import VGG11
from ..telemetry.dictionary import compute_layer_metrics
from ..telemetry.dynamics import DynamicsTracker, find_quant_layers, threshold_gradient_snr
from ..telemetry.geometry import confusion_matrix, effective_rank, expected_calibration_error
from ..telemetry.null_model import null_metrics
from ..utils.config import dataset_config_path, load_toml, repo_root
from ..utils.seeding import set_seed
from .datasets import get_dataloaders

EPOCHS_MAP = {
    ("mlp", "cifar10"): 60,
    ("mlp", "fmnist"): 35,
    ("vgg11", "cifar10"): 80,
    ("vgg11", "fmnist"): 40,
}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root()),
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _gpu_name() -> str:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        pynvml.nvmlShutdown()
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def build_model(model_cfg: dict, ds_cfg: dict):
    family = model_cfg.get("family", "mlp")
    common = dict(
        init_mode=model_cfg.get("init_mode", "default"),
        norm=model_cfg.get("norm", "none"),
        dropout=float(model_cfg.get("dropout", 0.0)),
        quant=model_cfg.get("quant", "none"),
        quant_first_last=bool(model_cfg.get("quant_first_last", True)),
        scale_mode=model_cfg.get("scale_mode", "absmean"),
        hysteresis=float(model_cfg.get("hysteresis", 0.0)),
        pre_quant_norm=bool(model_cfg.get("pre_quant_norm", False)),
    )
    if family == "mlp":
        return MLP4L(input_dim=int(ds_cfg["input_dim"]), num_classes=int(ds_cfg.get("num_classes", 10)), **common)
    if family == "vgg11":
        return VGG11(
            in_channels=int(ds_cfg.get("in_channels", 3)),
            num_classes=int(ds_cfg.get("num_classes", 10)),
            width_mult=float(model_cfg.get("width_mult", 1.0)),
            image_size=int(ds_cfg.get("image_size", 32)),
            **common,
        )
    raise ValueError(f"unknown model family {family!r}")


def build_optimizer(model, opt_cfg: dict):
    name = str(opt_cfg.get("name", "sgd")).lower()
    lr = float(opt_cfg.get("lr", 0.01))
    wd = float(opt_cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=float(opt_cfg.get("momentum", 0.0)),
            weight_decay=wd, nesterov=bool(opt_cfg.get("nesterov", False)),
        )
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"unknown optimizer {name!r}")


def make_scheduler(optimizer, opt_cfg: dict, total_epochs: int):
    if str(opt_cfg.get("scheduler", "none")).lower() != "cosine":
        return None
    warmup = int(opt_cfg.get("warmup_epochs", 0))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        denom = max(1, total_epochs - warmup)
        prog = (epoch - warmup) / denom
        return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def quant_telemetry_for_model(model, dyn_summary: dict, snr_map: dict) -> dict:
    layers = find_quant_layers(model)
    out = {}
    for name, mod in layers.items():
        q, _g = mod.get_quantized_weight()
        m = compute_layer_metrics(q.detach().cpu().numpy())
        nm = null_metrics(
            m["total_slices"], m["zero_frac"], m["pos_frac"], m["neg_frac"],
            m["unique_raw"], m["H_emp_raw"],
        )
        dyn = dyn_summary.get(name, {"sfr": 0.0, "ci": 0.0, "ci_ratio": 0.0})
        entry = {**m, **nm, "sfr": float(dyn["sfr"]), "ci": float(dyn["ci"]),
                 "ci_ratio": float(dyn["ci_ratio"]), "snr_delta": float(snr_map.get(name, 0.0))}
        out[name] = entry
    if out:
        out["_mean"] = {
            "sfr": float(sum(v["sfr"] for v in out.values()) / len(out)),
            "ci": float(sum(v["ci"] for v in out.values()) / len(out)),
            "ci_ratio": float(sum(v["ci_ratio"] for v in out.values()) / len(out)),
            "snr_delta": float(sum(v["snr_delta"] for v in out.values()) / len(out)),
        }
    return out


def run_training(config_path, dataset_name: str, seed: int = 42, smoke: bool = False, epochs_override: int | None = None) -> dict:
    config_path = Path(config_path)
    cfg = load_toml(config_path)
    ds_cfg = load_toml(dataset_config_path(dataset_name))
    # normalize dataset config: allow top-level keys or [dataset] section
    if "dataset" in ds_cfg and isinstance(ds_cfg["dataset"], dict):
        ds_cfg = ds_cfg["dataset"]
    model_cfg = cfg.get("model", {})
    opt_cfg = cfg.get("optimizer", {})
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})

    family = str(model_cfg.get("family", "mlp")).lower()
    run_id = config_path.stem
    set_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required but torch.cuda.is_available() is False")

    device = torch.device("cuda")
    batch_size = int(train_cfg.get("batch_size", 128))
    normalize = bool(data_cfg.get("normalize", False))
    augment = bool(data_cfg.get("augment", False))

    if smoke:
        epochs = 2
        max_train_batches = 10
        max_val_batches = 5
        out_root = repo_root() / "results" / "smoke"
    else:
        epochs = epochs_override if epochs_override is not None else EPOCHS_MAP[(family, dataset_name)]
        max_train_batches = None
        max_val_batches = None
        out_root = repo_root() / "results"

    run_dir = out_root / dataset_name / family / run_id / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = get_dataloaders(dataset_name, ds_cfg, batch_size, augment, normalize)
    model = build_model(model_cfg, ds_cfg).to(device)
    if family == "vgg11":
        model = model.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(model, opt_cfg)
    scheduler = make_scheduler(optimizer, opt_cfg, epochs)
    label_smoothing = float(train_cfg.get("label_smoothing", opt_cfg.get("label_smoothing", 0.0)))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    is_quant = str(model_cfg.get("quant", "none")) == "b158"
    tracker = DynamicsTracker(model) if is_quant else None
    last_snr: dict = {}

    total_params = int(sum(p.numel() for p in model.parameters()))
    quantized_params = 0
    for mod in find_quant_layers(model).values():
        quantized_params += int(mod.weight.numel())

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    steps_per_epoch = len(train_loader) if max_train_batches is None else min(len(train_loader), max_train_batches)
    dyn_window = 5

    best_val_acc = -1.0
    best_epoch = -1
    metrics_path = run_dir / "metrics.jsonl"
    metrics_f = open(metrics_path, "w", encoding="utf-8")
    train_start = time.time()

    resolved = {
        "config": cfg,
        "dataset_config": ds_cfg,
        "dataset": dataset_name,
        "family": family,
        "run_id": run_id,
        "seed": seed,
        "smoke": smoke,
        "epochs": epochs,
        "git_sha": _git_sha(),
        "gpu": _gpu_name(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    with open(run_dir / "config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(resolved, f, indent=2)

    for epoch in range(epochs):
        epoch_t0 = time.time()
        model.train()
        if tracker is not None:
            tracker.reset_epoch()
        train_loss_sum, train_correct, train_count = 0.0, 0, 0
        step_idx = 0
        for x, y in train_loader:
            if max_train_batches is not None and step_idx >= max_train_batches:
                break
            x = (x.to(device, non_blocking=True, memory_format=torch.channels_last) if family == "vgg11" else x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if tracker is not None and step_idx >= steps_per_epoch - dyn_window - 2:
                if step_idx < steps_per_epoch - dyn_window:
                    tracker.prime()
                else:
                    tracker.step()
            train_loss_sum += float(loss.item()) * y.size(0)
            train_correct += int((logits.argmax(1) == y).sum().item())
            train_count += int(y.size(0))
            step_idx += 1

        # SNR probe: every 5 epochs + final epoch (quantized runs only)
        if is_quant and ((epoch + 1) % 5 == 0 or epoch == epochs - 1):
            last_snr = threshold_gradient_snr(model, train_loader, device, criterion, n_batches=8)
            model.train()

        # validation
        model.eval()
        val_loss_sum, val_correct, val_count = 0.0, 0, 0
        with torch.no_grad():
            vi = 0
            for x, y in val_loader:
                if max_val_batches is not None and vi >= max_val_batches:
                    break
                x = (x.to(device, non_blocking=True, memory_format=torch.channels_last) if family == "vgg11" else x.to(device, non_blocking=True))
                y = y.to(device, non_blocking=True)
                logits = model(x)
                val_loss_sum += float(criterion(logits, y).item()) * y.size(0)
                val_correct += int((logits.argmax(1) == y).sum().item())
                val_count += int(y.size(0))
                vi += 1
        train_acc = train_correct / max(train_count, 1)
        val_acc = val_correct / max(val_count, 1)
        lr_now = float(optimizer.param_groups[0]["lr"])
        epoch_sec = time.time() - epoch_t0
        peak_mb = float(torch.cuda.max_memory_allocated() / 1e6)

        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_count, 1),
            "train_acc": train_acc,
            "val_loss": val_loss_sum / max(val_count, 1),
            "val_acc": val_acc,
            "lr": lr_now,
            "epoch_sec": epoch_sec,
            "peak_vram_mb": peak_mb,
        }
        if is_quant:
            dyn = tracker.epoch_summary() if tracker is not None else {}
            record["quant_telemetry"] = quant_telemetry_for_model(model, dyn, last_snr)
        metrics_f.write(json.dumps(record) + "\n")
        metrics_f.flush()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc, "config": cfg},
                ckpt_dir / "best.pt",
            )
        if scheduler is not None:
            scheduler.step()
        print(
            f"[{dataset_name}/{run_id}] epoch {epoch+1}/{epochs} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} lr={lr_now:.2e} ({epoch_sec:.1f}s)",
            flush=True,
        )

    metrics_f.close()
    torch.save(
        {"state_dict": model.state_dict(), "epoch": epochs - 1, "val_acc": val_acc, "config": cfg},
        ckpt_dir / "last.pt",
    )

    # Final-model geometry / calibration on validation set (up to 2048 for eRank)
    model.eval()
    all_logits, all_targets, all_feats = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = (x.to(device, non_blocking=True, memory_format=torch.channels_last) if family == "vgg11" else x.to(device, non_blocking=True))
            _logits, feats = model(x, return_features=True)
            all_logits.append(_logits.cpu())
            all_targets.append(y.cpu())
            if sum(f.shape[0] for f in all_feats) < 2048:
                all_feats.append(feats.cpu())
    logits_all = torch.cat(all_logits, dim=0) if all_logits else torch.empty(0)
    targets_all = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0, dtype=torch.long)
    feats_all = torch.cat(all_feats, dim=0)[:2048] if all_feats else torch.empty(0)
    final_val_acc = (
        float((logits_all.argmax(1) == targets_all).float().mean().item()) if targets_all.numel() else 0.0
    )
    ece = expected_calibration_error(logits_all, targets_all, n_bins=15) if targets_all.numel() else 0.0
    erank = effective_rank(feats_all) if feats_all.numel() else 0.0
    cm = confusion_matrix(logits_all.argmax(1), targets_all, int(ds_cfg.get("num_classes", 10)))

    fp_params = total_params - quantized_params
    fp32_mb = total_params * 32 / 8 / 1e6
    packed2_mb = (quantized_params * 2 + fp_params * 32) / 8 / 1e6
    theoretical_mb = (quantized_params * math.log2(3.0) + fp_params * 32) / 8 / 1e6

    final_quant_summary: dict = {}
    if is_quant:
        dyn = tracker.epoch_summary() if tracker is not None else {}
        final_quant_summary = quant_telemetry_for_model(model, dyn, last_snr)

    summary = {
        "dataset": dataset_name,
        "family": family,
        "run_id": run_id,
        "seed": seed,
        "best_val_acc": float(best_val_acc),
        "final_val_acc": float(final_val_acc),
        "best_epoch": int(best_epoch),
        "ece": float(ece),
        "erank": float(erank),
        "total_params": int(total_params),
        "quantized_params": int(quantized_params),
        "fp32_weight_mb": float(fp32_mb),
        "packed_2bit_weight_mb": float(packed2_mb),
        "theoretical_158bit_weight_mb": float(theoretical_mb),
        "total_train_sec": float(time.time() - train_start),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1e6),
        "confusion_matrix": cm,
        "final_quant_summary": final_quant_summary,
        "git_sha": resolved["git_sha"],
        "gpu": resolved["gpu"],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[done] {dataset_name}/{run_id} best={best_val_acc:.4f} final={final_val_acc:.4f} "
        f"ece={ece:.4f} erank={erank:.2f} peak={summary['peak_vram_mb']:.0f}MB -> {run_dir}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True, choices=["cifar10", "fmnist"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_training(args.config, args.dataset, seed=args.seed, smoke=args.smoke)


if __name__ == "__main__":
    main()

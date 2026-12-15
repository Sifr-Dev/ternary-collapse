# Geometric / calibration telemetry on validation features and logits.
import numpy as np
import torch


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def effective_rank(features) -> float:
    feats = _to_numpy(features).astype(np.float64)
    if feats.size == 0 or feats.shape[0] == 0:
        return 0.0
    feats = feats[:2048]
    centered = feats - feats.mean(axis=0, keepdims=True)
    if not np.any(centered):
        return 0.0
    s = np.linalg.svd(centered, compute_uv=False)
    total = float(s.sum())
    if total <= 0:
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def expected_calibration_error(logits, targets, n_bins: int = 15) -> float:
    logits_np = _to_numpy(logits).astype(np.float64)
    targets_np = _to_numpy(targets).astype(np.int64).reshape(-1)
    if logits_np.size == 0:
        return 0.0
    # softmax
    m = logits_np.max(axis=1, keepdims=True)
    e = np.exp(logits_np - m)
    probs = e / e.sum(axis=1, keepdims=True)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == targets_np).astype(np.float64)
    n = len(targets_np)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def confusion_matrix(preds, targets, num_classes: int):
    preds_np = _to_numpy(preds).astype(np.int64).reshape(-1)
    targets_np = _to_numpy(targets).astype(np.int64).reshape(-1)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets_np.tolist(), preds_np.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm.astype(int).tolist()

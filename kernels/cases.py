"""Layer cases for the packed-ternary kernel oracle and benchmark.

Shapes come from the real models of this repository (``src/tcollapse``): the
VGG-11 CIFAR variant and the 4-layer MLP, instantiated at the resolutions the
configs use for CIFAR-10 (32x32) and Fashion-MNIST (28x28). Nothing here
downloads data or trains; the module only needs the model definitions.

Weights
-------
Trained checkpoints are gitignored and are absent on this host (verified
2026-12-23: ``results/**/checkpoints`` does not exist). The default weight
source is therefore synthetic: gaussian weights passed through the exact
quantizer the layers use (``tcollapse.quant.ops.quantize_weight``), which
reproduces the marginal statistics of the trained ternary weights
(zero fraction about 0.34, positive and negative about 0.33 each; measured on
the committed seed-42 runs, see ``results/phase2_telemetry.json``). Kernel
latency depends on shape, dtype and the number of nonzeros, not on learned
structure, so synthetic weights are valid for timing; this is stated in
``artifacts/phase2/kernels/README.md`` and in the completion report. When
checkpoints do appear, ``real_ternary_layers`` picks them up and the oracle
re-runs on the trained weights.

Filter-collapse sweep
---------------------
Real 3x3 filters collapse: the committed seed-42 VGG-11 runs have per-layer
collapse ratios (unique 9-trit codes over the matched-sparsity null
expectation) between 0.71 and 1.0. ``synthetic_conv_weight(..., u_frac=...)``
builds a weight whose per-input-channel codebooks have a prescribed size
``u_frac * OC``, so the grouped-tap kernel can be swept over that axis; the
resulting ratio is recomputed with the repository's null model
(``tcollapse.telemetry.null_model``) so it is comparable to the measured
telemetry.
"""

import glob
import os
import sys

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tcollapse.models.mlp import MLP4L  # noqa: E402
from tcollapse.models.vgg import VGG11  # noqa: E402
from tcollapse.quant.ops import compute_gamma, standard_quantize_int  # noqa: E402

BATCHES = (1, 16, 64, 256)

# Checkpoints are gitignored, so a git worktree does not contain them: the
# oracle also looks in the main shared clone (overridable for other layouts).
CHECKPOINT_ROOTS = tuple(dict.fromkeys([
    _REPO, os.environ.get("TERNARY_REPO", "/home/sifr/ternary-collapse"),
]))
IMAGE_SIZE = {"cifar10": 32, "fmnist": 28}
INPUT_DIM = {"cifar10": 3072, "fmnist": 784}
IN_CHANNELS = {"cifar10": 3, "fmnist": 1}


def build_model(dataset: str, family: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if family == "mlp":
        return MLP4L(input_dim=INPUT_DIM[dataset], quant="b158", quant_first_last=True)
    if family == "vgg11":
        return VGG11(in_channels=IN_CHANNELS[dataset], image_size=IMAGE_SIZE[dataset],
                     quant="b158", quant_first_last=True)
    raise ValueError(f"unknown family {family!r}")


def layer_shapes(dataset: str, family: str) -> list[dict]:
    """Record the real (name, kind, in/out, spatial) shapes of quantized layers."""
    model = build_model(dataset, family).eval()
    size = IMAGE_SIZE[dataset]
    dummy = torch.zeros(1, IN_CHANNELS[dataset], size, size)
    specs = []

    def hook(mod, inp, out):
        name = mod._tc_name
        if out.dim() == 4:
            specs.append({
                "name": name, "kind": "conv",
                "ic": int(mod.in_channels), "oc": int(mod.out_channels),
                "h": int(out.shape[2]), "w": int(out.shape[3]),
            })
        else:
            specs.append({
                "name": name, "kind": "linear",
                "n": int(out.shape[1]), "k": int(mod.in_features),
            })

    hooks = []
    for name, mod in model.named_modules():
        if mod.__class__.__name__ in ("BitConv2d", "BitLinear"):
            mod._tc_name = name
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        model(dummy)
    for h in hooks:
        h.remove()
    return specs


def real_ternary_layers(dataset: str, family: str, scale_mode: str = "absmean") -> list[dict]:
    """Quantized (q, gamma) for every quantized layer of the available checkpoints.

    Returns an empty list when no checkpoint is present. Checkpoints are
    gitignored, so both the worktree and the main clone are searched.
    """
    paths = []
    for root in CHECKPOINT_ROOTS:
        for pattern in (
            os.path.join(root, "results", "phase2_core", dataset, family, "*b158*", "seed_*", "checkpoints", "last.pt"),
            os.path.join(root, "results", dataset, family, "*b158*", "seed_*", "checkpoints", "last.pt"),
            os.path.join(root, "artifacts", "phase2", "**", "*b158*", "seed_*", "checkpoints", "last.pt"),
        ):
            paths.extend(sorted(glob.glob(pattern)))
    out = []
    for path in sorted(set(paths)):
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(blob, dict):
            continue
        sd = None
        for key in ("model", "state_dict", "model_state"):
            if isinstance(blob.get(key), dict):
                sd = blob[key]
                break
        if sd is None:
            sd = {k: v for k, v in blob.items() if torch.is_tensor(v)}
        if not sd:
            continue
        seed = os.path.basename(os.path.dirname(os.path.dirname(path)))
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
        seen = set()
        for key, val in sd.items():
            if not key.endswith(".weight") or not torch.is_tensor(val) or val.dim() < 2:
                continue
            layer = key[: -len(".weight")]
            if layer in seen:
                continue
            seen.add(layer)
            gamma = compute_gamma(val, scale_mode)
            q = standard_quantize_int(val, gamma)
            out.append({
                "source": f"{run}/{seed}/last.pt",
                "name": f"{dataset}/{family}/{run}/{seed}/{layer}",
                "kind": "conv" if val.dim() == 4 else "linear",
                "q": q.contiguous(),
                "gamma": gamma.reshape(-1).contiguous() if gamma.numel() > 1 else gamma,
            })
    return out


def synthetic_ternary_matrix(n: int, k: int, seed: int = 0, scale_mode: str = "per_channel_absmean"):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=gen)
    gamma = compute_gamma(w, scale_mode)
    q = standard_quantize_int(w, gamma)
    return q.contiguous(), gamma.reshape(-1).contiguous() if gamma.numel() > 1 else gamma


def _draw_code(gen: torch.Generator, n_trits: int = 9) -> torch.Tensor:
    """One 9-trit code from the measured ternary marginal (0 about 0.34)."""
    u = torch.rand(n_trits, generator=gen)
    return torch.where(u < 0.34, torch.zeros(1), torch.where(u < 0.67, torch.ones(1), -torch.ones(1))).to(torch.int8)


def synthetic_conv_weight(ic: int, oc: int, seed: int = 0, u_frac: float | None = None,
                          scale_mode: str = "absmean") -> tuple[torch.Tensor, torch.Tensor]:
    """Ternary 3x3 conv weight, optionally with a prescribed codebook collapse.

    ``u_frac=None`` draws every (out, in) code independently from the ternary
    marginal (collapse ratio close to 1, the no-dedup control). ``u_frac=d``
    gives each input channel ``round(d * OC)`` distinct codes, assigned with a
    skewed multiplicity, which is the structure the grouped kernel exploits.
    """
    gen = torch.Generator().manual_seed(seed)
    if u_frac is None:
        flat = torch.rand(oc, ic, 9, generator=gen)
        q = torch.where(flat < 0.34, torch.zeros(1), torch.where(flat < 0.67, torch.ones(1), -torch.ones(1)))
        q = q.to(torch.int8).reshape(oc, ic, 3, 3).contiguous()
        gamma = torch.full((), 0.8)
    else:
        n_u = max(1, int(round(u_frac * oc)))
        q = torch.zeros(oc, ic, 3, 3, dtype=torch.int8)
        for i in range(ic):
            pool = torch.stack([_draw_code(gen) for _ in range(n_u)])
            assign = (torch.rand(oc, generator=gen) ** 1.7 * n_u).to(torch.int64).clamp_(0, n_u - 1)
            assign[: min(n_u, oc)] = torch.arange(min(n_u, oc))  # every codebook entry is used
            q[:, i] = pool[assign].reshape(oc, 3, 3)
        gamma = torch.full((), 0.8)
    return q.contiguous(), gamma


def collapse_ratio_of(q_conv: torch.Tensor) -> dict:
    """Unique-code stats of a conv weight plus the null-model collapse ratio."""
    from tcollapse.telemetry.null_model import expected_unique_null

    q_cpu = q_conv.detach().cpu()
    w = q_cpu.reshape(q_cpu.shape[0], q_cpu.shape[1], 9).to(torch.int64) + 1
    base3 = torch.tensor([3**i for i in range(9)], dtype=torch.int64)
    key = (w * base3).sum(dim=-1)
    per_channel_unique = []
    for i in range(q_cpu.shape[1]):
        per_channel_unique.append(int(torch.unique(key[:, i]).numel()))
    total = q_cpu.numel()
    z = float((q_cpu == 0).float().mean().item())
    pos = float((q_cpu > 0).float().mean().item())
    neg = float((q_cpu < 0).float().mean().item())
    mean_u = sum(per_channel_unique) / len(per_channel_unique)
    e_u = expected_unique_null(int(q_cpu.shape[0]), z, pos, neg)
    return {
        "unique_per_channel_mean": mean_u,
        "u_frac": mean_u / q_cpu.shape[0],
        "expected_unique_null": e_u,
        "collapse_ratio": mean_u / e_u if e_u > 0 else float("nan"),
        "zero_frac": z,
        "pos_frac": pos,
        "neg_frac": neg,
    }


def measured_collapse_reference() -> list[dict]:
    """Per-layer collapse ratios measured on the committed seed-42 runs."""
    import json

    path = os.path.join(_REPO, "results", "phase2_telemetry.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        blob = json.load(f)
    out = []
    for run in blob.get("runs", []):
        if run.get("quant") != "b158":
            continue
        for layer in run.get("layers", []):
            out.append({
                "dataset": run["dataset"], "family": run["family"], "run_id": run["run_id"],
                "layer": layer["layer"], "collapse_ratio": layer["collapse_ratio"],
                "zero_frac": layer["zero_frac"], "total_slices": layer["total_slices"],
            })
    return out

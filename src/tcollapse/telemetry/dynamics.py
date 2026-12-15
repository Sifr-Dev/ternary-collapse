# Dynamical telemetry: sign-flip / chattering tracking over the final steps
# of each epoch, and threshold-shell gradient SNR estimation.
import torch

from ..quant.layers import BitConv2d, BitLinear
from ..quant.ops import compute_gamma


def find_quant_layers(model):
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (BitLinear, BitConv2d)):
            layers[name] = mod
    return layers


class DynamicsTracker:
    def __init__(self, model):
        self.model = model
        self.layers = find_quant_layers(model)
        self.prev1: dict[str, torch.Tensor] = {}
        self.prev2: dict[str, torch.Tensor] = {}
        self._reset_epoch_accum()

    def _reset_epoch_accum(self):
        self._sums = {n: [0.0, 0.0, 0] for n in self.layers}  # sfr sum, ci sum, count

    def reset_epoch(self):
        self._reset_epoch_accum()
        # keep prev1/prev2 across epochs so step comparisons stay meaningful

    def _capture(self):
        out = {}
        for name, mod in self.layers.items():
            q, _gamma = mod.get_quantized_weight()
            out[name] = q.detach().clone()
        return out

    def prime(self):
        # Capture current quantized state into history without accumulating
        # (called for the 2 steps preceding the measurement window so that
        # window comparisons stay within consecutive in-epoch steps).
        cur = self._capture()
        for name, q in cur.items():
            if name in self.prev1:
                self.prev2[name] = self.prev1[name]
            self.prev1[name] = q

    def step(self):
        # Call once per optimizer step only during the final window of an
        # epoch (engine decides), so accumulated means cover exactly those.
        cur = self._capture()
        for name, q in cur.items():
            p1 = self.prev1.get(name)
            if p1 is not None and p1.shape == q.shape:
                sfr = float((q != p1).float().mean().item()) if q.numel() else 0.0
                p2 = self.prev2.get(name)
                if p2 is not None and p2.shape == q.shape:
                    ci = float(((q == p2) & (q != p1)).float().mean().item()) if q.numel() else 0.0
                else:
                    ci = 0.0
                acc = self._sums[name]
                acc[0] += sfr
                acc[1] += ci
                acc[2] += 1
        # shift history
        for name, q in cur.items():
            if name in self.prev1:
                self.prev2[name] = self.prev1[name]
            self.prev1[name] = q

    def epoch_summary(self) -> dict:
        out = {}
        for name, lam in self.layers.items():
            s_sum, c_sum, cnt = self._sums.get(name, [0.0, 0.0, 0])
            if cnt > 0:
                sfr = s_sum / cnt
                ci = c_sum / cnt
            else:
                sfr, ci = 0.0, 0.0
            out[name] = {"sfr": float(sfr), "ci": float(ci), "ci_ratio": float(ci / (sfr + 1e-12))}
        return out


@torch.no_grad()
def _safe():
    pass


def threshold_gradient_snr(model, data_loader, device, criterion, n_batches=8) -> dict:
    # End-of-epoch probe: run n_batches micro-batches without stepping the
    # optimizer; for latent weights in the threshold shell
    # | |W|/gamma - 0.5 | <= 0.05 collect per-batch grads and compute
    # snr = ||mean_b g||_2 / (sqrt(sum_i Var_b g_i) + 1e-12).
    layers = find_quant_layers(model)
    if not layers:
        return {}
    # masks per layer (bool, flattened index space of weight)
    masks = {}
    for name, mod in layers.items():
        W = mod.weight.detach()
        gamma = compute_gamma(W, mod.scale_mode)
        ratio = W.abs() / (gamma + 1e-8)
        masks[name] = (ratio - 0.5).abs() <= 0.05
    grads: dict[str, list[torch.Tensor]] = {n: [] for n in layers}
    was_training = model.training
    model.train()
    try:
        for bi, (x, y) in enumerate(data_loader):
            if bi >= n_batches:
                break
            model.zero_grad(set_to_none=True)
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last) if x.dim() == 4 else x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            for name, mod in layers.items():
                g = mod.weight.grad
                if g is None:
                    grads[name].append(torch.zeros(int(masks[name].sum().item()), device=device))
                else:
                    grads[name].append(g.detach()[masks[name]].clone())
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        else:
            model.eval()
    out = {}
    for name, gs in grads.items():
        if not gs or gs[0].numel() == 0:
            out[name] = 0.0
            continue
        stacked = torch.stack(gs, dim=0).float()  # (B, n_shell)
        mean_g = stacked.mean(dim=0)
        var_sum = stacked.var(dim=0, unbiased=False).sum()
        snr = float(mean_g.norm().item() / (float(torch.sqrt(var_sum).item()) + 1e-12))
        out[name] = snr
    return out

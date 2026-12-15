# 1.58-bit ternary quantization primitives: scale estimators, standard STE
# quantizer, and hysteresis dead-zone quantizer.
import torch

EPS = 1e-8


def compute_gamma(W: torch.Tensor, scale_mode: str = "absmean", eps: float = EPS) -> torch.Tensor:
    if W.numel() == 0:
        return torch.zeros((), dtype=W.dtype, device=W.device)
    if scale_mode == "absmean":
        return W.abs().mean()
    if scale_mode == "absmedian":
        return W.abs().median()
    if scale_mode == "per_channel_absmean":
        if W.dim() == 4:
            return W.abs().mean(dim=(1, 2, 3), keepdim=True)
        if W.dim() == 2:
            return W.abs().mean(dim=1, keepdim=True)
        return W.abs().mean()
    raise ValueError(f"unknown scale_mode: {scale_mode!r}")


def standard_quantize_int(W: torch.Tensor, gamma: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    # Q = clamp(round(W / (gamma + eps)), -1, 1); int8 output.
    q = torch.clamp(torch.round(W / (gamma + eps)), -1.0, 1.0)
    return q.to(torch.int8)


def apply_hysteresis(u: torch.Tensor, prev_q: torch.Tensor, delta: float) -> torch.Tensor:
    # u = W / (gamma + eps);  prev_q in {-1, 0, +1} (int8).
    hi = 0.5 + delta
    lo = 0.5 - delta
    prev = prev_q.to(torch.int8)
    q = prev.clone()
    is_zero = prev == 0
    q = torch.where(is_zero & (u > hi), torch.ones_like(q), q)
    q = torch.where(is_zero & (u < -hi), -torch.ones_like(q), q)

    is_pos = prev == 1
    q = torch.where(is_pos & (u < -hi), -torch.ones_like(q), q)
    q = torch.where(is_pos & (u >= -hi) & (u < lo), torch.zeros_like(q), q)

    is_neg = prev == -1
    q = torch.where(is_neg & (u > hi), torch.ones_like(q), q)
    q = torch.where(is_neg & (u <= hi) & (u > -(0.5 - delta)), torch.zeros_like(q), q)
    return q.to(torch.int8)


def quantize_weight(
    W: torch.Tensor,
    scale_mode: str = "absmean",
    hysteresis: float = 0.0,
    prev_q: torch.Tensor | None = None,
    prev_initialized: bool = False,
    training: bool = True,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Returns (W_tilde with STE, Q_int8, gamma). Does not mutate prev_q except
    # when hysteresis > 0, prev_initialized handling is left to the caller:
    # this helper only *computes* Q; the layer copies it into its buffer
    # in-place under no_grad when training. When not initialized, lazy-init
    # semantics fall back to standard quantization.
    gamma = compute_gamma(W, scale_mode, eps)
    if hysteresis > 0.0 and prev_q is not None and prev_initialized and prev_q.shape == W.shape:
        u = W / (gamma + eps)
        q_int = apply_hysteresis(u, prev_q.detach(), hysteresis)
    else:
        q_int = standard_quantize_int(W, gamma, eps)
    w_tilde = W + (gamma * q_int.to(W.dtype) - W).detach()
    return w_tilde, q_int, gamma

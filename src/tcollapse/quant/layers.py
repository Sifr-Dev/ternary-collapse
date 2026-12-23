# Drop-in 1.58-bit layers: BitLinear / BitConv2d with STE quantization,
# optional hysteresis dead-zone (non-trainable int8 prev_q buffer), and
# optional pre-quantization RMSNorm. Also RMSNorm1d / RMSNorm2d.
import torch
import torch.nn.functional as F
from torch import nn

from .ops import EPS, compute_gamma, quantize_weight, standard_quantize_int


class RMSNorm1d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, dim)
        rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class RMSNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel-wise RMS normalization over dim=1: RMS reduced over the
        # channel axis for each (n, h, w) location, per-channel scale after.
        rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.view(1, -1, 1, 1)


class _QuantMixin:
    def _init_quant_buffers(self, weight_shape):
        # prev_q / _prev_q_initialized are registered PERSISTENT so they are
        # part of state_dict and survive a checkpoint round-trip: a stabilized
        # (hysteresis) layer reloaded from a checkpoint reproduces its
        # training-time quantized filters bit-for-bit. (Pre-fix checkpoints,
        # e.g. the committed seed-42 runs, lack these keys; loaders that must
        # accept them should treat exactly these two per-layer keys as the
        # only allowed missing entries and fall back to the standard
        # quantizer, which is what a reload without prev_q does.)
        self.register_buffer("prev_q", torch.zeros(weight_shape, dtype=torch.int8), persistent=True)
        self.register_buffer("_prev_q_initialized", torch.tensor(False), persistent=True)

    def _effective_weight(self):
        W = self.weight
        w_tilde, q_int, gamma = quantize_weight(
            W,
            scale_mode=self.scale_mode,
            hysteresis=self.hysteresis,
            prev_q=self.prev_q,
            prev_initialized=bool(self._prev_q_initialized.item()),
            training=self.training,
        )
        if self.hysteresis > 0.0 and self.training:
            with torch.no_grad():
                self.prev_q.copy_(q_int)
                self._prev_q_initialized.fill_(True)
        return w_tilde

    def get_quantized_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        # (Q_int8, gamma) without mutating prev_q.
        W = self.weight
        gamma = compute_gamma(W, self.scale_mode, EPS)
        if self.hysteresis > 0.0 and bool(self._prev_q_initialized.item()):
            return self.prev_q.detach().clone(), gamma
        return standard_quantize_int(W, gamma, EPS), gamma


class BitLinear(_QuantMixin, nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        scale_mode: str = "absmean",
        hysteresis: float = 0.0,
        pre_norm: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale_mode = scale_mode
        self.hysteresis = float(hysteresis)
        self.pre_norm_enabled = bool(pre_norm)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.pre_norm_module = RMSNorm1d(in_features) if pre_norm else None
        self._init_quant_buffers(self.weight.shape)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in**0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm_module is not None:
            x = self.pre_norm_module(x)
        w_tilde = self._effective_weight()
        return F.linear(x, w_tilde, self.bias)


class BitConv2d(_QuantMixin, nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        bias: bool = True,
        scale_mode: str = "absmean",
        hysteresis: float = 0.0,
        pre_norm: bool = False,
        dilation=1,
        groups=1,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups
        self.scale_mode = scale_mode
        self.hysteresis = float(hysteresis)
        self.pre_norm_enabled = bool(pre_norm)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, self.kernel_size[0], self.kernel_size[1])
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.pre_norm_module = RMSNorm2d(in_channels) if pre_norm else None
        self._init_quant_buffers(self.weight.shape)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(
            self.weight, a=5**0.5
        )
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in**0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm_module is not None:
            x = self.pre_norm_module(x)
        w_tilde = self._effective_weight()
        return F.conv2d(x, w_tilde, self.bias, self.stride, self.padding, self.dilation, self.groups)

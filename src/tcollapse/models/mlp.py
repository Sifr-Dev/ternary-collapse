# MLP4L: Flatten -> 1024 -> 1024 -> 512 -> 10 with configurable
# init / norm / dropout / 1.58-bit quantization toggles.
import torch
import torch.nn as nn

from ..quant.layers import BitLinear, RMSNorm1d


def _apply_kaiming(model: nn.Module):
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)) or mod.__class__.__name__ in ("BitLinear", "BitConv2d"):
            w = getattr(mod, "weight", None)
            if w is not None and w.dim() >= 2:
                nn.init.kaiming_normal_(w, nonlinearity="relu")
        if isinstance(mod, nn.Linear) and mod.bias is not None:
            nn.init.zeros_(mod.bias)


class MLP4L(nn.Module):
    def __init__(
        self,
        input_dim: int = 3072,
        num_classes: int = 10,
        hidden_dims=(1024, 1024, 512),
        init_mode: str = "default",
        norm: str = "none",
        dropout: float = 0.0,
        quant: str = "none",
        quant_first_last: bool = True,
        scale_mode: str = "absmean",
        hysteresis: float = 0.0,
        pre_quant_norm: bool = False,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.quant = quant
        self.norm_mode = norm
        dims = [int(input_dim), *hidden_dims]
        layers = []
        self.hidden_blocks = nn.ModuleList()
        n_hidden = len(hidden_dims)
        for i in range(n_hidden):
            is_first = i == 0
            # quantize hidden linear unless (first and not quant_first_last)
            use_quant = quant == "b158" and (quant_first_last or not is_first)
            if use_quant:
                lin = BitLinear(
                    dims[i],
                    dims[i + 1],
                    bias=True,
                    scale_mode=scale_mode,
                    hysteresis=hysteresis,
                    pre_norm=bool(pre_quant_norm),
                )
            else:
                lin = nn.Linear(dims[i], dims[i + 1])
            block = [lin]
            if norm == "bn":
                block.append(nn.BatchNorm1d(dims[i + 1]))
            elif norm == "ln":
                block.append(nn.LayerNorm(dims[i + 1]))
            elif norm == "rms":
                block.append(RMSNorm1d(dims[i + 1]))
            block.append(nn.ReLU(inplace=True))
            if dropout and float(dropout) > 0:
                block.append(nn.Dropout(float(dropout)))
            self.hidden_blocks.append(nn.Sequential(*block))
        # output head
        if quant == "b158" and quant_first_last:
            self.head = BitLinear(
                dims[-1], num_classes, bias=True, scale_mode=scale_mode,
                hysteresis=hysteresis, pre_norm=bool(pre_quant_norm),
            )
        else:
            self.head = nn.Linear(dims[-1], num_classes)
        self._init_mode = init_mode
        if init_mode == "kaiming":
            _apply_kaiming(self)
        elif init_mode != "default":
            raise ValueError(f"unknown init_mode {init_mode!r}")
        self.penultimate_dim = int(hidden_dims[-1])

    def forward(self, x, return_features=False):
        x = x.reshape(x.shape[0], -1)
        feats = x
        for block in self.hidden_blocks:
            feats = block(feats)
        logits = self.head(feats)
        if return_features:
            return logits, feats
        return logits

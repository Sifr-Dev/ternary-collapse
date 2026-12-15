# CIFAR-adapted VGG-11: channels [64,M,128,M,256,256,M,512,512,M,512,512,M]
# (width_mult scalable) -> AdaptiveAvgPool2d(1x1) -> 512 -> 512 -> 10.
from torch import nn

from ..quant.layers import BitConv2d, BitLinear, RMSNorm1d
from .mlp import _apply_kaiming


class VGG11(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        width_mult: float = 1.0,
        image_size: int = 32,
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
        self.quant = quant
        cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
        features = []
        cin = int(in_channels)
        conv_idx = 0
        spatial = int(image_size)
        for item in cfg:
            if item == "M":
                # 5 pools halve 32->1 exactly on CIFAR-10; on 28x28 FMNIST the
                # last pool would collapse 1x1->0x0, so it becomes identity.
                if spatial >= 2:
                    features.append(nn.MaxPool2d(kernel_size=2, stride=2))
                    spatial //= 2
                else:
                    features.append(nn.Identity())
            else:
                cout = int(item * float(width_mult))
                # quantize conv unless it is the stem and quant_first_last is False
                use_quant = quant == "b158" and (quant_first_last or conv_idx > 0)
                if use_quant:
                    conv = BitConv2d(
                        cin, cout, kernel_size=3, stride=1, padding=1, bias=True,
                        scale_mode=scale_mode, hysteresis=hysteresis,
                        pre_norm=bool(pre_quant_norm),
                    )
                else:
                    conv = nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1)
                block = [conv]
                if norm == "bn":
                    block.append(nn.BatchNorm2d(cout))
                elif norm == "ln":
                    block.append(nn.GroupNorm(1, cout))
                elif norm == "rms":
                    from ..quant.layers import RMSNorm2d
                    block.append(RMSNorm2d(cout))
                block.append(nn.ReLU(inplace=True))
                features.extend(block)
                cin = cout
                conv_idx += 1
        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = int(512 * float(width_mult))
        # Classifier: 512 -> 512 -> 10 (penultimate is first output, 512-d at width 1.0)
        # quant_first_last=False keeps the whole head FP32 (stem & head FP32).
        head_quant = quant == "b158" and quant_first_last
        if head_quant:
            fc1 = BitLinear(feat_dim, feat_dim, bias=True, scale_mode=scale_mode,
                            hysteresis=hysteresis, pre_norm=bool(pre_quant_norm))
            fc2 = BitLinear(feat_dim, num_classes, bias=True, scale_mode=scale_mode,
                            hysteresis=hysteresis, pre_norm=bool(pre_quant_norm))
        else:
            fc1 = nn.Linear(feat_dim, feat_dim)
            fc2 = nn.Linear(feat_dim, num_classes)
        clf = [fc1]
        if norm == "bn":
            clf.append(nn.BatchNorm1d(feat_dim))
        elif norm == "ln":
            clf.append(nn.LayerNorm(feat_dim))
        elif norm == "rms":
            clf.append(RMSNorm1d(feat_dim))
        clf.append(nn.ReLU(inplace=True))
        if dropout and float(dropout) > 0:
            clf.append(nn.Dropout(float(dropout)))
        clf.append(fc2)
        self.classifier = nn.Sequential(*clf)
        self.penultimate_dim = feat_dim
        self._init_mode = init_mode
        if init_mode == "kaiming":
            _apply_kaiming(self)
        elif init_mode != "default":
            raise ValueError(f"unknown init_mode {init_mode!r}")

    def forward(self, x, return_features=False):
        feats = self.features(x)
        feats = self.avgpool(feats).flatten(1)
        # penultimate = output of classifier up to (excluding) final linear
        pen = feats
        for mod in list(self.classifier)[:-1]:
            pen = mod(pen)
        logits = self.classifier[-1](pen) if isinstance(self.classifier[-1], (nn.Linear, BitLinear)) else self.classifier(pen)
        # The loop above already applied everything except the last module
        # when the last module is the final linear; recompute safely:
        if not isinstance(self.classifier[-1], (nn.Linear, BitLinear)):
            logits = pen
        if return_features:
            return logits, pen
        return logits

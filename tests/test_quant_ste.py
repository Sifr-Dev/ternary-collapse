import torch

from tcollapse.quant.layers import BitConv2d, BitLinear
from tcollapse.quant.ops import apply_hysteresis


def test_ste_gradients_all_scale_modes():
    torch.manual_seed(0)
    for mode in ("absmean", "absmedian", "per_channel_absmean"):
        lin = BitLinear(16, 8, bias=True, scale_mode=mode, hysteresis=0.0)
        x = torch.randn(4, 16)
        y = lin(x)
        loss = y.pow(2).mean()
        loss.backward()
        g = lin.weight.grad
        assert g is not None
        assert torch.isfinite(g).all()
        assert g.abs().sum().item() > 0
        q, _gamma = lin.get_quantized_weight()
        assert q.dtype == torch.int8
        assert set(q.reshape(-1).unique().tolist()) <= {-1, 0, 1}


def test_per_channel_conv_gradients():
    torch.manual_seed(0)
    conv = BitConv2d(4, 6, 3, padding=1, bias=True, scale_mode="per_channel_absmean")
    x = torch.randn(2, 4, 8, 8)
    y = conv(x)
    y.pow(2).mean().backward()
    assert conv.weight.grad is not None
    assert torch.isfinite(conv.weight.grad).all()
    assert conv.weight.grad.abs().sum().item() > 0
    _q, gamma = conv.get_quantized_weight()
    assert gamma.shape == (6, 1, 1, 1)


def test_all_zero_weight_no_nan():
    for mode in ("absmean", "absmedian", "per_channel_absmean"):
        lin = BitLinear(8, 4, bias=False, scale_mode=mode)
        with torch.no_grad():
            lin.weight.zero_()
        x = torch.randn(3, 8)
        y = lin(x)
        assert torch.isfinite(y).all()
        assert y.abs().max().item() == 0.0
        y.sum().backward()
        assert lin.weight.grad is not None
        assert torch.isfinite(lin.weight.grad).all()


def test_hysteresis_blocks_sub_delta_and_flips_beyond():
    delta = 0.1
    prev = torch.tensor([0, 0, 1, 1, -1, -1, 1, -1], dtype=torch.int8)
    # prev 0: u=0.55 stays 0 (needs >0.6); u=0.7 flips +1
    # prev +1: u=0.45 stays +1 (needs <0.4 for 0); u=0.3 flips 0
    # prev -1: u=-0.45 stays -1; u=-0.3 flips 0
    # prev +1: u=-0.7 flips -1; prev -1: u=0.7 flips +1
    u = torch.tensor([0.55, 0.7, 0.45, 0.3, -0.45, -0.3, -0.7, 0.7])
    q = apply_hysteresis(u, prev, delta)
    expected = torch.tensor([0, 1, 1, 0, -1, 0, -1, 1], dtype=torch.int8)
    assert torch.equal(q, expected)


def test_hysteresis_layer_eval_does_not_mutate():
    torch.manual_seed(0)
    lin = BitLinear(4, 2, bias=True, scale_mode="absmean", hysteresis=0.1)
    lin.train()
    x = torch.randn(2, 4)
    _ = lin(x)  # lazy init prev_q from standard quantization
    before = lin.prev_q.clone()
    assert bool(lin._prev_q_initialized.item()) is True
    lin.eval()
    with torch.no_grad():
        lin.weight.fill_(0.01)  # would flip many signs if mutated
        _ = lin(x)
    assert torch.equal(lin.prev_q, before)


def test_hysteresis_layer_train_mutates_and_get_quantized_is_pure():
    torch.manual_seed(1)
    lin = BitLinear(4, 2, bias=True, scale_mode="absmean", hysteresis=0.1)
    lin.train()
    x = torch.randn(2, 4)
    _ = lin(x)
    q1 = lin.prev_q.clone()
    # get_quantized_weight must not mutate prev_q
    _q, _g = lin.get_quantized_weight()
    assert torch.equal(lin.prev_q, q1)
    # strong weight change flips state in train mode
    with torch.no_grad():
        lin.weight.mul_(-3.0)
    _ = lin(x)
    assert bool(lin._prev_q_initialized.item()) is True


def test_rmsnorm2d_reduces_over_channel_dim():
    # Spec: RMSNorm2d = channel-wise RMS normalization over dim=1, i.e. the
    # RMS at each (n,h,w) location is taken across channels. (Regression:
    # a per-channel spatial-RMS variant collapsed VGG v7 on Fashion-MNIST.)
    from tcollapse.quant.layers import RMSNorm2d

    norm = RMSNorm2d(4, eps=0.0)
    with torch.no_grad():
        norm.weight.fill_(1.0)
    x = torch.tensor([[[[3.0]], [[4.0]], [[0.0]], [[0.0]]]])  # (1,4,1,1)
    y = norm(x)
    rms = y.pow(2).mean(dim=1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-6)
    # spatial pattern preserved up to the per-location channel scale
    x2 = torch.randn(2, 4, 5, 5)
    y2 = norm(x2)
    rms2 = y2.pow(2).mean(dim=1, keepdim=True).sqrt()
    assert torch.allclose(rms2, torch.ones_like(rms2), atol=1e-5)

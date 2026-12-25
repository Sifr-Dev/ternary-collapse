# Persistence tests for the hysteresis prev_q buffers.
#
# The prev_q / _prev_q_initialized buffers are registered persistent, so a
# stabilized (hysteresis) layer saved to a checkpoint and reloaded reproduces
# its training-time quantized filters bit-for-bit. These tests prove:
#   1. the buffers are part of state_dict;
#   2. a save/reload round-trip preserves prev_q exactly;
#   3. the reloaded layer's get_quantized_weight() is bit-identical to the
#      training-time one (and is prev_q-driven, not recomputed from W);
#   4. filter occupancy (3^9 unique patterns, D4 orbits, entropy) is identical;
#   5. eval-mode forward outputs are identical;
#   6. a pre-fix checkpoint (buffer keys absent) still loads when exactly
#      those keys are allowed missing, falling back to the standard
#      quantizer (the documented legacy path used by analyze_telemetry.py).
import io

import torch

from tcollapse.quant.layers import BitConv2d, BitLinear
from tcollapse.quant.ops import EPS, compute_gamma, standard_quantize_int
from tcollapse.telemetry.dictionary import compute_layer_metrics


def _stabilized_conv(seed=0):
    torch.manual_seed(seed)
    return BitConv2d(in_channels=8, out_channels=16, kernel_size=3,
                     bias=True, scale_mode="absmean", hysteresis=0.03)


def _populate_prev_q(layer, x):
    """One train-mode forward sets prev_q from the standard quantization."""
    layer.train()
    with torch.no_grad():
        layer(x)
    assert bool(layer._prev_q_initialized.item()) is True
    return layer


def _roundtrip(layer):
    buf = io.BytesIO()
    torch.save(layer.state_dict(), buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def test_buffers_are_in_state_dict():
    layer = _populate_prev_q(_stabilized_conv(), torch.randn(2, 8, 16, 16))
    sd = layer.state_dict()
    assert "prev_q" in sd and "_prev_q_initialized" in sd
    assert sd["prev_q"].dtype == torch.int8
    assert sd["prev_q"].shape == layer.weight.shape


def test_reload_preserves_prev_q_and_quantized_weights_bit_for_bit():
    x = torch.randn(2, 8, 16, 16)
    layer = _populate_prev_q(_stabilized_conv(), x)

    # Flip the latent weights AFTER the train step (no further forward): the
    # standard quantizer of the new W would differ from prev_q on most
    # entries. This proves the reloaded layer serves the persisted prev_q,
    # not a recomputation from W.
    with torch.no_grad():
        layer.weight.mul_(-1.0)

    q_train, gamma_train = layer.get_quantized_weight()
    sd = _roundtrip(layer)

    fresh = _stabilized_conv(seed=123)  # different RNG: weights come from the checkpoint
    missing, unexpected = fresh.load_state_dict(sd, strict=True)
    assert list(missing) == [] and list(unexpected) == []

    assert torch.equal(fresh.prev_q, layer.prev_q)
    assert bool(fresh._prev_q_initialized.item()) is True
    assert torch.equal(fresh.weight, layer.weight)

    q_reload, gamma_reload = fresh.get_quantized_weight()
    assert torch.equal(q_reload, q_train)
    assert torch.equal(gamma_reload, gamma_train)

    # q must be prev_q-driven: it differs from the standard quantization of
    # the (flipped) latent weights on at least some entries.
    gamma_std = compute_gamma(fresh.weight, fresh.scale_mode, EPS)
    q_std = standard_quantize_int(fresh.weight, gamma_std, EPS)
    assert not torch.equal(q_reload, q_std)


def test_reload_preserves_filter_occupancy_and_forward():
    x = torch.randn(2, 8, 16, 16)
    layer = _populate_prev_q(_stabilized_conv(), x)
    q_train, _ = layer.get_quantized_weight()
    m_train = compute_layer_metrics(q_train.numpy())

    fresh = _stabilized_conv(seed=7)
    fresh.load_state_dict(_roundtrip(layer))
    q_reload, _ = fresh.get_quantized_weight()
    m_reload = compute_layer_metrics(q_reload.numpy())

    assert m_reload["unique_raw"] == m_train["unique_raw"]
    assert m_reload["unique_d4"] == m_train["unique_d4"]
    assert m_reload["unique_d4z2"] == m_train["unique_d4z2"]
    assert m_reload["H_emp_raw"] == m_train["H_emp_raw"]
    assert m_reload["total_slices"] == m_train["total_slices"]

    layer.eval()
    fresh.eval()
    with torch.no_grad():
        assert torch.equal(layer(x), fresh(x))


def test_bitlinear_variant_roundtrip():
    torch.manual_seed(0)
    lin = BitLinear(16, 8, bias=True, scale_mode="absmean", hysteresis=0.03)
    x = torch.randn(4, 16)
    lin.train()
    with torch.no_grad():
        lin(x)
    q_train, gamma_train = lin.get_quantized_weight()

    fresh = BitLinear(16, 8, bias=True, scale_mode="absmean", hysteresis=0.03)
    fresh.load_state_dict(_roundtrip(lin), strict=True)
    q_reload, gamma_reload = fresh.get_quantized_weight()
    assert torch.equal(q_reload, q_train)
    assert torch.equal(gamma_reload, gamma_train)
    assert torch.equal(fresh.prev_q, lin.prev_q)


def test_prefix_checkpoint_without_buffers_falls_back_to_standard():
    # Pre-fix checkpoints (the committed seed-42 runs) lack prev_q and
    # _prev_q_initialized. Loading must succeed when exactly those keys are
    # allowed missing, and the reloaded layer must fall back to the standard
    # quantizer (the documented legacy telemetry path).
    layer = _populate_prev_q(_stabilized_conv(), torch.randn(2, 8, 16, 16))
    sd = {k: v for k, v in layer.state_dict().items()
          if k not in ("prev_q", "_prev_q_initialized")}

    fresh = _stabilized_conv(seed=11)
    missing, unexpected = fresh.load_state_dict(sd, strict=False)
    assert list(unexpected) == []
    assert sorted(missing) == ["_prev_q_initialized", "prev_q"]
    assert bool(fresh._prev_q_initialized.item()) is False

    q, gamma = fresh.get_quantized_weight()
    assert torch.equal(q, standard_quantize_int(fresh.weight, gamma, EPS))

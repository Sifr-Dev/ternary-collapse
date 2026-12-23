"""Packed 2-bit ternary 3x3 convolution in Triton.

Two paths, both exact against an unpacked FP32 ``torch.nn.functional.conv2d``
reference:

``ternary_conv2d`` (dense packed)
    Implicit GEMM. Weights are packed tap-major (9, OC, IC) at 2 bits, the
    kernel unpacks a (BO, BI) weight tile per tap in registers and accumulates
    through ``tl.dot`` in FP32. Cost is exactly ``BP * BO * BI * 9`` MACs plus
    decode, the same arithmetic as a normal convolution with 16x less weight
    traffic.

``ternary_conv2d_grouped`` (unique-codebook / grouped-tap)
    Exploits filter-state collapse. For each input channel the layer keeps a
    codebook of its unique 9-trit codes and an index per output channel
    (``kernels.pack.dedup_conv_codes``). The tap reduction
    ``V[p, u] = sum_k code[u, k] * x[p + shift_k]`` is computed once per unique
    code instead of once per output channel, and the outputs are assembled by
    a one-hot selector matmul ``Y += V @ S`` with ``S[u, o] = [idx[o, i] == u]``.
    With ``U`` codes per channel the arithmetic is
    ``BP * 9 * U + BP * U * OC`` against the dense ``BP * 9 * OC``, so the
    grouped path pays ``U * OC`` per pixel for the gather it cannot express
    natively (Triton 3.2 has no code-axis gather) and only wins when the
    collapse ratio is very small. ``bench_kernels.py`` sweeps that ratio and
    reports the measured crossover.

Both kernels assume stride 1 and padding 1 (every quantized conv in the VGG-11
CIFAR model of this repository uses exactly that), and FP32 activations.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_tile(packed, shift, mask):
    code = (packed >> shift) & 3
    trit = (code & 1) - (code >> 1)
    return tl.where(mask, trit, 0)


@triton.jit
def _ternary_conv_kernel(
    X, WP, G, BIAS, Y,
    NIMG, IC, OC, H, W, HW,
    sx_n, sx_c, sx_h, sx_w,
    sy_n, sy_c, sy_h, sy_w,
    KB,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRECISION: tl.constexpr,
    BP: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_o = tl.program_id(1)
    npix = NIMG * HW
    offs_p = pid_p * BP + tl.arange(0, BP)
    pmask = offs_p < npix
    n = offs_p // HW
    sp = offs_p % HW
    h = sp // W
    w = sp % W

    offs_o = pid_o * BO + tl.arange(0, BO)
    omask = offs_o < OC
    offs_i = tl.arange(0, BI)
    shift = ((offs_i % 4) * 2)[None, :]

    acc = tl.zeros((BP, BO), dtype=tl.float32)
    comp = tl.zeros((BP, BO), dtype=tl.float32)
    for i0 in range(0, IC, BI):
        ivec = i0 + offs_i
        imask = ivec < IC
        byte = (ivec // 4)[None, :]
        for k in tl.static_range(9):
            kh = k // 3 - 1
            kw = k % 3 - 1
            hi = h + kh
            wi = w + kw
            valid = pmask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            base = n[:, None] * sx_n + hi[:, None] * sx_h + wi[:, None] * sx_w
            src = base + ivec[None, :] * sx_c
            xv = tl.load(X + src, mask=valid[:, None] & imask[None, :], other=0.0)
            wp = tl.load(
                WP + (k * OC + offs_o)[:, None] * KB + byte,
                mask=omask[:, None] & imask[None, :],
                other=0,
            )
            wv = _unpack_tile(wp, shift, imask[None, :]).to(tl.float32)
            part = tl.dot(xv, tl.trans(wv), input_precision=PRECISION)
            y = part - comp
            t = acc + y
            comp = (t - acc) - y
            acc = t

    if PER_CHANNEL:
        g = tl.load(G + offs_o, mask=omask, other=1.0)
        acc = acc * g[None, :]
    else:
        g = tl.load(G)
        acc = acc * g
    if HAS_BIAS:
        b = tl.load(BIAS + offs_o, mask=omask, other=0.0)
        acc = acc + b[None, :]

    dst = n[:, None] * sy_n + offs_o[None, :] * sy_c + h[:, None] * sy_h + w[:, None] * sy_w
    tl.store(Y + dst, acc, mask=pmask[:, None] & omask[None, :])


@triton.jit
def _ternary_conv_grouped_kernel(
    X, CODES, IDX, NCNT, G, BIAS, Y,
    NIMG, IC, OC, H, W, HW,
    sx_n, sx_c, sx_h, sx_w,
    sy_n, sy_c, sy_h, sy_w,
    CST, CSU,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BP: tl.constexpr, BOP: tl.constexpr, BUB: tl.constexpr,
):
    pid_p = tl.program_id(0)
    npix = NIMG * HW
    offs_p = pid_p * BP + tl.arange(0, BP)
    pmask = offs_p < npix
    n = offs_p // HW
    sp = offs_p % HW
    h = sp // W
    w = sp % W
    offs_o = tl.arange(0, BOP)
    omask = offs_o < OC
    offs_u = tl.arange(0, BUB)
    offs_c = tl.arange(0, 16)

    acc = tl.zeros((BP, BOP), dtype=tl.float32)
    comp = tl.zeros((BP, BOP), dtype=tl.float32)
    for i in range(0, IC):
        oidx = tl.load(IDX + offs_o * IC + i, mask=omask, other=-1)
        ncode = tl.load(NCNT + i)
        base = i * CST
        # tap stack for this input channel, 9 taps padded to 16
        taps = tl.zeros((BP, 16), dtype=tl.float32)
        for k in tl.static_range(9):
            kh = k // 3 - 1
            kw = k % 3 - 1
            hi = h + kh
            wi = w + kw
            valid = pmask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            pbase = n * sx_n + hi * sx_h + wi * sx_w
            xv = tl.load(X + pbase + i * sx_c, mask=valid, other=0.0)
            taps += tl.where(offs_c[None, :] == k, xv[:, None], 0.0)
        for u0 in range(0, ncode, BUB):
            uvec = u0 + offs_u
            umask = uvec < ncode
            cb = tl.load(CODES + base + uvec[:, None] * CSU + offs_c[None, :], mask=umask[:, None], other=0)
            v = tl.dot(taps, tl.trans(cb.to(tl.float32)), input_precision="ieee")
            sel = (uvec[:, None] == oidx[None, :]).to(tl.float32)
            part = tl.dot(v, sel, input_precision="ieee")
            y = part - comp
            t = acc + y
            comp = (t - acc) - y
            acc = t

    if PER_CHANNEL:
        g = tl.load(G + offs_o, mask=omask, other=1.0)
        acc = acc * g[None, :]
    else:
        g = tl.load(G)
        acc = acc * g
    if HAS_BIAS:
        b = tl.load(BIAS + offs_o, mask=omask, other=0.0)
        acc = acc + b[None, :]

    dst = n[:, None] * sy_n + offs_o[None, :] * sy_c + h[:, None] * sy_h + w[:, None] * sy_w
    tl.store(Y + dst, acc, mask=pmask[:, None] & omask[None, :])


def _out_hw(n, ic, oc, h, w, x):
    return (n, oc, h, w)


def ternary_conv2d(x: torch.Tensor, packed_taps: torch.Tensor, gamma: torch.Tensor,
                   bias: torch.Tensor | None = None, precision: str = "ieee",
                   bp: int = 64, bo: int = 64, bi: int = 32,
                   warps: int = 4, stages: int = 2) -> torch.Tensor:
    """Dense packed ternary 3x3 conv (stride 1, padding 1)."""
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    x = x.contiguous()
    nimg, ic, h, w = x.shape
    oc, kb = packed_taps.shape[1], packed_taps.stride(1)
    out = torch.empty((nimg, oc, h, w), device=x.device, dtype=torch.float32)
    bias_arg = bias if bias is not None else x
    per_channel = gamma.numel() == oc and oc > 1
    grid = (triton.cdiv(nimg * h * w, bp), triton.cdiv(oc, bo))
    _ternary_conv_kernel[grid](
        x, packed_taps, gamma.reshape(-1).contiguous(), bias_arg, out,
        nimg, ic, oc, h, w, h * w,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        kb,
        PER_CHANNEL=per_channel,
        HAS_BIAS=bias is not None,
        PRECISION=precision,
        BP=bp, BO=bo, BI=bi,
        num_warps=warps, num_stages=stages,
    )
    return out


def ternary_conv2d_grouped(x: torch.Tensor, codes: torch.Tensor, idx: torch.Tensor, ncnt: torch.Tensor,
                           gamma: torch.Tensor, bias: torch.Tensor | None = None,
                           bp: int = 16, bub: int = 32) -> torch.Tensor:
    """Unique-codebook grouped-tap ternary 3x3 conv (stride 1, padding 1)."""
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    x = x.contiguous()
    nimg, ic, h, w = x.shape
    oc = idx.shape[0]
    bop = triton.next_power_of_2(oc)
    from .pack import codes_pad16
    dev = x.device
    if codes.device != dev:
        codes, idx, ncnt = codes.to(dev), idx.to(dev), ncnt.to(dev)
    codes = codes_pad16(codes).contiguous()
    idx = idx.contiguous()
    ncnt = ncnt.contiguous()
    cst, csu = codes.stride(0), codes.stride(1)
    out = torch.empty((nimg, oc, h, w), device=x.device, dtype=torch.float32)
    bias_arg = bias if bias is not None else x
    per_channel = gamma.numel() == oc and oc > 1
    grid = (triton.cdiv(nimg * h * w, bp),)
    _ternary_conv_grouped_kernel[grid](
        x, codes, idx, ncnt, gamma.reshape(-1).contiguous(), bias_arg, out,
        nimg, ic, oc, h, w, h * w,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        cst, csu,
        PER_CHANNEL=per_channel,
        HAS_BIAS=bias is not None,
        BP=bp, BOP=bop, BUB=bub,
        num_warps=8, num_stages=1,
    )
    return out


__all__ = ["ternary_conv2d", "ternary_conv2d_grouped"]

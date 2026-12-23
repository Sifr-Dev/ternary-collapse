"""Packed 2-bit ternary matmul in Triton.

Three kernels on top of :mod:`kernels.pack`:

``ternary_mm``
    Dense packed path. Loads the 2-bit packed weight tile, unpacks the trits in
    registers, accumulates in FP32 and applies the absmean scale afterwards.
    ``precision="ieee"`` forces plain FP32 FMAs (no TF32) so the result matches
    an unpacked FP32 reference to well below 1e-4; ``precision="tf32"`` trades
    that for tensor cores.

``ternary_mm_int8``
    Integer path: int8 activations times the unpacked int8 trits, int32
    accumulation through the imma tensor cores, exact integer parity by
    construction. The per-row activation scale is applied after the integer dot.

``ternary_mm_skipzero``
    Sparse-skip path for the zeros of the ternary weights: per output row a CSR
    list of nonzero columns and signs, so the kernel issues
    ``1 - zero_frac`` of the multiply-adds of the dense path at the cost of
    4 bytes of index per nonzero instead of 0.25 bytes of packed weight.

Conv counterparts live in :mod:`kernels.triton_conv`.
"""

import torch
import triton
import triton.language as tl

from .pack import PackedTernary, pack_trits, pad_k


@triton.jit
def _unpack_tile(packed, shift, mask):
    code = (packed >> shift) & 3
    trit = (code & 1) - (code >> 1)
    return tl.where(mask, trit, 0)


@triton.jit
def _ternary_mm_kernel(
    A, BP, G, BIAS, C,
    M, N, K,
    sa_m, sa_k,
    sb_n, sb_k,
    sc_m, sc_n,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRECISION: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    nbm = tl.cdiv(M, BM)
    pid_m = pid % nbm
    pid_n = pid // nbm

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    byte_off = offs_k // 4
    shift = ((offs_k % 4) * 2)[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    comp = tl.zeros((BM, BN), dtype=tl.float32)
    kbytes = sb_k
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        a = tl.load(
            A + offs_m[:, None] * sa_m + kk[None, :] * sa_k,
            mask=mask_m[:, None] & (kk[None, :] < K),
            other=0.0,
        )
        packed = tl.load(
            BP + offs_n[:, None] * sb_n + (k0 // 4 + byte_off)[None, :] * kbytes,
            mask=mask_n[:, None] & (kk[None, :] < K),
            other=0,
        )
        w = _unpack_tile(packed, shift, kk[None, :] < K).to(tl.float32)
        part = tl.dot(a, tl.trans(w), input_precision=PRECISION)
        # compensated accumulation: keeps the FP32 result within a few ulp of the
        # exact ternary sum instead of letting chunk round-off pile up
        y = part - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t

    if PER_CHANNEL:
        g = tl.load(G + offs_n, mask=mask_n, other=1.0)
        acc = acc * g[None, :]
    else:
        g = tl.load(G)
        acc = acc * g
    if HAS_BIAS:
        b = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
        acc = acc + b[None, :]

    tl.store(C + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _ternary_mm_int8_kernel(
    A, BP, SC, G, BIAS, C,
    M, N, K,
    sa_m, sa_k,
    sb_n, sb_k,
    sc_m, sc_n,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    nbm = tl.cdiv(M, BM)
    pid_m = pid % nbm
    pid_n = pid // nbm

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    byte_off = offs_k // 4
    shift = ((offs_k % 4) * 2)[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        a = tl.load(
            A + offs_m[:, None] * sa_m + kk[None, :] * sa_k,
            mask=mask_m[:, None] & (kk[None, :] < K),
            other=0,
        ).to(tl.int8)
        packed = tl.load(
            BP + offs_n[:, None] * sb_n + (k0 // 4 + byte_off)[None, :] * sb_k,
            mask=mask_n[:, None] & (kk[None, :] < K),
            other=0,
        )
        w = _unpack_tile(packed, shift, kk[None, :] < K).to(tl.int8)
        acc = tl.dot(a, tl.trans(w), acc)

    accf = acc.to(tl.float32)
    sx = tl.load(SC + offs_m, mask=mask_m, other=1.0)
    accf = accf * sx[:, None]
    if PER_CHANNEL:
        g = tl.load(G + offs_n, mask=mask_n, other=1.0)
        accf = accf * g[None, :]
    else:
        g = tl.load(G)
        accf = accf * g
    if HAS_BIAS:
        b = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
        accf = accf + b[None, :]
    tl.store(C + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n, accf, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _ternary_mm_skipzero_kernel(
    A, IDX, SGN, G, BIAS, C,
    M, N, K, NNZ,
    sa_m, sa_k,
    sn_n, sn_z,
    sc_m, sc_n,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BZ: tl.constexpr,
):
    # One program per output row block; each row walks its own nonzero list.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    nz = tl.load(NNZ + pid_n)
    acc = tl.zeros((BM,), dtype=tl.float32)
    zoff = tl.arange(0, BZ)
    for z0 in range(0, nz, BZ):
        z = z0 + zoff
        zmask = z < nz
        col = tl.load(IDX + pid_n * sn_n + z * sn_z, mask=zmask, other=0)
        sgn = tl.load(SGN + pid_n * sn_n + z * sn_z, mask=zmask, other=0).to(tl.float32)
        av = tl.load(
            A + offs_m[:, None] * sa_m + col[None, :] * sa_k,
            mask=mask_m[:, None] & zmask[None, :],
            other=0.0,
        )
        acc += tl.sum(av * sgn[None, :], axis=1)
    if PER_CHANNEL:
        acc = acc * tl.load(G + pid_n)
    else:
        acc = acc * tl.load(G)
    if HAS_BIAS:
        acc = acc + tl.load(BIAS + pid_n)
    tl.store(C + offs_m * sc_m + pid_n * sc_n, acc, mask=mask_m)


@triton.jit
def _ternary_mv_kernel(
    A, BP, G, BIAS, C,
    M, N, K,
    sa_m, sa_k,
    sb_n, sb_k,
    sc_m, sc_n,
    PER_CHANNEL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MPAD: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Small-M path: no masked rows, one FMA per unpacked weight.

    The tiled kernel rounds M up to BM >= 16 for tensor cores, which wastes 16x
    of the arithmetic at batch 1. Here the row axis is padded only to the next
    power of two of the real batch, so a batch-1 call does one multiply-add per
    weight, which is the best a 2-bit decode can do without tensor cores.
    """
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    offs_m = tl.arange(0, MPAD)
    mask_m = offs_m < M
    offs_k = tl.arange(0, BK)
    byte_off = offs_k // 4
    shift = ((offs_k % 4) * 2)[None, :]

    acc = tl.zeros((MPAD, BN), dtype=tl.float32)
    comp = tl.zeros((MPAD, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        kmask = kk < K
        a = tl.load(
            A + offs_m[:, None] * sa_m + kk[None, :] * sa_k,
            mask=mask_m[:, None] & kmask[None, :],
            other=0.0,
        )
        packed = tl.load(
            BP + offs_n[:, None] * sb_n + (k0 // 4 + byte_off)[None, :] * sb_k,
            mask=mask_n[:, None] & kmask[None, :],
            other=0,
        )
        w = _unpack_tile(packed, shift, kmask[None, :]).to(tl.float32)
        part = tl.sum(a[:, None, :] * w[None, :, :], axis=2)
        y = part - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t

    if PER_CHANNEL:
        g = tl.load(G + offs_n, mask=mask_n, other=1.0)
        acc = acc * g[None, :]
    else:
        g = tl.load(G)
        acc = acc * g
    if HAS_BIAS:
        b = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
        acc = acc + b[None, :]
    tl.store(C + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n, acc, mask=mask_m[:, None] & mask_n[None, :])



def _grid_mm(m, n, bm, bn):
    return (triton.cdiv(m, bm) * triton.cdiv(n, bn),)


def ternary_mm(x: torch.Tensor, pw: PackedTernary, bias: torch.Tensor | None = None,
               precision: str = "ieee", bm: int = 32, bn: int = 64, bk: int = 64,
               warps: int = 4, stages: int = 3, path: str = "auto") -> torch.Tensor:
    """Dense packed ternary matmul: y = x @ (gamma * Q)^T + bias.

    ``path="auto"`` uses the small-M kernel (no masked rows) for batch <= 16 and
    the tiled tensor-core-shaped kernel above that; pass ``path="dot"`` or
    ``path="mv"`` to force one. Both paths share the 2-bit decode and FP32
    compensated accumulation.
    """
    m, k = x.shape
    n = pw.n
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    x = x.contiguous()
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    bias_arg = bias if bias is not None else x
    use_mv = path == "mv" or (path == "auto" and m <= 16)
    if use_mv:
        mpad = 1 if m == 1 else (4 if m <= 4 else (8 if m <= 8 else 16))
        _ternary_mv_kernel[(triton.cdiv(n, bn),)](
            x, pw.packed, pw.gamma, bias_arg, out,
            m, n, k,
            x.stride(0), x.stride(1),
            pw.packed.stride(0), pw.packed.stride(1),
            out.stride(0), out.stride(1),
            PER_CHANNEL=pw.per_channel,
            HAS_BIAS=bias is not None,
            MPAD=mpad, BN=bn, BK=bk,
            num_warps=warps, num_stages=stages,
        )
        return out
    _ternary_mm_kernel[_grid_mm(m, n, bm, bn)](
        x, pw.packed, pw.gamma, bias_arg, out,
        m, n, k,
        x.stride(0), x.stride(1),
        pw.packed.stride(0), pw.packed.stride(1),
        out.stride(0), out.stride(1),
        PER_CHANNEL=pw.per_channel,
        HAS_BIAS=bias is not None,
        PRECISION=precision,
        BM=bm, BN=bn, BK=bk,
        num_warps=warps, num_stages=stages,
    )
    return out


def ternary_mm_int8(x_int8: torch.Tensor, x_scale: torch.Tensor, pw: PackedTernary,
                    bias: torch.Tensor | None = None, bm: int = 32, bn: int = 64, bk: int = 64,
                    warps: int = 4, stages: int = 3) -> torch.Tensor:
    """Integer path: int8 activations (with per-row scale) against int8 trits, int32 accumulate."""
    m, k = x_int8.shape
    n = pw.n
    x_int8 = x_int8.contiguous()
    out = torch.empty((m, n), device=x_int8.device, dtype=torch.float32)
    bias_arg = bias if bias is not None else x_int8.float()
    _ternary_mm_int8_kernel[_grid_mm(m, n, bm, bn)](
        x_int8, pw.packed, x_scale.reshape(-1).contiguous(), pw.gamma, bias_arg, out,
        m, n, k,
        x_int8.stride(0), x_int8.stride(1),
        pw.packed.stride(0), pw.packed.stride(1),
        out.stride(0), out.stride(1),
        PER_CHANNEL=pw.per_channel,
        HAS_BIAS=bias is not None,
        BM=bm, BN=bn, BK=bk,
        num_warps=warps, num_stages=stages,
    )
    return out


class SparseTernary:
    """CSR-style nonzero list of a ternary weight matrix (row major)."""

    __slots__ = ("idx", "sgn", "nnz", "n", "k", "gamma", "per_channel", "bias")

    def __init__(self, q: torch.Tensor, gamma: torch.Tensor, bias: torch.Tensor | None = None):
        n, k = q.shape
        nz = q != 0
        counts = nz.sum(dim=1).to(torch.int32)
        maxnz = int(counts.max().item()) if n else 0
        idx = torch.zeros((n, maxnz), dtype=torch.int32, device=q.device)
        sgn = torch.zeros((n, maxnz), dtype=torch.int8, device=q.device)
        for r in range(n):
            cols = torch.nonzero(nz[r], as_tuple=False).flatten()
            c = cols.numel()
            idx[r, :c] = cols.to(torch.int32)
            sgn[r, :c] = q[r, cols]
        self.idx = idx.contiguous()
        self.sgn = sgn.contiguous()
        self.nnz = counts.contiguous()
        self.n = n
        self.k = k
        self.gamma = gamma.reshape(-1).contiguous()
        self.per_channel = gamma.numel() == n and n > 1
        self.bias = bias

    def nbytes(self) -> int:
        total = self.idx.numel() * 4 + self.sgn.numel() * 1 + self.nnz.numel() * 4
        total += self.gamma.numel() * 4 if self.per_channel else 4
        if self.bias is not None:
            total += self.bias.numel() * 4
        return int(total)

    def nonzero_frac(self) -> float:
        return float(self.nnz.float().mean().item() / max(self.k, 1))


def ternary_mm_skipzero(x: torch.Tensor, sw: SparseTernary, bias: torch.Tensor | None = None,
                        bm: int = 16, bz: int = 64) -> torch.Tensor:
    m, k = x.shape
    n = sw.n
    x = x.float().contiguous()
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    bias_arg = bias if bias is not None else x
    _ternary_mm_skipzero_kernel[(n, triton.cdiv(m, bm))](
        x, sw.idx, sw.sgn, sw.gamma, bias_arg, out,
        m, n, k, sw.nnz,
        x.stride(0), x.stride(1),
        sw.idx.stride(0), sw.idx.stride(1),
        out.stride(0), out.stride(1),
        PER_CHANNEL=sw.per_channel,
        HAS_BIAS=bias is not None,
        BM=bm, BZ=bz,
        num_warps=4,
    )
    return out


def pack_matrix(q: torch.Tensor, gamma: torch.Tensor, bias: torch.Tensor | None = None) -> PackedTernary:
    return PackedTernary.from_trits(q, gamma, bias)


def quantize_absmax_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q, scale.reshape(-1)


__all__ = [
    "PackedTernary", "SparseTernary", "pack_trits", "pad_k", "pack_matrix",
    "ternary_mm", "ternary_mm_int8", "ternary_mm_skipzero", "quantize_absmax_int8",
    "noop_launch",
]


@triton.jit
def _noop_kernel(X):
    # Present only to calibrate the per-launch floor of this device with the
    # same measurement path the benchmarks use; it touches nothing.
    if tl.program_id(0) == 1 << 30:
        tl.store(X + 0, tl.load(X + 0))


def noop_launch(x: torch.Tensor) -> None:
    _noop_kernel[(1,)](x, num_warps=1)

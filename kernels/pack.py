"""2-bit ternary packing and codebook construction.

Trit code layout
----------------
A trit t in {-1, 0, +1} is stored as a 2-bit unsigned code c:

    t =  0  ->  c = 0b00
    t = +1  ->  c = 0b01
    t = -1  ->  c = 0b10
              (c = 0b11 is unused and decodes to 0)

so the decode is the branch-free integer expression

    t = (c & 1) - (c >> 1)

which is what the Triton kernels evaluate per element. Four codes are packed
per byte, little-endian: trit j of a byte sits at bits [2j, 2j + 1].

Dense packing gives exactly 2 bits per weight. For a (N, K) ternary matrix the
packed buffer is (N, ceil(K / 4)) uint8, i.e. 16x smaller than FP32 and 8x
smaller than FP16.

Codebook packing (conv)
-----------------------
A 3x3 ternary filter row is a 9-trit code. For a conv layer with weight
(OC, IC, 3, 3) there are OC * IC such codes. The codebook module deduplicates
the 9-trit codes per input channel, which is the structure the grouped-tap
kernel consumes:

    * ``codes``     (IC, U_max, 9) int8, unique codes per input channel,
                    padded with zeros up to U_max
    * ``idx``       (OC, IC) int32, codebook slot for each (out, in) pair
    * ``counts``    (IC,) int32, true number of unique codes per channel
    * ``n_average`` float, mean codes per channel divided by OC, the per-layer
                    dedup ratio (1 - n_average is the measured collapse
                    exploited by the grouped kernel)

All functions are pure torch, run on CPU or CUDA, and the Triton kernels in
``kernels.triton_linear`` / ``kernels.triton_conv`` consume their output
directly.
"""

import torch

TRITS_PER_BYTE = 4
CODE_ZERO = 0
CODE_POS = 1
CODE_NEG = 2


def pad_k(k: int) -> int:
    """Smallest multiple of 16 >= k (keeps packed rows 4-byte aligned)."""
    return (k + 15) // 16 * 16


def pack_trits(q: torch.Tensor) -> torch.Tensor:
    """Pack int8 trits (..., K) into uint8 (..., ceil(K/4)).

    q must hold only -1, 0, +1. Rows are padded to a multiple of 16 columns
    with zeros so every packed row is 4-byte aligned.
    """
    if q.dim() < 1:
        raise ValueError("pack_trits expects at least 1 dim")
    lead = q.shape[:-1]
    kk = pad_k(q.shape[-1])
    flat = q.reshape(-1, q.shape[-1]).to(torch.int16)
    if flat.shape[1] < kk:
        pad = torch.zeros((flat.shape[0], kk - flat.shape[1]), dtype=torch.int16, device=q.device)
        flat = torch.cat([flat, pad], dim=1)
    code = torch.where(flat > 0, torch.full_like(flat, CODE_POS), torch.full_like(flat, CODE_NEG))
    code = torch.where(flat == 0, torch.zeros_like(flat), code).to(torch.int32)
    code = code.reshape(-1, kk // TRITS_PER_BYTE, TRITS_PER_BYTE)
    shifts = torch.arange(TRITS_PER_BYTE, device=q.device, dtype=torch.int32) * 2
    packed = (code << shifts).sum(dim=-1).to(torch.uint8)
    return packed.reshape(*lead, kk // TRITS_PER_BYTE).contiguous()


def unpack_trits(packed: torch.Tensor, k: int, out_dtype: torch.dtype = torch.int8) -> torch.Tensor:
    """Reference decode of a packed buffer back to (..., k) trits."""
    lead = packed.shape[:-1]
    nb = packed.shape[-1]
    b = packed.reshape(-1, nb).to(torch.int32)
    shifts = torch.arange(TRITS_PER_BYTE, device=packed.device, dtype=torch.int32) * 2
    code = (b.unsqueeze(-1) >> shifts) & 3
    trip = (code & 1) - (code >> 1)
    trip = trip.reshape(-1, nb * TRITS_PER_BYTE)[:, :k]
    return trip.reshape(*lead, k).to(out_dtype)


def packed_numel_bytes(packed: torch.Tensor) -> int:
    return packed.numel()


def bits_per_param(q: torch.Tensor) -> float:
    """2 bits per ternary weight, for the packed dense path."""
    return 2.0


class PackedTernary:
    """Container for a packed ternary weight matrix plus its scales."""

    __slots__ = ("packed", "k", "n", "gamma", "per_channel", "bias")

    def __init__(self, packed, k, n, gamma, per_channel, bias=None):
        self.packed = packed
        self.k = int(k)
        self.n = int(n)
        self.gamma = gamma
        self.per_channel = bool(per_channel)
        self.bias = bias

    @classmethod
    def from_trits(cls, q: torch.Tensor, gamma: torch.Tensor, bias: torch.Tensor | None = None) -> "PackedTernary":
        n, k = q.shape
        per_channel = gamma.numel() == n and n > 1
        return cls(pack_trits(q.contiguous()), k, n, gamma.reshape(-1).contiguous(), per_channel, bias)

    def nbytes(self) -> int:
        total = self.packed.numel()
        if self.per_channel:
            total += self.gamma.numel() * 4
        else:
            total += 4
        if self.bias is not None:
            total += self.bias.numel() * 4
        return int(total)


def dedup_conv_codes(w: torch.Tensor) -> dict:
    """Deduplicate the 3x3 ternary codes of a conv weight (OC, IC, 3, 3).

    Returns the per-input-channel codebook (codes padded to U_max, idx, counts)
    and the dedup ratio n_average = mean_codes_per_channel / OC. Codes are
    ordered by descending multiplicity so the most shared codes come first,
    which keeps the most useful codes in the low slots when a kernel works on a
    truncated slice of the codebook.
    """
    if w.dim() != 4 or w.shape[2] != 3 or w.shape[3] != 3:
        raise ValueError("dedup_conv_codes expects (OC, IC, 3, 3)")
    oc, ic = w.shape[0], w.shape[1]
    wl = w.reshape(oc, ic, 9).to(torch.int64).cpu()
    shifted = (wl + 1)  # 0,1,2
    base3 = torch.tensor([3**i for i in range(9)], dtype=torch.int64)
    key = (shifted * base3).sum(dim=-1)  # (OC, IC) unique code id in [0, 3^9)
    counts = torch.zeros(ic, dtype=torch.int32)
    max_u = 1
    codes = torch.zeros((ic, oc, 9), dtype=torch.int8)
    idx = torch.zeros((oc, ic), dtype=torch.int32)
    for i in range(ic):
        col = key[:, i]
        uniq, inv, cnt = torch.unique(col, return_inverse=True, return_counts=True)
        order = torch.argsort(cnt, descending=True, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel())
        u = order.numel()
        max_u = max(max_u, u)
        # decode unique codes back to trits in the multiplicity order
        dec = uniq[order]
        digit = torch.zeros((u, 9), dtype=torch.int64)
        rem = dec.clone()
        for p in range(8, -1, -1):
            digit[:, p] = rem // (3**p)
            rem = rem % (3**p)
        codes[i, :u] = (digit - 1).to(torch.int8)
        idx[:, i] = rank[inv].to(torch.int32)
    counts = (idx.max(dim=0).values + 1).to(torch.int32)
    return {
        "codes": codes[:, :max_u].contiguous(),
        "idx": idx.contiguous(),
        "counts": counts,
        "n_average": float(counts.float().mean().item() / oc),
        "u_max": int(max_u),
        "oc": int(oc),
        "ic": int(ic),
    }


def pack_conv_taps(w: torch.Tensor) -> torch.Tensor:
    """Pack a ternary 3x3 conv weight (OC, IC, 3, 3) tap-major into uint8.

    Output layout is (9, OC, KB) with KB = pad_k(IC) / 4, tap-major so that a
    kernel reading one tap for a block of output channels walks contiguous
    bytes along the input-channel axis. Taps are ordered row-major,
    (kh, kw) = (k // 3, k % 3), matching the kernel's tap loop.
    """
    if w.dim() != 4 or w.shape[2] != 3 or w.shape[3] != 3:
        raise ValueError("pack_conv_taps expects (OC, IC, 3, 3)")
    oc, ic = w.shape[0], w.shape[1]
    per_tap = w.permute(2, 3, 0, 1).reshape(9, oc, ic).contiguous()
    return pack_trits(per_tap).contiguous()


def codes_pad16(codes: torch.Tensor) -> torch.Tensor:
    """Pad the 9-trit codebook axis to 16 so it satisfies tl.dot's K >= 16."""
    if codes.shape[-1] == 16:
        return codes
    pad = torch.zeros((*codes.shape[:-1], 16 - codes.shape[-1]), dtype=codes.dtype, device=codes.device)
    return torch.cat([codes, pad], dim=-1).contiguous()

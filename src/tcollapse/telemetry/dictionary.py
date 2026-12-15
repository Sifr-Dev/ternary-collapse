# Exact 3^9 base-3 bijection and precomputed D4 / D4xZ2 canonical orbit LUTs.
# Kernel 3x3 entries k_i in {-1,0,+1} flattened row-major (k_0..k_8):
#   id = sum((k_i + 1) * 3**i)  in {0, ..., 19682}
import numpy as np

_POW3 = (3 ** np.arange(9, dtype=np.int64))
N_IDS = 3**9  # 19683

_LUT_CACHE: dict[str, np.ndarray] = {}


def _to_numpy(Q):
    if hasattr(Q, "detach"):  # torch tensor
        return Q.detach().cpu().numpy()
    return np.asarray(Q)


def encode_kernels_3x3(Q) -> np.ndarray:
    # Q shape (..., 3, 3) with values in {-1,0,1}, or any array whose last
    # two dims are 3x3. Returns int32 ids with leading dims flattened shape
    # (prod(leading),).
    arr = _to_numpy(Q).astype(np.int64)
    if arr.shape[-2:] != (3, 3):
        raise ValueError(f"expected trailing 3x3 dims, got shape {arr.shape}")
    flat = arr.reshape(-1, 9)
    ids = ((flat + 1) * _POW3).sum(axis=1)
    return ids.astype(np.int32)


def encode_flat9(values) -> np.ndarray:
    # values: (M, 9) int array in {-1,0,1} -> ids (M,)
    arr = _to_numpy(values).astype(np.int64).reshape(-1, 9)
    return (((arr + 1) * _POW3).sum(axis=1)).astype(np.int32)


def decode_kernel_ids(ids) -> np.ndarray:
    # ids -> (len(ids), 3, 3) int8 kernels with values in {-1,0,1}
    ids_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    digits = (ids_arr[:, None] // _POW3[None, :]) % 3  # (N,9), digit for 3**i
    kernels = (digits - 1).astype(np.int8).reshape(-1, 3, 3)
    return kernels


def _encode_batch_kernels(kernels: np.ndarray) -> np.ndarray:
    flat = kernels.reshape(-1, 9).astype(np.int64)
    return (((flat + 1) * _POW3).sum(axis=1)).astype(np.int32)


def _d4_transforms(kernels: np.ndarray):
    # kernels: (N,3,3). Yield 8 D4 transforms as arrays (N,3,3).
    outs = []
    for base in (kernels, np.flip(kernels, axis=2)):
        for k in range(4):
            outs.append(np.rot90(base, k, axes=(1, 2)))
    return outs


def get_luts() -> tuple[np.ndarray, np.ndarray]:
    if "d4" in _LUT_CACHE and "d4z2" in _LUT_CACHE:
        return _LUT_CACHE["d4"], _LUT_CACHE["d4z2"]
    all_ids = np.arange(N_IDS, dtype=np.int64)
    kernels = decode_kernel_ids(all_ids).astype(np.int64)  # (19683,3,3)
    d4_min = np.full(N_IDS, N_IDS, dtype=np.int64)
    d4z2_min = np.full(N_IDS, N_IDS, dtype=np.int64)
    for t in _d4_transforms(kernels):
        enc = _encode_batch_kernels(t).astype(np.int64)
        np.minimum(d4_min, enc, out=d4_min)
        enc_neg = _encode_batch_kernels(-t).astype(np.int64)
        np.minimum(d4z2_min, enc, out=d4z2_min)
        np.minimum(d4z2_min, enc_neg, out=d4z2_min)
    d4_lut = d4_min.astype(np.int32)
    d4z2_lut = d4z2_min.astype(np.int32)
    _LUT_CACHE["d4"] = d4_lut
    _LUT_CACHE["d4z2"] = d4z2_lut
    return d4_lut, d4z2_lut


D4_LUT, D4Z2_LUT = get_luts()


def _entropy_from_counts(counts: np.ndarray, total: int) -> float:
    if total <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / float(total)
    return float(-np.sum(p * np.log2(p)))


def slices_from_quantized(Q) -> tuple[np.ndarray, np.ndarray]:
    # Returns (ids int32 (M,), flat values (M,9) int8).
    # Conv 3x3 weights (Cout,Cin,3,3): native slices.
    # Anything else (e.g. Linear 2D): flatten and chunk into consecutive 9s
    # (documented fallback so MLP layers get comparable collapse metrics).
    arr = _to_numpy(Q)
    if arr.ndim == 4 and arr.shape[2:] == (3, 3):
        flat = arr.reshape(-1, 9).astype(np.int64)
    else:
        flat_all = arr.reshape(-1).astype(np.int64)
        m = (flat_all.size // 9) * 9
        flat = flat_all[:m].reshape(-1, 9)
    if flat.size == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0, 9), dtype=np.int8)
    ids = encode_flat9(flat)
    return ids, flat.astype(np.int8)


def compute_layer_metrics(Q) -> dict:
    ids, flat = slices_from_quantized(Q)
    total = int(ids.shape[0])
    arr = _to_numpy(Q)
    if total == 0:
        return {
            "total_slices": 0,
            "unique_raw": 0,
            "unique_d4": 0,
            "unique_d4z2": 0,
            "zero_frac": 0.0,
            "pos_frac": 0.0,
            "neg_frac": 0.0,
            "all_zero_slice_frac": 0.0,
            "H_emp_raw": 0.0,
            "H_emp_d4": 0.0,
            "H_emp_d4z2": 0.0,
            "top10_mass": 0.0,
            "top_motifs": [],
        }
    uniq, counts = np.unique(ids, return_counts=True)
    order = np.lexsort((uniq, -counts))  # count desc, then id asc
    # lexsort keys: last is primary; use argsort on (-count, id) explicitly:
    order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), int(uniq[i])))
    top_counts_sorted = counts[order] if len(order) else counts

    d4_ids = D4_LUT[ids]
    d4z2_ids = D4Z2_LUT[ids]
    _, c_d4 = np.unique(d4_ids, return_counts=True)
    _, c_d4z2 = np.unique(d4z2_ids, return_counts=True)

    vals = arr.astype(np.int64).reshape(-1)
    n = max(int(vals.size), 1)
    zero_frac = float(np.mean(vals == 0)) if vals.size else 0.0
    pos_frac = float(np.mean(vals == 1)) if vals.size else 0.0
    neg_frac = float(np.mean(vals == -1)) if vals.size else 0.0
    all_zero = float(np.mean(np.all(flat == 0, axis=1))) if total else 0.0

    top_motifs = [[int(uniq[i]), int(counts[i])] for i in order[:16]]
    top10_mass = float(top_counts_sorted[:10].sum() / total) if total else 0.0

    return {
        "total_slices": total,
        "unique_raw": int(len(uniq)),
        "unique_d4": int(len(np.unique(d4_ids))),
        "unique_d4z2": int(len(np.unique(d4z2_ids))),
        "zero_frac": zero_frac,
        "pos_frac": pos_frac,
        "neg_frac": neg_frac,
        "all_zero_slice_frac": all_zero,
        "H_emp_raw": _entropy_from_counts(counts, total),
        "H_emp_d4": _entropy_from_counts(c_d4, total),
        "H_emp_d4z2": _entropy_from_counts(c_d4z2, total),
        "top10_mass": top10_mass,
        "top_motifs": top_motifs,
    }

# Matched-sparsity analytical i.i.d. null model.
# Given per-entry probabilities (z_l, p_pos, p_neg) and M slices, exact:
#   H_null  = 9 * H_2(z_l, p_pos, p_neg)          (bits, 0*log2(0)=0)
#   E[U]    = sum over 55 compositions c * (1 - (1-p)^M)
# Excess structural collapse: delta_H_struct = H_null - H_emp_raw,
# collapse_ratio = unique_raw / max(E[U_null], 1e-9).
import math

import numpy as np


def _binary_entropy_bits(probs) -> float:
    h = 0.0
    for p in probs:
        p = float(p)
        if p > 0.0:
            h -= p * math.log2(p)
    return h


def null_entropy(z_l: float, p_pos: float, p_neg: float) -> float:
    return 9.0 * _binary_entropy_bits([z_l, p_pos, p_neg])


def _compositions_9():
    for n0 in range(10):
        for npos in range(10 - n0):
            nneg = 9 - n0 - npos
            yield n0, npos, nneg


def expected_unique_null(M: int, z_l: float, p_pos: float, p_neg: float) -> float:
    M = int(M)
    if M <= 0:
        return 0.0
    total = 0.0
    for n0, npos, nneg in _compositions_9():
        # multiplicity 9! / (n0! npos! nneg!)
        c = math.factorial(9) // (math.factorial(n0) * math.factorial(npos) * math.factorial(nneg))
        # pattern probability in float64; 0**0 treated as 1 via math.pow guard
        def _pow(base, exp):
            if exp == 0:
                return 1.0
            if base <= 0.0:
                return 0.0
            return float(base) ** exp

        p = _pow(z_l, n0) * _pow(p_pos, npos) * _pow(p_neg, nneg)
        if p >= 1.0:
            contrib = float(c) * 1.0
        elif p <= 0.0:
            contrib = 0.0
        else:
            contrib = float(c) * float(-np.expm1(np.float64(M) * np.log1p(np.float64(-p))))
        total += contrib
    return float(total)


def null_metrics(M: int, z_l: float, p_pos: float, p_neg: float, unique_raw: int, h_emp_raw: float) -> dict:
    h_null = null_entropy(z_l, p_pos, p_neg)
    e_u = expected_unique_null(M, z_l, p_pos, p_neg)
    return {
        "H_null": float(h_null),
        "E_U_null": float(e_u),
        "delta_H_struct": float(h_null - float(h_emp_raw)),
        "collapse_ratio": float(unique_raw) / max(float(e_u), 1e-9),
    }

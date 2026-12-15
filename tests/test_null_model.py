import numpy as np

from tcollapse.telemetry.dictionary import encode_flat9
from tcollapse.telemetry.null_model import expected_unique_null, null_entropy


def _mc_trials(M, z, p_pos, p_neg, trials=200, seed=0):
    # E[U]: mean per-trial unique count. H: entropy of the pattern
    # distribution estimated from all trials pooled (200*M samples).
    # A per-trial plug-in entropy is a downward-biased estimator of the
    # population entropy (it is capped at log2(M) bits, below the dense
    # analytic value), so pooling is the correct Monte Carlo estimator here.
    rng = np.random.default_rng(seed)
    uniques = np.empty(trials)
    pooled_ids = []
    for t in range(trials):
        u = rng.random((M, 9))
        vals = np.empty_like(u, dtype=np.int64)
        vals[u < z] = 0
        vals[(u >= z) & (u < z + p_pos)] = 1
        vals[u >= z + p_pos] = -1
        ids = encode_flat9(vals)
        pooled_ids.append(ids)
        uniques[t] = len(np.unique(ids))
    _u, counts = np.unique(np.concatenate(pooled_ids), return_counts=True)
    p = counts / counts.sum()
    pooled_entropy = -np.sum(p * np.log2(p))
    return uniques.mean(), pooled_entropy


def test_null_sparse_regime_matches_mc():
    M, z, pp, pn = 8192, 0.7, 0.15, 0.15
    e_u = expected_unique_null(M, z, pp, pn)
    h_null = null_entropy(z, pp, pn)
    mc_u, mc_h = _mc_trials(M, z, pp, pn, trials=200, seed=0)
    assert abs(mc_u - e_u) / e_u < 0.01, f"E_U analytic={e_u} mc={mc_u}"
    assert abs(mc_h - h_null) / h_null < 0.01, f"H analytic={h_null} mc={mc_h}"


def test_null_dense_regime_matches_mc():
    M, z, pp, pn = 8192, 0.2, 0.4, 0.4
    e_u = expected_unique_null(M, z, pp, pn)
    h_null = null_entropy(z, pp, pn)
    mc_u, mc_h = _mc_trials(M, z, pp, pn, trials=200, seed=1)
    assert abs(mc_u - e_u) / e_u < 0.01, f"E_U analytic={e_u} mc={mc_u}"
    assert abs(mc_h - h_null) / h_null < 0.01, f"H analytic={h_null} mc={mc_h}"


def test_null_edge_cases():
    # deterministic all-zero: p=1 pattern only
    assert expected_unique_null(100, 1.0, 0.0, 0.0) == 1.0
    assert null_entropy(1.0, 0.0, 0.0) == 0.0
    # uniform ternary: H = 9*log2(3)
    assert abs(null_entropy(1 / 3, 1 / 3, 1 / 3) - 9 * np.log2(3)) < 1e-9
    # M=0
    assert expected_unique_null(0, 0.5, 0.25, 0.25) == 0.0

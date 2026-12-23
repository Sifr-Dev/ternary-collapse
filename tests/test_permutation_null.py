# Invariant and ground-truth checks for the spatial-permutation null.
# The estimator decides whether D4 orbit concentration reflects real 2D geometry,
# so it must (a) use a genuine D4 canonical form, (b) preserve the statistics it
# claims to preserve, and (c) be calibrated under the null while retaining power.
import numpy as np
import pytest

from tcollapse.telemetry.dictionary import D4Z2_LUT, D4_LUT, N_IDS, encode_flat9, decode_kernel_ids


def _all_kernels() -> np.ndarray:
    return decode_kernel_ids(np.arange(N_IDS)).reshape(N_IDS, 9).astype(np.int8)


def _d4_permutations() -> list:
    # D4 acting on the nine positions, as permutations of flattened row-major index
    perms = []
    grid = np.arange(9).reshape(3, 3)
    for base in (grid, np.flip(grid, axis=1)):
        for k in range(4):
            t = np.rot90(base, k)
            perms.append(t.reshape(-1).tolist())
    return perms


def test_d4_lut_is_canonical():
    # Applying any D4 transform must not change the canonical orbit id.
    kernels = _all_kernels()
    ids = encode_flat9(kernels)
    canon = D4_LUT[ids]
    for perm in _d4_permutations():
        moved = kernels[:, perm]
        assert np.array_equal(D4_LUT[encode_flat9(moved)], canon)
    # canonical ids are themselves fixed points and are one per orbit
    assert np.array_equal(D4_LUT[canon], canon)
    assert len(np.unique(canon)) == len(np.unique(D4_LUT))


def test_d4z2_includes_negation():
    kernels = _all_kernels()
    ids = encode_flat9(kernels)
    assert np.array_equal(D4Z2_LUT[ids], D4Z2_LUT[encode_flat9(-kernels)])
    assert np.all(D4Z2_LUT[ids] <= D4_LUT[ids])


def test_common_permutation_preserves_position_marginals():
    rng = np.random.default_rng(0)
    flat = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(512, 9), p=[0.2, 0.6, 0.2])
    perm = rng.permutation(9)
    moved = flat[:, perm]
    # column j of the permuted layer is column perm[j] of the original, so the
    # layer's per-position marginals are carried over exactly, not resampled
    for j in range(9):
        assert np.array_equal(moved[:, j], flat[:, perm[j]])
    assert sorted(np.sort(flat, axis=0).T.tolist()) == sorted(np.sort(moved, axis=0).T.tolist())


def test_filter_permutation_preserves_each_multiset():
    rng = np.random.default_rng(1)
    flat = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(256, 9), p=[0.2, 0.6, 0.2])
    pf = np.argsort(rng.random((flat.shape[0], 9)), axis=1)
    moved = np.take_along_axis(flat, pf, axis=1)
    assert np.array_equal(np.sort(flat, axis=1), np.sort(moved, axis=1))


def _perm_null(flat: np.ndarray, n_perm: int, mode: str, seed: int):
    rng = np.random.default_rng(seed)
    obs = D4_LUT[encode_flat9(flat)]
    u_obs = int(np.unique(obs).size)
    null = np.empty(n_perm, dtype=np.int64)
    for b in range(n_perm):
        if mode == "layer":
            x = flat[:, rng.permutation(9)]
        else:
            x = np.take_along_axis(flat, np.argsort(rng.random((flat.shape[0], 9)), axis=1), axis=1)
        null[b] = np.unique(D4_LUT[encode_flat9(x)]).size
    p = (int((null <= u_obs).sum()) + 1) / (n_perm + 1)
    return u_obs, float(null.mean()), p


def _motif_bank() -> np.ndarray:
    return np.array([
        [1, 0, -1, 1, 0, -1, 1, 0, -1],
        [1, 1, 1, 0, 0, 0, -1, -1, -1],
        [1, 1, 0, 1, 0, -1, 0, -1, -1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 1, 0, 1],
        [0, 1, 0, 1, -1, 1, 0, 1, 0],
    ], dtype=np.int8)


@pytest.mark.parametrize("mode", ["filter", "layer"])
def test_null_is_calibrated_on_spatially_unstructured_layer(mode):
    # Composition overdispersed, arrangement uniform given it: no 2D geometry,
    # so the null must not reject (checked over several draws).
    ps = []
    for rep in range(6):
        rng = np.random.default_rng(500 + rep)
        probs = np.array([0.6, 0.2, 0.2])
        temp = rng.choice([0.35, 1.0, 2.2], size=512, p=[0.4, 0.4, 0.2])
        flat = np.empty((512, 9), dtype=np.int8)
        for i in range(512):
            p = probs ** temp[i]
            flat[i] = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=9, p=p / p.sum())
        ps.append(_perm_null(flat, 200, mode, 900 + rep)[2])
    assert np.mean(np.asarray(ps) < 0.05) <= 1.0 / 3.0


@pytest.mark.parametrize("mode", ["filter", "layer"])
def test_null_detects_genuine_2d_geometry(mode):
    rng = np.random.default_rng(7)
    bank = _motif_bank()
    flat = bank[rng.integers(0, bank.shape[0], size=512)].copy()
    flip = rng.random(flat.shape) < 0.15
    flat[flip] = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=int(flip.sum()))
    u_obs, u_null, p = _perm_null(flat, 300, mode, 11)
    assert u_null > u_obs
    assert p < 0.05


def test_layer_mode_raw_pattern_count_is_degenerate():
    # A common permutation is a bijection on the pattern multiset, so the raw
    # pattern count cannot move: its permutation p-value must be exactly 1.
    rng = np.random.default_rng(3)
    bank = _motif_bank()
    flat = bank[rng.integers(0, bank.shape[0], size=256)].copy()
    obs = int(np.unique(encode_flat9(flat)).size)
    counts = []
    for _ in range(50):
        x = flat[:, rng.permutation(9)]
        counts.append(int(np.unique(encode_flat9(x)).size))
    assert set(counts) == {obs}


def test_filter_mode_raw_pattern_count_has_power():
    rng = np.random.default_rng(4)
    bank = _motif_bank()
    flat = bank[rng.integers(0, bank.shape[0], size=256)].copy()
    obs = int(np.unique(encode_flat9(flat)).size)
    null = []
    for _ in range(200):
        pf = np.argsort(rng.random((flat.shape[0], 9)), axis=1)
        x = np.take_along_axis(flat, pf, axis=1)
        null.append(int(np.unique(encode_flat9(x)).size))
    assert np.mean(null) > 2 * obs

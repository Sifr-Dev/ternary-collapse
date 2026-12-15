import numpy as np

from tcollapse.telemetry.dictionary import (
    D4Z2_LUT,
    D4_LUT,
    N_IDS,
    decode_kernel_ids,
    encode_kernels_3x3,
    encode_flat9,
)


def test_exhaustive_encode_decode_invertible():
    ids = np.arange(N_IDS, dtype=np.int32)
    kernels = decode_kernel_ids(ids)
    assert kernels.shape == (N_IDS, 3, 3)
    assert set(np.unique(kernels).tolist()) == {-1, 0, 1}
    back = encode_kernels_3x3(kernels)
    assert np.array_equal(back, ids)
    # decode(encode) round trip on random kernels
    rng = np.random.default_rng(0)
    rand_k = rng.integers(-1, 2, size=(500, 3, 3)).astype(np.int8)
    rt = decode_kernel_ids(encode_kernels_3x3(rand_k))
    assert np.array_equal(rt, rand_k)


def test_burnside_unique_counts():
    assert N_IDS == 19683
    assert len(np.unique(D4_LUT)) == 2862
    assert len(np.unique(D4Z2_LUT)) == 1444
    assert D4_LUT.dtype == np.int32 and D4Z2_LUT.dtype == np.int32
    assert D4_LUT.shape == (19683,) and D4Z2_LUT.shape == (19683,)


def _d4_transformed(kernels):
    outs = []
    for base in (kernels, np.flip(kernels, axis=2)):
        for k in range(4):
            outs.append(np.rot90(base, k, axes=(1, 2)))
    return outs


def test_d4_orbit_invariance_all_transforms():
    rng = np.random.default_rng(1)
    kernels = rng.integers(-1, 2, size=(256, 3, 3)).astype(np.int64)
    ids = encode_kernels_3x3(kernels)
    for t in _d4_transforms(kernels):
        tids = encode_kernels_3x3(t)
        assert np.array_equal(D4_LUT[tids], D4_LUT[ids])
        # sign flip leaves D4 orbit LUT generally changed but D4Z2 invariant
        nids = encode_kernels_3x3(-t)
        assert np.array_equal(D4Z2_LUT[nids], D4Z2_LUT[ids])


def test_d4z2_sign_flip_invariance():
    rng = np.random.default_rng(2)
    kernels = rng.integers(-1, 2, size=(256, 3, 3)).astype(np.int64)
    ids = encode_kernels_3x3(kernels)
    nids = encode_kernels_3x3(-kernels)
    assert np.array_equal(D4Z2_LUT[nids], D4Z2_LUT[ids])
    # every D4Z2 canonical representative is <= its D4 representative's orbit min setwise:
    # D4Z2 unique count strictly smaller
    assert len(np.unique(D4Z2_LUT)) < len(np.unique(D4_LUT))
    # canonical ids are fixed points of their own LUTs
    reps = np.unique(D4_LUT)
    assert np.array_equal(D4_LUT[reps], reps)
    reps2 = np.unique(D4Z2_LUT)
    assert np.array_equal(D4Z2_LUT[reps2], reps2)


def test_encode_flat9_matches_kernels():
    rng = np.random.default_rng(3)
    flat = rng.integers(-1, 2, size=(128, 9))
    a = encode_flat9(flat)
    b = encode_kernels_3x3(flat.reshape(-1, 3, 3))
    assert np.array_equal(a, b)

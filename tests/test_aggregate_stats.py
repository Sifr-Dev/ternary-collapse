# Checks on the scoreboard statistics: the CI, the exact sign-flip test and the
# verdict mapping are what every Phase 2 claim number passes through.
import importlib.util
import itertools
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "phase2_aggregate", os.path.join(REPO, "scripts", "phase2_aggregate.py"))
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def test_mean_ci95_matches_manual_t_interval():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    out = agg.mean_ci95(vals)
    arr = np.asarray(vals)
    half = agg.t_crit95(4) * arr.std(ddof=1) / np.sqrt(5)
    assert out["n"] == 5
    assert np.isclose(out["mean"], arr.mean())
    assert np.isclose(out["ci95"][0], arr.mean() - half)
    assert np.isclose(out["ci95"][1], arr.mean() + half)


def test_signflip_is_exact_over_all_patterns():
    # With n = 5 there are 32 patterns; the minimum one-sided p is 1/32.
    diffs = [1.0, 1.0, 1.0, 1.0, 1.0]
    out = agg.signflip_p(diffs, one_sided=True)
    assert out["n_sign_patterns"] == 32
    assert np.isclose(out["p_one_sided_greater"], 1.0 / 32.0)
    assert np.isclose(out["p_two_sided"], 2.0 / 32.0)
    assert out["n"] == 5


def test_signflip_is_brute_force_correct():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.3, 1.0, size=5)
    obs = float(np.mean(diffs))
    stats = [float(np.mean(diffs * np.asarray(s))) for s in itertools.product((1, -1), repeat=5)]
    expect_one = float(np.mean(np.asarray(stats) >= obs - 1e-15))
    expect_two = float(np.mean(np.abs(stats) >= abs(obs) - 1e-15))
    out = agg.signflip_p(diffs, one_sided=True)
    assert np.isclose(out["p_one_sided_greater"], expect_one)
    assert np.isclose(out["p_two_sided"], expect_two)


def test_verdict_mapping():
    assert agg.verdict([0.1, 0.5], 0.01, "gt") == "survives"
    assert agg.verdict([-0.5, -0.1], 0.01, "gt") == "falsified"
    assert agg.verdict([-0.1, 0.1], 0.9, "gt") == "inconclusive"
    assert agg.verdict([-0.5, -0.1], 0.01, "lt") == "survives"
    assert agg.verdict([-0.2, 0.2], 0.9, "zero") == "survives"
    assert agg.verdict([0.1, 0.3], 0.01, "zero") == "falsified"
    assert agg.verdict(None, None, "gt") == "inconclusive"


def test_cohens_dz_and_hedges_g():
    # a zero-variance difference has no defined standardized effect size
    assert agg.cohens_dz([1.0, 1.0, 1.0]) is None
    dz = agg.cohens_dz([0.5, 1.0, 1.5])
    d = np.asarray([0.5, 1.0, 1.5])
    assert np.isclose(dz, d.mean() / d.std(ddof=1))
    g = agg.hedges_g([1.0, 1.2, 1.4, 1.6], [0.0, 0.2, 0.4, 0.6])
    assert g is not None and g > 1.0

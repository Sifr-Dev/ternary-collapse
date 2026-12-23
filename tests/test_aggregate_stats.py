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


def _synthetic_receipts(tmp_path):
    # Known-answer receipts: naive arm 0.04 less accurate than FP32 and 0.03
    # less than stabilized, excess collapse 0.12, ternary erank 120 lower.
    import json
    rng = np.random.default_rng(0)
    seeds = [42, 137, 256, 512, 1024]
    arms = {"mlp": {"fp32": "m5_aug_smooth_fp32_peak", "naive": "m6_b158_naive",
                    "stab": "m7_b158_stabilized"}}
    per_run = {}
    for arm, run in arms["mlp"].items():
        acc = {"fp32": 0.90, "naive": 0.86, "stab": 0.89}[arm]
        per_run[f"cifar10|mlp|{run}"] = {
            "seeds": seeds,
            "best_val_acc": {"values": [acc + float(rng.normal(0, 0.002)) for _ in seeds]},
            "weighted_excess_collapse": {"values": [0.12 + float(rng.normal(0, 0.005))
                                                    for _ in seeds]},
            "weighted_collapse_ratio": {
                "values": [{"naive": 0.80, "stab": 0.93, "fp32": 0.99}[arm]
                           + float(rng.normal(0, 0.005)) for _ in seeds]},
        }
    # per-layer records: the stabilized arm quantizes two of the four layers, so
    # the matched-layer comparison runs over the two shared layers only.
    runs_tel = []
    for arm, run in arms["mlp"].items():
        names = ["h0", "h1", "h2", "head"] if arm == "naive" else ["h1", "h2"]
        cr = {"naive": 0.78, "stab": 0.94, "fp32": 0.99}[arm]
        for s in seeds:
            runs_tel.append({
                "dataset": "cifar10", "family": "mlp", "run_id": run, "seed": s,
                "layers": [{"layer": n, "total_slices": 100, "collapse_ratio": cr}
                           for n in names]})
    per_run["mlp"] = arms["mlp"]
    json.dump({"runs": runs_tel, "cross_seed": {"per_run": per_run}},
              open(tmp_path / "multiseed_telemetry.json", "w"))

    runs = []
    for arm in ("naive", "stab"):
        for s in seeds:
            runs.append({"dataset": "cifar10", "family": "mlp", "run_id": arms["mlp"][arm],
                         "seed": s, "aggregate": {"primary_null_mode": "filter",
                                                  "weighted_d4_enrichment_ratio": 1.9,
                                                  "weighted_d4_enrichment_ratio_informative": 2.4,
                                                  "max_layer_p_informative": 0.002},
                         "layers": {"L0": {"filter": {"d4z2_enrichment_ratio": 2.9,
                                                      "d4z2_perm_p_value": 0.002}}}})
    json.dump({"runs": runs}, open(tmp_path / "permutation_null.json", "w"))

    sruns = []
    for arm, run in arms["mlp"].items():
        for s in seeds:
            er = 300.0 if arm == "naive" else 420.0
            sruns.append({"dataset": "cifar10", "family": "mlp", "run_id": run, "seed": s,
                          "snapshots": {"final": {"weights": {"w": {"erank": er}}}}})
    json.dump({"runs": sruns}, open(tmp_path / "spectral.json", "w"))
    return tmp_path


def test_claim_directions_end_to_end(tmp_path):
    import pytest
    pytest.importorskip("scipy")
    art = _synthetic_receipts(tmp_path)
    out = art / "sb.json"
    assert agg.main(["--artifacts", str(art), "--allow-missing",
                     "--out-json", str(out), "--out-md", str(art / "sb.md")]) == 0
    import json
    sb = json.load(open(out))
    by = {c["id"]: c for c in sb["claims"]}
    assert by["C1_excess_collapse_vs_sparsity_null"]["verdict"] == "survives"
    assert by["C2_naive_more_collapse_than_stabilized"]["verdict"] == "survives"
    assert by["C3_naive_accuracy_cost"]["verdict"] == "survives"
    assert by["C4_stabilized_recovers_accuracy"]["verdict"] == "survives"
    assert by["C2b_naive_more_collapse_matched_layers"]["verdict"] == "survives"
    assert by["C7_ternary_weights_lower_effective_rank"]["verdict"] == "survives"
    assert by["C6_d4_enrichment_vs_spatial_permutation (filter null)"]["verdict"] == "survives"

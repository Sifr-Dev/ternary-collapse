# Regression checks on the spectral probe's weight spectra: the ternary arms
# must yield weight matrices even though BitLinear/BitConv2d are not subclasses
# of nn.Linear/nn.Conv2d, and an FP32 arm must not be reported as quantized.
import importlib.util
import os
import tomllib

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "probe_spectral", os.path.join(REPO, "scripts", "probe_spectral.py"))
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

from tcollapse.engine.train import build_model


def _model(cfg_name: str, ds_name: str = "cifar10"):
    with open(os.path.join(REPO, "configs", cfg_name), "rb") as fh:
        model_cfg = tomllib.load(fh)["model"]
    with open(os.path.join(REPO, "configs", "datasets", f"{ds_name}.toml"), "rb") as fh:
        ds_cfg = tomllib.load(fh)["dataset"]
    return build_model(model_cfg, ds_cfg)


def test_ternary_arm_reports_quantized_weight_spectra():
    model = _model("week1_mlp/m6_b158_naive.toml")
    w = ps.weight_matrices(model, quant_only=True)
    assert len(w) == 4
    kinds = {v["kind"] for v in w.values()}
    assert kinds == {"ternary_quantized"}
    for v in w.values():
        assert v["erank"] > 0 and v["srank"] >= 1.0


def test_fp32_arm_reports_fp32_weight_spectra():
    model = _model("week1_mlp/m5_aug_smooth_fp32_peak.toml")
    w = ps.weight_matrices(model, quant_only=False)
    assert w and {v["kind"] for v in w.values()} == {"fp32"}
    assert ps.weight_matrices(model, quant_only=True) == {}


def test_spectrum_block_on_a_rank_one_matrix():
    mat = torch.outer(torch.arange(1.0, 9.0), torch.arange(1.0, 6.0)).numpy()
    blk = ps.spectrum_block(mat)
    # one nonzero singular value: effective rank 1, stable rank 1
    assert abs(blk["erank"] - 1.0) < 1e-9
    assert abs(blk["srank"] - 1.0) < 1e-9
    assert list(blk["shape"]) == [8, 5]

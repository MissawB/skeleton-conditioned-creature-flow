"""scripts/head_set_metrics.py: set measures, draws and run parsing, on synthetic distances."""
import numpy as np
import pytest

from scripts.head_set_metrics import nearest_summary, parse_run, set_metrics, stratified_draws


def _dist(x, y):
    return np.abs(x[:, None] - y[None])


def test_set_metrics_same_distribution_and_collapsed():
    rng = np.random.default_rng(0)
    r = rng.normal(size=400)
    g = rng.normal(size=400)
    same = set_metrics(_dist(g, r), _dist(g, g), _dist(r, r))
    assert same["nna"] == pytest.approx(0.5, abs=0.06)
    assert same["cov"] > 0.5
    collapsed = np.full(400, 0.0) + 1e-3 * rng.normal(size=400)     # every generated sample at the mode
    bad = set_metrics(_dist(collapsed, r), _dist(collapsed, collapsed), _dist(r, r))
    assert bad["cov"] < 0.1
    assert bad["nna"] > 0.9
    assert bad["mmd"] > same["mmd"]


def test_stratified_draws_keep_proportions():
    groups = np.array(["animal"] * 50 + ["humanoid"] * 150)
    draws = stratified_draws(groups, {"animal": 5, "humanoid": 12}, draws=3)
    for idx in draws:
        assert len(idx) == 17 and len(set(idx.tolist())) == 17
        assert (groups[idx] == "animal").sum() == 5


def test_nearest_summary_and_parse_run():
    real = np.array([1.0, 2.0, 3.0, 4.0])
    s = nearest_summary(np.array([1.5, 2.0, np.inf, 3.0]), real)
    assert s["no_head"] == 1 and s["worse_than_real"] == 0.5
    assert parse_run("build/v2/val.npz:cible=cible essai 15,retrouvé") == \
        ("build/v2/val.npz", {"cible": "cible essai 15", "retrouvé": "retrouvé"})
    assert parse_run(r"C:\x\val.npz:généré=code_flow")[0] == r"C:\x\val.npz"
    with pytest.raises(ValueError):
        parse_run("C:val")

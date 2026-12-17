"""scripts/latent_probe.py: spectrum, anchor matching and the order gap, on synthetic anchors."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scripts.latent_probe import aligned_to_template, joint_rows, match_anchors, order_gap, probe, spectrum


def _anchors(n=300, a=8, d=4, shuffle=True, seed=0):
    """n joints sharing one template of a anchors (positions and latents tied to them), small noise, shuffled order."""
    rng = np.random.default_rng(seed)
    base_pos, base_lat = rng.normal(size=(a, 3)) * 2, rng.normal(size=(a, d))
    pos = base_pos + 0.05 * rng.normal(size=(n, a, 3))
    lat = base_lat + 0.05 * rng.normal(size=(n, a, d))
    if shuffle:
        for k in range(n):
            p = rng.permutation(a)
            pos[k], lat[k] = pos[k][p], lat[k][p]
    return pos, lat


def test_spectrum_isotropic_and_low_rank():
    rng = np.random.default_rng(0)
    iso = spectrum(rng.normal(size=(20000, 8)))
    assert iso["viv"] == pytest.approx(1.0, abs=0.03)
    assert iso["participation"] == pytest.approx(8.0, rel=0.05)
    low = rng.normal(size=(20000, 1)) @ np.ones((1, 8))       # one direction holds everything
    tied = spectrum(low + 1e-3 * rng.normal(size=low.shape))
    assert tied["viv"] < 0.45 and tied["participation"] < 1.1


def test_match_anchors_recovers_permutation():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(8, 3))
    perm = rng.permutation(8)
    b = a[perm]
    m = match_anchors(a, b)
    assert np.allclose(b[m], a)


def test_order_gap_sees_shuffled_orders():
    pos, lat = _anchors(shuffle=True)
    gap = order_gap(pos, lat, np.arange(20), k=3, candidates=10)
    assert gap["swapped"] > 0.9
    assert gap["latents_matched"] < 0.3 * gap["latents_rank"]
    assert gap["positions_matched"] < 0.3 * gap["positions_rank"]
    steady = order_gap(*_anchors(shuffle=False), np.arange(20), k=3, candidates=10)
    assert steady["swapped"] == 0.0
    assert steady["latents_matched"] == pytest.approx(steady["latents_rank"])


def test_alignment_lowers_viv_of_shuffled_anchors():
    pos, lat = _anchors(shuffle=True)
    flat = lambda p, l: np.concatenate([p.reshape(len(p), -1), l.reshape(len(l), -1)], 1)
    a_pos, a_lat = aligned_to_template(pos, lat)
    assert spectrum(flat(a_pos, a_lat))["viv"] < 0.5 * spectrum(flat(pos, lat))["viv"]


def test_probe_on_targets_with_a_missing_anchor():
    pos, lat = _anchors(n=60, d=4)
    codes = np.random.default_rng(2).normal(size=(60, 5))
    pos[3, 2] = 1e4                                  # a missing anchor: the joint is left out
    targets = {"a": {"codes": codes[:30], "positions": pos[:30], "latents": lat[:30]},
               "b": {"codes": codes[30:], "positions": pos[30:], "latents": lat[30:]}}
    heads = {"a": np.arange(30) < 15}
    rows = joint_rows(targets, ["a", "b"], heads)
    assert len(rows["head"]) == 59 and rows["head"].sum() == 14
    stats = {"codes_mean": np.zeros(5), "codes_std": np.ones(5), "positions_mean": np.zeros(3),
             "positions_std": np.ones(3), "latents_mean": np.zeros(4), "latents_std": np.ones(4)}
    out = probe(rows, stats, picks=5)
    assert set(out) == {"all", "head"}
    assert out["head"]["joints"] == 14
    assert out["all"]["order_gap"]["swapped"] > 0.5

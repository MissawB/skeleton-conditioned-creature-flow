import numpy as np
import torch
from data.axl.appendages import extend_rig
from pipeline.creature_eval import distance_to_skeleton


def stick_with_antennae(sides=(1,)):
    """A vertical stick (one bone) and, at its top, a 0.8-long antenna towards +x for each side in sides (+1 / -1)."""
    rng = np.random.default_rng(0)
    joints = np.array([[0., 0, 0], [0., 0.5, 0]])
    parents = np.array([-1, 0])
    body = np.c_[np.zeros(400), np.linspace(0, 0.5, 400), np.zeros(400)] + rng.normal(0, 0.01, (400, 3))
    antennae = [np.c_[s * np.linspace(0.05, 0.8, 300), np.full(300, 0.5), np.zeros(300)] for s in sides]
    return np.vstack([body] + antennae), joints, parents


def far_share(points, joints, parents):
    d = distance_to_skeleton(torch.tensor(points, dtype=torch.float32), torch.tensor(joints, dtype=torch.float32),
                             torch.tensor(parents))
    return (d > 0.25).float().mean().item()


def chain(parents, j, original):
    """Joints from j up to (excluded) the first original joint."""
    out = []
    while j >= original:
        out.append(j)
        j = parents[j]
    return out


def test_antenna_gets_a_chain_that_covers_it():
    pts, j, p = stick_with_antennae()
    out = extend_rig(pts, j, p)
    assert out["added"] >= 5
    assert far_share(pts, out["joints"], out["parents"]) < 0.01
    assert (out["point_joint"][:400] == -1).all()          # the body keeps its skin


def test_no_far_region_adds_nothing():
    pts, j, p = stick_with_antennae()
    out = extend_rig(pts[:400], j, p)
    assert out["added"] == 0 and (out["point_joint"] == -1).all()
    assert np.array_equal(out["joints"], j) and np.array_equal(out["parents"], p)


def test_separate_regions_get_separate_branches():
    pts, j, p = stick_with_antennae(sides=(1, -1))
    out = extend_rig(pts, j, p)
    added = np.arange(len(j), len(out["joints"]))
    side = np.sign(out["joints"][added, 0])
    for k, a in enumerate(added):
        # every joint of a chain lies on the same side as the joint it starts from
        assert all(np.sign(out["joints"][c, 0]) == side[k] for c in chain(out["parents"], a, len(j)))
    assert far_share(pts, out["joints"], out["parents"]) < 0.01


def test_bones_per_creature_are_capped():
    pts, j, p = stick_with_antennae()
    assert extend_rig(pts, j, p, step=0.01, max_bones=4)["added"] <= 4


def test_extend_rig_is_deterministic():
    pts, j, p = stick_with_antennae()
    a, b = extend_rig(pts, j, p), extend_rig(pts, j, p)
    assert np.array_equal(a["joints"], b["joints"]) and np.array_equal(a["point_joint"], b["point_joint"])

import numpy as np

from scripts.head_retrieval import (canonical_head, gather_codes, head_descriptor, merged_rig, nearest_donor,
                                    transplant)


def _rig(shift=0.0):
    # root 0 - neck 1 - head top 2 - left ear 3, right ear 4, snout 5 - snout tip 6
    joints = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [-0.3, 2.3, 0], [0.3, 2.3, 0], [0, 2.1, 0.4], [0, 2.1, 0.8]], float)
    joints[3:] += shift
    return joints, np.array([-1, 0, 1, 2, 2, 2, 5])


def test_canonical_order_is_depth_first_largest_subtree_first_then_by_side():
    joints, parents = _rig()
    order, signature = canonical_head(joints, parents, 2)
    assert order.tolist() == [2, 5, 6, 3, 4]          # snout (2 joints) first, then the ears left to right
    assert signature == (3, 1, 0, 0, 0)


def test_same_structure_gives_the_same_signature_whatever_the_joint_numbers():
    joints, parents = _rig()
    perm = np.array([0, 1, 2, 4, 3, 6, 5])            # renumber the ears and the snout joints
    inv = np.argsort(perm)
    j2 = joints[perm]
    p2 = np.array([inv[parents[perm[k]]] if parents[perm[k]] >= 0 else -1 for k in range(len(perm))])
    o1, s1 = canonical_head(joints, parents, 2)
    o2, s2 = canonical_head(j2, p2, int(inv[2]))
    assert s1 == s2
    assert np.allclose(j2[o2], joints[o1])


def _entry(j, p, top=2):
    o, s = canonical_head(j, p, top)
    return (s, head_descriptor(j, p, o), o)


def test_exact_mode_takes_the_closest_head_of_the_same_structure():
    joints, parents = _rig()
    sig, mine, _ = _entry(joints, parents)
    library = {"far": _entry(*_rig(0.2)), "near": _entry(*_rig(0.01)), "other": ((1, 0), mine, np.array([2, 3]))}
    donor, dist, rows, how = nearest_donor(sig, mine, library, mode="exact")
    assert (donor, how) == ("near", "exact") and rows.tolist() == list(range(5))
    donor, *_ = nearest_donor(sig, mine, library, exclude="near", mode="exact")
    assert donor == "far"


def test_rigid_mode_ignores_the_structure():
    joints, parents = _rig()
    sig, mine, _ = _entry(joints, parents)
    library = {"same_but_far": _entry(*_rig(0.2)), "other_structure": ((9,), mine, np.arange(5))}
    donor, dist, rows, how = nearest_donor(sig, mine, library, mode="rigid")
    assert (donor, how, rows) == ("other_structure", "rigid", None) and dist < 1e-6


def test_auto_mode_poses_far_exact_donors_rigidly():
    joints, parents = _rig()
    sig, mine, _ = _entry(joints, parents)
    library = {"far": _entry(*_rig(0.2))}
    assert nearest_donor(sig, mine, library, mode="auto", max_distance=0.1)[3] == "rigid"
    assert nearest_donor(sig, mine, library, mode="auto", max_distance=10.0)[3] == "exact"


def test_one_joint_heads_are_told_apart_by_neck_and_size():
    joints, parents = _rig()
    leaf = np.array([-1, 0, 1])                 # root - neck - a one-joint head
    small, big = joints[:3].copy(), joints[:3] * 3.0
    sig, mine, _ = _entry(small, leaf)
    library = {"big": _entry(big, leaf), "small": _entry(small * 1.05, leaf)}
    assert nearest_donor(sig, mine, library, mode="exact")[0] == "small"
    assert nearest_donor(sig, mine, library, mode="rigid")[0] == "small"


def test_transplant_writes_only_the_head_rows_in_order():
    J, A = 7, 2
    target = {"codes": np.zeros((J, 4)), "positions": np.zeros((J, A, 3)), "latents": np.zeros((J, A, 5))}
    donor = {k: np.arange(v.size, dtype=float).reshape(v.shape) + 1 for k, v in target.items()}
    out = transplant(target, donor, np.array([2, 5]), np.array([3, 4]))
    assert np.all(out["codes"][[0, 1, 3, 4, 6]] == 0)
    assert np.array_equal(out["codes"][2], donor["codes"][3]) and np.array_equal(out["latents"][5], donor["latents"][4])


def test_merged_rig_poses_the_donor_head_on_the_creature_neck():
    joints, parents = _rig()
    order, _ = canonical_head(joints, parents, 2)
    # the donor: the same creature turned a quarter turn about z and moved away
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    donor = joints @ rot.T + 5.0
    j, p, rows, d_rows = merged_rig(joints, parents, order, donor, parents, order)
    assert rows.tolist() == [0, 1] and d_rows.tolist() == order.tolist()
    assert np.allclose(j, joints[np.concatenate([[0, 1], order])], atol=1e-5)   # back where the creature's head was
    assert p[2] == 1 and all(-1 <= q < len(j) for q in p)
    codes = gather_codes({"codes": np.zeros((7, 2)), "positions": np.zeros((7, 1, 3)), "latents": np.zeros((7, 1, 2))},
                         {"codes": np.ones((7, 2)), "positions": np.ones((7, 1, 3)), "latents": np.ones((7, 1, 2))}, rows, d_rows)
    assert codes["codes"].shape == (7, 2) and codes["codes"][:2].sum() == 0 and codes["codes"][2:].min() == 1

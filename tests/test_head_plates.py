import numpy as np
from scripts.head_plates import head_couples


def test_head_couples_keep_the_hand_picked_then_add_random_animal_pairs():
    known = [f"a{k}" for k in range(10)] + ["h0", "h1"]
    groups = {u: ("humanoid" if u.startswith("h") else "animal") for u in known}
    hand = [("a0", "a1", "x", "y"), ("a2", "zz", "x", "y")]         # the second names an unknown parent
    couples = head_couples(known, groups, hand, extra=5, excluded={("a3", "a4"): "no skull bone"}, seed=0)
    assert couples[0] == ("a0", "a1") and len(couples) == 6
    assert all(groups[u] == "animal" for c in couples for u in c)
    assert len({frozenset(c) for c in couples}) == 6 and all(a != b for a, b in couples)
    assert ("a3", "a4") not in couples and ("a4", "a3") not in couples
    assert head_couples(known, groups, hand, extra=5, seed=0) == head_couples(known, groups, hand, extra=5, seed=0)


def test_head_couples_drop_an_excluded_hand_picked_couple():
    known = ["a0", "a1", "a2"]
    groups = dict.fromkeys(known, "animal")
    assert head_couples(known, groups, [("a0", "a1", "x", "y")], extra=0, excluded={("a0", "a1"): "why"}) == []


def _dog_child():
    from types import SimpleNamespace
    from tests.test_chimera import dog
    d = dog()
    return SimpleNamespace(joints=d.joints, parents=d.parents, presence=np.ones(len(d.joints)),
                           parent_presence=[np.ones(len(d.joints)), np.ones(len(d.joints))])


def test_regenerated_head_moves_only_the_mask(monkeypatch):
    from data.axl.chimera_n import head_joints, union_skeleton
    from scripts import chimera_plates
    from scripts.head_plates import regenerated_head
    from tests.test_chimera import dog
    from tests.test_field_blend_regenerate import _MaskFlow
    monkeypatch.setattr(chimera_plates, "faded_cloud", lambda ds, i, presence, num, rng: np.zeros((num, 3), np.float32))
    start = np.array([[0.51, 0.11, 0.0], [0.49, 0.098, 0.0], [0.5, -1.0, 0.2], [0.75, 0.42, 0.0]], np.float32)
    head = head_joints(union_skeleton([dog()]))
    regen, mask, moved = regenerated_head(_MaskFlow(), None, [0, 1], _dog_child(), (0.5, 0.5), start, head,
                                          t0=0.3, neck_band=0.03, device="cpu")
    assert mask.tolist() == [True, True, False, True]
    assert moved == 0.0 and np.array_equal(regen[~mask], start[~mask]) and np.allclose(regen[mask], 2 * start[mask])


def test_regenerated_head_without_head_returns_the_start_without_sampling():
    from scripts.head_plates import regenerated_head
    from tests.test_field_blend_regenerate import _MaskFlow
    flow = _MaskFlow()
    start = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
    regen, mask, moved = regenerated_head(flow, None, [0, 1], _dog_child(), (0.5, 0.5), start, np.zeros(14, bool),
                                          t0=0.3, neck_band=0.03, device="cpu")
    assert flow.calls == [] and np.array_equal(regen, start) and not mask.any() and moved == 0.0


def test_dominant_parent_reads_the_weights_of_the_first_head_joint_part():
    from types import SimpleNamespace
    import numpy as np
    from scripts.head_plates import dominant_parent
    head = np.array([False, False, True, True])
    child = SimpleNamespace(part=np.array([0, 0, 1, 1]), weights=np.array([[0.9, 0.1], [0.3, 0.7]]))
    assert dominant_parent(child, head) == 1
    child.weights = np.array([[0.1, 0.9], [0.5, 0.5]])
    assert dominant_parent(child, head) == 0                 # a tie goes to the first parent


def test_neck_pieces_join_the_neck_to_the_head():
    import numpy as np
    from data.axl.chimera_n import head_joints, union_skeleton
    from scripts.head_plates import neck_pieces
    from tests.test_chimera import dog
    d = dog()
    rng = np.random.default_rng(0)
    cloud = rng.uniform(-1, 1, size=(20000, 3)) * 0.05 + d.joints[2]          # a ball around the head's base
    assert neck_pieces(cloud, d, head_joints(union_skeleton([d]))) == 1
    assert neck_pieces(cloud[:0], d, head_joints(union_skeleton([d]))) == 0


def _cylinder(start, end, n, seed, radius=0.1):
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.uniform(start, end, n)
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([x, radius * np.cos(a), radius * np.sin(a)], axis=1)


def _neck_rig():
    import numpy as np
    from types import SimpleNamespace
    rig = SimpleNamespace(joints=np.array([[0.0, 0, 0], [1.0, 0, 0], [1.6, 0, 0], [1.3, -0.3, 0]]),
                          parents=np.array([-1, 0, 1, 1]))
    return rig, np.array([False, False, True, False])          # head: the bone 1 -> 2; neck: 0 -> 1; a leg 1 -> 3


def test_neck_pieces_count_a_head_torn_from_its_neck_apart():
    import numpy as np
    from scripts.head_plates import neck_pieces
    rig, head = _neck_rig()
    whole = _cylinder(0.0, 1.6, 40000, 0)
    assert neck_pieces(whole, rig, head) == 1
    torn = whole[(whole[:, 0] < 0.96) | (whole[:, 0] > 1.04)]
    assert neck_pieces(torn, rig, head) == 2


def test_neck_pieces_leave_out_a_body_part_near_the_head():
    import numpy as np
    from scripts.head_plates import neck_pieces
    rig, head = _neck_rig()
    d = np.random.default_rng(1).normal(size=(3000, 3))
    ball = np.array([1.3, -0.2, 0.0]) + 0.03 * d / np.linalg.norm(d, axis=1, keepdims=True)   # on the leg, apart
    assert neck_pieces(np.concatenate([_cylinder(0.0, 1.6, 40000, 0), ball]), rig, head) == 1


def test_face_pass_coverage_of_a_parent_alone_is_whole():
    from data.axl.chimera_n import union_skeleton
    from pipeline.head_measure import head_segment, head_zone
    from scripts.face_pass_coverage import parent_coverage, pure_drift
    from tests.test_chimera import dog
    d = dog()
    u = union_skeleton([d])
    head = head_zone(u, [d])
    segment = head_segment(u, head)
    row = parent_coverage(u, 0, d, head, segment)
    assert row["covered"] == 1.0 and row["zone_held"] == 1.0 and row["attach_role"] == "member"
    assert pure_drift([d], u, head, segment) == [0.0]

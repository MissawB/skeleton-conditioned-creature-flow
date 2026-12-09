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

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

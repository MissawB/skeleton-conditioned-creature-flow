import numpy as np
from data.axl.chimera import ABSENT, CARRIER, Skeleton, arc_params, chain_features, fuse, match_chains, split_chains

# root 0 -> spine 1 -> neck 2 -> head 3 ; root 0 -> tail 4 -> 5 ;
# legs: 1 -> 6 -> 7 (front L, z>0), 1 -> 8 -> 9 (front R), 0 -> 10 -> 11 (hind L), 0 -> 12 -> 13 (hind R)
DOG_PARENTS = np.array([-1, 0, 1, 2, 0, 4, 1, 6, 1, 8, 0, 10, 0, 12])
DOG_JOINTS = np.array([[0, 0, 0], [0.5, 0.1, 0], [0.7, 0.3, 0], [0.8, 0.5, 0], [-0.3, 0.1, 0], [-0.6, 0.2, 0],
                       [0.5, -0.5, 0.2], [0.5, -1, 0.2], [0.5, -0.5, -0.2], [0.5, -1, -0.2],
                       [0, -0.5, 0.2], [0, -1, 0.2], [0, -0.5, -0.2], [0, -1, -0.2]], float)
# root 0 -> spine 1 -> neck 2 -> head 3 ; root 0 -> tail 4 ; legs 0 -> 5 -> 6 (L), 0 -> 7 -> 8 (R) ;
# wings 1 -> 9 -> 10 (L), 1 -> 11 -> 12 (R), horizontal, never on the ground
BIRD_PARENTS = np.array([-1, 0, 1, 2, 0, 0, 5, 0, 7, 1, 9, 1, 11])
BIRD_JOINTS = np.array([[0, 0, 0], [0.3, 0.1, 0], [0.5, 0.4, 0], [0.6, 0.6, 0], [-0.4, 0, 0],
                        [0, -0.5, 0.15], [0, -1, 0.15], [0, -0.5, -0.15], [0, -1, -0.15],
                        [0.3, 0.3, 0.3], [0.3, 0.3, 0.6], [0.3, 0.3, -0.3], [0.3, 0.3, -0.6]], float)


def dog(appendage=None):
    return Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(),
                    np.zeros(len(DOG_PARENTS), bool) if appendage is None else appendage)


def bird():
    return Skeleton(BIRD_JOINTS.copy(), BIRD_PARENTS.copy(), np.zeros(len(BIRD_PARENTS), bool))


def nodes_of(chains):
    return [tuple(c.nodes.tolist()) for c in chains]


def test_split_chains_cuts_at_branches():
    chains = split_chains(DOG_PARENTS)
    assert nodes_of(chains)[0] == (0,)
    assert set(nodes_of(chains)) == {(0,), (1,), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)}
    neck = nodes_of(chains).index((2, 3))
    assert nodes_of(chains)[chains[neck].parent] == (1,) and chains[neck].attach == 1
    assert chains[0].attach == -1 and chains[0].parent == -1


def test_split_chains_single_chain():
    chains = split_chains(np.array([-1, 0, 1, 2]))
    assert nodes_of(chains) == [(0, 1, 2, 3)]


def test_chain_features_ground_side_and_appendage():
    flags = np.zeros(14, bool)
    flags[[4, 5]] = True
    skel = dog(flags)
    chains = split_chains(skel.parents)
    feats = dict(zip(nodes_of(chains), chain_features(skel, chains)))
    assert all(feats[c]["ground"] for c in [(6, 7), (8, 9), (10, 11), (12, 13)])
    assert not feats[(2, 3)]["ground"] and not feats[(4, 5)]["ground"]
    assert feats[(6, 7)]["side"] > 0 and feats[(8, 9)]["side"] < 0
    assert feats[(4, 5)]["appendage"] and not feats[(2, 3)]["appendage"]
    assert feats[(1,)]["descendants"] == 7 and feats[(0,)]["descendants"] == 14
    assert np.allclose(feats[(2, 3)]["start"], DOG_JOINTS[1]) and np.allclose(feats[(2, 3)]["end"], DOG_JOINTS[3])
    assert np.isclose(feats[(6, 7)]["length"], np.linalg.norm(DOG_JOINTS[6] - DOG_JOINTS[1]) + 0.5)


def _match(a, b):
    ca, cb = split_chains(a.parents), split_chains(b.parents)
    return ca, cb, match_chains(a, ca, b, cb)


def test_match_same_skeleton_matches_every_chain():
    ca, cb, m = _match(dog(), dog())
    assert m == {i: i for i in range(len(ca))}


def test_match_bird_wings_stay_unmatched():
    ca, cb, m = _match(dog(), bird())
    a_nodes, b_nodes = nodes_of(ca), nodes_of(cb)
    matched_b = {b_nodes[j] for j in m.values()}
    assert (9, 10) not in matched_b and (11, 12) not in matched_b
    pairs = {a_nodes[i]: b_nodes[j] for i, j in m.items()}
    legs = {a: b for a, b in pairs.items() if b in [(5, 6), (7, 8)]}
    assert len(legs) == 2
    for a, b in legs.items():
        assert np.sign(DOG_JOINTS[a[0], 2]) == np.sign(BIRD_JOINTS[b[0], 2])
    dog_legs = [(6, 7), (8, 9), (10, 11), (12, 13)]
    assert sum(leg not in pairs for leg in dog_legs) == 2


def test_match_never_crosses_sides():
    mirror = dog()
    mirror.joints[:, 2] *= -1
    ca, cb, m = _match(dog(), mirror)
    fa = chain_features(dog(), ca)
    fb = chain_features(mirror, cb)
    for i, j in m.items():
        assert not (abs(fa[i]["side"]) > 0.05 and abs(fb[j]["side"]) > 0.05 and fa[i]["side"] * fb[j]["side"] < 0)


def test_match_allows_centre_chains_whatever_their_sign():
    parents = np.array([-1, 0, 1, 0, 3])
    joints = np.array([[0, 0, 0], [-0.5, 0, 0.01], [-1, 0, 0.01], [0.5, 0.2, 0], [1, 0.3, 0]], float)
    other = joints.copy()
    other[1:3, 2] = -0.01
    a = Skeleton(joints, parents, np.zeros(5, bool))
    b = Skeleton(other, parents.copy(), np.zeros(5, bool))
    ca, cb, m = _match(a, b)
    tail = nodes_of(ca).index((1, 2))
    assert m.get(tail) == nodes_of(cb).index((1, 2))


def test_match_appendage_only_with_appendage():
    flags = np.zeros(14, bool)
    flags[[6, 7]] = True
    ca, cb, m = _match(dog(), dog(flags))
    leg = nodes_of(ca).index((6, 7))
    assert leg not in m


def _distance_to_bones(x, skel):
    best = np.inf
    for k, p in enumerate(skel.parents):
        if p < 0:
            continue
        a, b = skel.joints[p], skel.joints[k]
        t = np.clip(np.dot(x - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(x - (a + t * (b - a))))
    return best


def test_arc_params_with_zero_length_bone():
    t = arc_params(np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], float))
    assert np.isfinite(t).all() and t[0] == 0 and t[-1] == 1 and (np.diff(t) >= 0).all()
    assert np.allclose(arc_params(np.zeros((3, 3))), [0, 0.5, 1])


def test_fuse_topology_does_not_depend_on_w():
    children = [fuse(dog(), bird(), w) for w in (0.0, 0.3, 1.0)]
    assert all(np.array_equal(c.parents, children[0].parents) for c in children)
    assert all(np.isfinite(c.joints).all() for c in children)


def test_fuse_ends_are_the_parents():
    _ends_are_the_parents(dog(), bird())


def _ends_are_the_parents(a, b):
    for w, own, origin in ((1.0, a, "origin_a"), (0.0, b, "origin_b")):
        child = fuse(a, b, w)
        o = getattr(child, origin)
        assert np.allclose(child.joints[o >= 0], own.joints[o[o >= 0]], atol=1e-6)
        assert set(o[o >= 0].tolist()) == set(range(len(own.parents)))
        foreign = o < 0
        assert (child.presence[foreign & (child.presence < 1)] == 0).all()
        for x in child.joints[foreign & (child.presence > 0)]:
            assert _distance_to_bones(x, own) < 1e-6


def test_fuse_unmatched_part_shrinks_to_its_attach():
    child = fuse(dog(), bird(), 0.8, relative_size=False)
    wings = np.isin(child.origin_b, [9, 10, 11, 12]) & child.from_b
    assert wings.sum() == 4 and np.allclose(child.presence[wings], 0.2)
    for k in np.where(wings)[0]:
        b = child.origin_b[k]
        attach = 1                                     # the wings hang from the bird's spine joint
        fused_attach = child.joints[np.where(child.origin_b == attach)[0][0]]
        assert np.isclose(np.linalg.norm(child.joints[k] - fused_attach),
                          0.2 * np.linalg.norm(BIRD_JOINTS[b] - BIRD_JOINTS[attach]))
    assert np.allclose(child.presence_b[[9, 10, 11, 12]], 0.2) and np.allclose(np.delete(child.presence_b, [9, 10, 11, 12]), 1)
    squared = fuse(dog(), bird(), 0.8, presence_curve=lambda p: p ** 2, relative_size=False)
    assert np.allclose(squared.presence[wings], 0.04)


def test_fuse_same_parent_is_identity():
    for w in (0.0, 0.4, 1.0):
        child = fuse(dog(), dog(), w)
        assert len(child.parents) == 14 and (child.origin_a >= 0).all()
        assert np.allclose(child.joints, DOG_JOINTS[child.origin_a]) and (child.presence == 1).all()


def test_fuse_single_chain_parent():
    snake = Skeleton(np.array([[0.4, 0, 0], [0.2, 0, 0], [0, 0, 0], [-0.2, 0, 0], [-0.4, 0, 0]]),
                     np.array([-1, 0, 1, 2, 3]), np.zeros(5, bool))
    child = fuse(snake, dog(), 0.7, relative_size=False)
    assert np.isfinite(child.joints).all() and child.matched == {0: 0}
    assert np.allclose(child.presence_b[1:], 0.3) and child.presence_b[0] == 1


def test_fuse_keeps_appendage_bones():
    flags = np.zeros(13, bool)
    flags[[9, 10, 11, 12]] = True
    b = bird()
    b.appendage = flags
    child = fuse(dog(), b, 0.5)
    assert set(np.where(flags)[0]) <= set(child.origin_b.tolist())


# The dog's spine has an extra chain before the chest (spineA 1, with a small appendage 13); the bird's legs hang from
# its chest like the dog's front legs: matching must reach two levels down through trunk chains
DOG2_PARENTS = np.array([-1, 0, 1, 2, 3, 2, 5, 2, 7, 0, 9, 0, 11, 1])
DOG2_JOINTS = np.array([[0, 0, 0], [0.25, 0.1, 0], [0.5, 0.1, 0], [0.7, 0.3, 0], [0.8, 0.5, 0],
                        [0.5, -0.5, 0.2], [0.5, -1, 0.2], [0.5, -0.5, -0.2], [0.5, -1, -0.2],
                        [0, -0.5, 0.2], [0, -1, 0.2], [0, -0.5, -0.2], [0, -1, -0.2], [0.25, -0.1, 0]], float)
BIRD2_PARENTS = np.array([-1, 0, 1, 2, 1, 4, 1, 6, 0, 1, 9, 1, 11])
BIRD2_JOINTS = np.array([[0, 0, 0], [0.4, 0.1, 0], [0.6, 0.4, 0], [0.7, 0.6, 0], [0.4, -0.5, 0.15], [0.4, -1, 0.15],
                         [0.4, -0.5, -0.15], [0.4, -1, -0.15], [-0.4, 0, 0], [0.4, 0.3, 0.3], [0.4, 0.3, 0.6],
                         [0.4, 0.3, -0.3], [0.4, 0.3, -0.6]], float)


def dog2():
    flags = np.zeros(14, bool)
    flags[13] = True
    return Skeleton(DOG2_JOINTS.copy(), DOG2_PARENTS.copy(), flags)


def bird2():
    return Skeleton(BIRD2_JOINTS.copy(), BIRD2_PARENTS.copy(), np.zeros(13, bool))


def test_match_reaches_below_an_extra_trunk_chain():
    ca, cb, m = _match(dog2(), bird2())
    pairs = {nodes_of(ca)[i]: nodes_of(cb)[j] for i, j in m.items()}
    assert pairs.get((5, 6)) == (4, 5) and pairs.get((7, 8)) == (6, 7)   # front legs <-> bird legs, same sides
    assert pairs.get((3, 4)) == (2, 3)                                     # necks


def test_fuse_keeps_a_skipped_trunk_chain_present():
    for w in (0.0, 0.5, 1.0):
        child = fuse(dog2(), bird2(), w)
        assert (child.presence[np.isin(child.origin_a, [1, 2])] == 1).all()
        assert np.isin([1, 2], child.origin_a).all()
        assert child.presence_a[1] == 1 and child.presence_a[2] == 1
    _ends_are_the_parents(dog2(), bird2())


def _bones_are_the_parents(a, b):
    """At each end, every joint of that parent hangs (through joints of the other parent only) from its own parent."""
    for w, own, origin in ((1.0, a, "origin_a"), (0.0, b, "origin_b")):
        child = fuse(a, b, w)
        o = getattr(child, origin)
        for k in np.where(o >= 0)[0]:
            if own.parents[o[k]] < 0:
                continue
            p = child.parents[k]
            while p >= 0 and o[p] < 0:
                p = child.parents[p]
            assert p >= 0 and o[p] == own.parents[o[k]], (w, int(o[k]))


def test_fuse_bones_at_the_ends_whichever_parent_skips_a_chain():
    _bones_are_the_parents(dog2(), bird2())
    _bones_are_the_parents(bird2(), dog2())
    _ends_are_the_parents(bird2(), dog2())


def test_fuse_crossed_trunk_matches_do_not_deadlock():
    rng = np.random.default_rng(0)
    pa, pb = np.array([-1, 0, 0, 1, 1, 1, 0, 6]), np.array([-1, 0, 0, 1, 3, 1, 5, 5, 2])
    for _ in range(50):
        a = Skeleton(_random_joints(pa, rng), pa, np.zeros(len(pa), bool))
        b = Skeleton(_random_joints(pb, rng), pb, np.zeros(len(pb), bool))
        fuse(a, b, 0.5)


def _random_joints(parents, rng):
    joints = np.zeros((len(parents), 3))
    for k in range(1, len(parents)):
        joints[k] = joints[parents[k]] + rng.normal(0, 0.3, 3)
    return joints


def test_fuse_random_trees_keep_their_properties():
    rng = np.random.default_rng(1)
    for _ in range(300):
        skels = []
        for _ in range(2):
            n = int(rng.integers(2, 25))
            parents = np.array([-1] + [int(rng.integers(0, k)) for k in range(1, n)])
            skels.append(Skeleton(_random_joints(parents, rng), parents, rng.random(n) < 0.2))
        a, b = skels
        tops = [fuse(a, b, w).parents for w in (0.0, 0.5, 1.0)]
        assert all(np.array_equal(t, tops[0]) for t in tops)
        _ends_are_the_parents(a, b)
        _bones_are_the_parents(a, b)


def test_fuse_merged_joints_are_exact_for_both_parents():
    parents = np.array([-1, 0, 1])
    a = Skeleton(np.array([[0, 0, 0], [0.5, 0, 0], [1, 0, 0]], float), parents, np.zeros(3, bool))
    b = Skeleton(np.array([[0, 0, 0], [0.5004, 0, 0], [1, 0, 0]], float), parents.copy(), np.zeros(3, bool))
    child = fuse(a, b, 0.0)
    assert len(child.parents) == 3
    assert np.allclose(child.joints[child.origin_b >= 0], b.joints[child.origin_b[child.origin_b >= 0]], atol=1e-9)


def _source(skel, src, frac):
    return (1 - frac)[:, None] * skel.joints[src[:, 0]] + frac[:, None] * skel.joints[src[:, 1]]


def test_fuse_exposes_roles_and_sources():
    for a, b, w in ((dog2(), bird2(), 0.3), (dog(), bird(), 0.8)):
        for end, side, skel in ((1.0, "a", a), (0.0, "b", b)):
            child = fuse(a, b, end)
            role, src, frac = getattr(child, "role_" + side), getattr(child, "src_" + side), getattr(child, "frac_" + side)
            here = role != ABSENT
            assert (src[~here] == -1).all()
            assert np.allclose(_source(skel, src[here], frac[here]), child.joints[here], atol=1e-9)
        child = fuse(a, b, w)
        assert (child.role_a[child.from_b] == ABSENT).all() and (child.role_b[child.from_a] == ABSENT).all()
    child = fuse(dog2(), bird2(), 0.3)
    assert (child.role_b[child.origin_a == 2] == CARRIER).all()      # the dog2 chest chain is virtual (spineA matches the bird chest)


def test_fuse_matches_every_chain_of_a_parent_with_itself():
    rng = np.random.default_rng(4)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        parents = np.array([-1] + [int(rng.integers(0, k)) for k in range(1, n)])
        s = Skeleton(_random_joints(parents, rng), parents, rng.random(n) < 0.3)
        child = fuse(s, s, 0.5)
        assert len(child.parents) == n and len(child.matched) == len(split_chains(parents))


def test_fuse_relative_size_is_the_default():
    child = fuse(dog(), bird(), 0.8)
    wings = np.isin(child.origin_b, [9, 10, 11, 12]) & child.from_b
    assert np.allclose(child.presence[wings], 0.25)                     # 0.2 against the 0.8 of the dog
    assert np.allclose(fuse(dog(), bird(), 0.5).presence[wings], 1.0)
    assert np.allclose(fuse(dog(), bird(), 1.0).presence[wings], 0.0)

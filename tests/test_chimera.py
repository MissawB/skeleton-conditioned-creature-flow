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
    assert (child.role_b[child.origin_a == 1] == CARRIER).all()      # the dog2 spineA chain is virtual (the chests, which carry the legs, match)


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


# Region-first matching ("reports/État de l'art appariement des squelettes.md", option B)
from data.axl.regions import FRONT, HEAD, HIND, TAIL, TRUNK

# A long-necked quadruped: root 0 -> spine 1 -> neck 2, from which hang the head 3 -> 4 and two ears 5 -> 6, 7 -> 8
# (the neck carries 7 joints); legs from the spine and the root. A short bird: root 0 -> body 1 -> head 2, legs from root
NECKED_PARENTS = np.array([-1, 0, 1, 2, 3, 2, 5, 2, 7, 1, 9, 1, 11, 0, 13, 0, 15])
NECKED_JOINTS = np.array([[0, 0, 0], [0.4, 0.1, 0], [0.7, 0.4, 0], [0.8, 0.55, 0], [0.95, 0.6, 0],
                          [0.7, 0.55, 0.1], [0.7, 0.62, 0.12], [0.7, 0.55, -0.1], [0.7, 0.62, -0.12],
                          [0.4, -0.5, 0.2], [0.4, -1, 0.2], [0.4, -0.5, -0.2], [0.4, -1, -0.2],
                          [0, -0.5, 0.2], [0, -1, 0.2], [0, -0.5, -0.2], [0, -1, -0.2]], float)
SHORT_PARENTS = np.array([-1, 0, 1, 0, 3, 0, 5])
SHORT_JOINTS = np.array([[0, 0, 0], [0.3, 0.05, 0], [0.35, 0.35, 0], [0, -0.5, 0.15], [0, -1, 0.15],
                         [0, -0.5, -0.15], [0, -1, -0.15]], float)


def _chain_of(chains, joint):
    return next(k for k, c in enumerate(chains) if joint in c.nodes)


def test_match_pairs_the_heads_whatever_the_neck():
    a = Skeleton(NECKED_JOINTS.copy(), NECKED_PARENTS.copy(), np.zeros(17, bool))
    b = Skeleton(SHORT_JOINTS.copy(), SHORT_PARENTS.copy(), np.zeros(7, bool))
    for x, y, hx, hy in ((a, b, 3, 2), (b, a, 2, 3)):
        cx, cy, m = _match(x, y)
        assert m.get(_chain_of(cx, hx)) == _chain_of(cy, hy)


def test_match_pairs_the_legs_of_a_long_low_creature():
    low = dog()
    low.joints[:, 0] *= 1.8                                   # a long body
    legs = [6, 7, 8, 9, 10, 11, 12, 13]
    low.joints[legs, 1] *= 0.4                                # short legs
    ca, cb, m = _match(dog(), low)
    for leg in ((6, 7), (8, 9), (10, 11), (12, 13)):
        assert m.get(nodes_of(ca).index(leg)) == nodes_of(cb).index(leg)


# A humanoid: root 0 -> spine 1 -> head 2; arms from the spine held out sideways (3 -> 4 left, 5 -> 6 right), legs from
# the root (7 -> 8 left, 9 -> 10 right)
HUMAN_PARENTS = np.array([-1, 0, 1, 1, 3, 1, 5, 0, 7, 0, 9])
HUMAN_JOINTS = np.array([[0, 0, 0], [0, 0.5, 0], [0, 0.8, 0], [0, 0.45, 0.2], [0, 0.45, 0.5], [0, 0.45, -0.2],
                         [0, 0.45, -0.5], [0, -0.5, 0.1], [0, -1, 0.1], [0, -0.5, -0.1], [0, -1, -0.1]], float)
HUMAN_REGIONS = np.array([TRUNK, TRUNK, HEAD, FRONT, FRONT, FRONT, FRONT, HIND, HIND, HIND, HIND], np.int8)
DOG_REGIONS = np.array([TRUNK, TRUNK, TRUNK, HEAD, TAIL, TAIL, FRONT, FRONT, FRONT, FRONT, HIND, HIND, HIND, HIND], np.int8)


def test_match_named_regions_pair_arms_with_front_legs():
    human = Skeleton(HUMAN_JOINTS.copy(), HUMAN_PARENTS.copy(), np.zeros(11, bool), HUMAN_REGIONS.copy())
    named_dog = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    ca, cb, m = _match(human, named_dog)
    pairs = {nodes_of(ca)[i]: nodes_of(cb)[j] for i, j in m.items()}
    assert pairs.get((3, 4)) == (6, 7) and pairs.get((5, 6)) == (8, 9)          # arms <-> front legs, same sides
    assert pairs.get((7, 8)) == (10, 11) and pairs.get((9, 10)) == (12, 13)     # legs <-> hind legs
    assert pairs.get((2,)) == (2, 3)                                             # heads


def test_match_named_regions_never_pair_a_tail_with_a_leg():
    tailed = DOG_REGIONS.copy()
    tailed[[10, 11]] = TAIL                                    # a "tail" lying exactly where the other dog has a hind leg
    a = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), tailed)
    b = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    ca, cb, m = _match(a, b)
    assert nodes_of(ca).index((10, 11)) not in m


def test_fuse_carries_the_regions_of_both_parents():
    a = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    b = Skeleton(HUMAN_JOINTS.copy(), HUMAN_PARENTS.copy(), np.zeros(11, bool), HUMAN_REGIONS.copy())
    child = fuse(a, b, 0.5)
    in_a, in_b = child.origin_a >= 0, child.origin_b >= 0
    assert (child.region[in_a] == DOG_REGIONS[child.origin_a[in_a]]).all()                # A's region first
    only_b = in_b & ~in_a
    assert (child.region[only_b] == HUMAN_REGIONS[child.origin_b[only_b]]).all()
    assert fuse(dog(), bird(), 0.5).region is None


# An insect: root 0 -> head 1 ; root 0 -> thorax 2, which carries two pairs of legs (3 -> 4, 5 -> 6 front, 7 -> 8,
# 9 -> 10 back) ; root 0 -> abdomen 11 -> 12. Its head and its thorax are siblings: the legs are off the body path
INSECT2_PARENTS = np.array([-1, 0, 0, 2, 3, 2, 5, 2, 7, 2, 9, 0, 11])
INSECT2_JOINTS = np.array([[0, 0, 0], [0.3, 0.05, 0], [0.1, -0.05, 0], [0.15, -0.4, 0.2], [0.2, -0.8, 0.3],
                           [0.15, -0.4, -0.2], [0.2, -0.8, -0.3], [0.05, -0.4, 0.2], [0, -0.8, 0.3],
                           [0.05, -0.4, -0.2], [0, -0.8, -0.3], [-0.3, 0, 0], [-0.6, -0.05, 0]], float)


def test_match_reaches_the_legs_carried_by_a_trunk_branch():
    a = Skeleton(INSECT2_JOINTS.copy(), INSECT2_PARENTS.copy(), np.zeros(13, bool))
    for other in (dog(), bird()):
        ca, cb, m = _match(a, other)
        legs_a = [nodes_of(ca).index(leg) for leg in ((3, 4), (5, 6), (7, 8), (9, 10))]
        fb = chain_features(other, cb)
        ground_b = [k for k, f in enumerate(fb) if f["ground"]]
        assert sum(m.get(k) in ground_b for k in legs_a) >= 2               # at least the legs that can meet in the tree
        assert nodes_of(ca).index((2,)) not in m or m[nodes_of(ca).index((2,))] not in ground_b   # the thorax is no leg


# The dog rigged from its shoulders: root 0 (shoulders) -> neck 1 -> head 2 ; root 0 -> rear 3 (a trunk branch carrying
# the hind legs 4 -> 5, 6 -> 7 and the tail 8 -> 9) ; front legs from the root 10 -> 11, 12 -> 13
SHOULDER_PARENTS = np.array([-1, 0, 1, 0, 3, 4, 3, 6, 3, 8, 0, 10, 0, 12])
SHOULDER_JOINTS = np.array([[0.5, 0.1, 0], [0.7, 0.3, 0], [0.8, 0.5, 0], [0, 0.05, 0], [0, -0.5, 0.2], [0, -1, 0.2],
                            [0, -0.5, -0.2], [0, -1, -0.2], [-0.3, 0.1, 0], [-0.6, 0.2, 0], [0.5, -0.5, 0.2],
                            [0.5, -1, 0.2], [0.5, -0.5, -0.2], [0.5, -1, -0.2]], float)


def test_match_measures_attaches_along_the_body_whatever_the_root():
    a = Skeleton(SHOULDER_JOINTS.copy(), SHOULDER_PARENTS.copy(), np.zeros(14, bool))
    ca, cb, m = _match(a, dog())
    pairs = {nodes_of(ca)[i]: nodes_of(cb)[j] for i, j in m.items()}
    assert pairs.get((10, 11)) == (6, 7) and pairs.get((12, 13)) == (8, 9)      # front legs <-> front legs
    assert pairs.get((4, 5)) == (10, 11) and pairs.get((6, 7)) == (12, 13)      # hind legs <-> hind legs


def test_attach_positions_run_from_the_rear_to_the_head():
    from data.axl.chimera import attach_positions
    for skel, front, hind in ((Skeleton(SHOULDER_JOINTS.copy(), SHOULDER_PARENTS.copy(), np.zeros(14, bool)), 10, 4),
                              (dog(), 6, 10),
                              (Skeleton(HUMAN_JOINTS.copy(), HUMAN_PARENTS.copy(), np.zeros(11, bool)), 3, 7)):
        s = attach_positions(skel)
        assert s[skel.parents[front]] > 0.4 and s[skel.parents[hind]] < 0.2, (s[skel.parents[front]], s[skel.parents[hind]])


# Two winged creatures. A: pelvis chain 0 -> 1 (legs 7 -> 8, 9 -> 10), spine 2 (wings 11 -> 12, 13 -> 14), neck 3 (a crest
# 15, appendage bone), long neck 4 -> 5 -> 6 to the head. B: root 0 (legs 5 -> 6, 7 -> 8), long spine 1 -> 2 (wings
# 9 -> 10, 11 -> 12), short neck 3 -> 4. Along the paths' arc length, B's spine ends next to A's neck, not A's spine
LONGNECK_PARENTS = np.array([-1, 0, 1, 2, 3, 4, 5, 1, 7, 1, 9, 2, 11, 2, 13, 3])
LONGNECK_JOINTS = np.array([[0, 0, 0], [0.1, 0, 0], [0.3, 0.05, 0], [0.5, 0.15, 0], [0.6, 0.4, 0], [0.7, 0.7, 0],
                            [0.8, 0.9, 0], [0.1, -0.5, 0.15], [0.1, -1, 0.15], [0.1, -0.5, -0.15], [0.1, -1, -0.15],
                            [0.3, 0.1, 0.2], [0.3, 0.15, 0.5], [0.3, 0.1, -0.2], [0.3, 0.15, -0.5], [0.45, 0.25, 0]], float)
LONGSPINE_PARENTS = np.array([-1, 0, 1, 2, 3, 0, 5, 0, 7, 2, 9, 2, 11])
LONGSPINE_JOINTS = np.array([[0, 0, 0], [0.2, 0.02, 0], [0.45, 0.1, 0], [0.55, 0.3, 0], [0.6, 0.45, 0],
                             [0, -0.5, 0.15], [0, -1, 0.15], [0, -0.5, -0.15], [0, -1, -0.15],
                             [0.45, 0.12, 0.2], [0.45, 0.2, 0.5], [0.45, 0.12, -0.2], [0.45, 0.2, -0.5]], float)


def test_match_aligns_the_spines_that_carry_limbs():
    crest = np.zeros(16, bool)
    crest[15] = True
    a = Skeleton(LONGNECK_JOINTS.copy(), LONGNECK_PARENTS.copy(), crest)
    b = Skeleton(LONGSPINE_JOINTS.copy(), LONGSPINE_PARENTS.copy(), np.zeros(13, bool))
    ca, cb, m = _match(a, b)
    pairs = {nodes_of(ca)[i]: nodes_of(cb)[j] for i, j in m.items()}
    assert pairs.get((11, 12)) == (9, 10) and pairs.get((13, 14)) == (11, 12)     # wings <-> wings
    assert pairs.get((2,)) == (1, 2)                                               # the spines carrying them


def test_geometric_head_is_a_central_chain():
    from data.axl.chimera import head_chain
    raised = Skeleton(np.concatenate([DOG_JOINTS, [[0.6, 0.4, 0.25], [0.9, 0.8, 0.3]]]), np.append(DOG_PARENTS, [1, 14]),
                      np.zeros(16, bool))                   # a front limb raised higher and further forward than the head
    chains = split_chains(raised.parents)
    assert nodes_of(chains)[head_chain(raised, chains)] == (2, 3)


def test_sides_are_taken_from_the_root_plane():
    shifted = dog()
    shifted.joints[:, 2] += 0.3                              # a rig whose mid-plane is not z = 0
    a, b = chain_features(dog(), split_chains(DOG_PARENTS)), chain_features(shifted, split_chains(DOG_PARENTS))
    assert np.allclose([f["side"] for f in a], [f["side"] for f in b])
    ca, cb, m = _match(dog(), shifted)
    assert m == {i: i for i in range(len(ca))}


def test_reroot_keeps_the_bones():
    from data.axl.chimera import reroot
    headfirst = reroot(dog(), 3)
    assert headfirst.parents[3] == -1 and np.allclose(headfirst.joints, DOG_JOINTS)
    bones = lambda p: {frozenset((k, int(q))) for k, q in enumerate(p) if q >= 0}
    assert bones(headfirst.parents) == bones(DOG_PARENTS)
    assert np.array_equal(reroot(headfirst, 0).parents, DOG_PARENTS)


def test_fuse_pairs_the_head_of_a_rig_rooted_at_its_head():
    from data.axl.chimera import reroot
    headfirst = reroot(Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy()), 3)
    bird_regions = np.array([TRUNK, TRUNK, TRUNK, HEAD, TAIL, HIND, HIND, HIND, HIND, 0, 0, 0, 0], np.int8)
    named_bird = Skeleton(BIRD_JOINTS.copy(), BIRD_PARENTS.copy(), np.zeros(13, bool), bird_regions)
    for a, b, head_a, head_b in ((headfirst, named_bird, 3, 3), (named_bird, headfirst, 3, 3)):
        child = fuse(a, b, 0.5)
        k = np.where(child.origin_a == head_a)[0]
        assert len(k) == 1 and child.origin_b[k[0]] == head_b              # one head, both parents' heads in it
        _ends_are_the_parents(a, b)


# A winged creature with a long spine: root 0 (legs 3 -> 4, 5 -> 6), spine 1 -> 2 carrying wings 7 -> 8, 9 -> 10, and
# the neck 11 -> head 12. Against INSECT2 with wings on its thorax, the wings meet only if the insect's thorax (a trunk
# branch) hangs from the end of the other's spine, which the insect's shorter path leaves virtual
WINGED_PARENTS = np.array([-1, 0, 1, 0, 3, 0, 5, 2, 7, 2, 9, 2, 11])
WINGED_JOINTS = np.array([[0, 0, 0], [0.15, 0.03, 0], [0.3, 0.05, 0], [0, -0.5, 0.15], [0, -1, 0.15], [0, -0.5, -0.15],
                          [0, -1, -0.15], [0.3, 0.1, 0.2], [0.3, 0.2, 0.6], [0.3, 0.1, -0.2], [0.3, 0.2, -0.6],
                          [0.45, 0.2, 0], [0.55, 0.3, 0]], float)


def _winged_insect():
    parents = np.append(INSECT2_PARENTS, [2, 13, 2, 15])
    joints = np.concatenate([INSECT2_JOINTS, [[0.1, 0.05, 0.2], [0.1, 0.15, 0.6], [0.1, 0.05, -0.2], [0.1, 0.15, -0.6]]])
    return Skeleton(joints, parents, np.zeros(17, bool))


def test_match_hangs_a_trunk_branch_from_the_other_parents_virtual_spine():
    a, b = _winged_insect(), Skeleton(WINGED_JOINTS.copy(), WINGED_PARENTS.copy(), np.zeros(13, bool))
    for x, y, wings_x, wings_y in ((a, b, ((13, 14), (15, 16)), ((7, 8), (9, 10))),
                                   (b, a, ((7, 8), (9, 10)), ((13, 14), (15, 16)))):
        cx, cy, m = _match(x, y)
        pairs = {nodes_of(cx)[i]: nodes_of(cy)[j] for i, j in m.items()}
        assert [pairs.get(w) for w in wings_x] == list(wings_y)
        _ends_are_the_parents(x, y)
        _bones_are_the_parents(x, y)


def test_split_chains_cuts_where_asked():
    chains = split_chains(np.array([-1, 0, 1, 2]), cuts={1})
    assert nodes_of(chains) == [(0, 1), (2, 3)]
    assert chains[1].attach == 1 and chains[1].parent == 0
    assert nodes_of(split_chains(np.array([-1, 0, 1, 2]), cuts={3})) == [(0, 1, 2, 3)]   # a chain end is already cut


# A worm rigged as one chain from its tail 0 to its head 4, against the dog: its single chain is cut where the dog's
# spine splits, so the heads pair
WORM_JOINTS = np.array([[-0.6, 0, 0], [-0.3, 0, 0], [0, 0.05, 0], [0.4, 0.1, 0], [0.8, 0.3, 0], [0.9, 0.35, 0]], float)
WORM_REGIONS = np.array([TAIL, TRUNK, TRUNK, TRUNK, HEAD, HEAD], np.int8)


def test_fuse_pairs_the_head_of_a_single_chain_rig():
    worm = Skeleton(WORM_JOINTS.copy(), np.arange(-1, 5), np.zeros(6, bool), WORM_REGIONS.copy())
    named_dog = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    for a, b in ((worm, named_dog), (named_dog, worm)):
        child = fuse(a, b, 0.5)
        both = (child.origin_a >= 0) & (child.origin_b >= 0)
        heads = both & (a.region[np.maximum(child.origin_a, 0)] == HEAD) & (b.region[np.maximum(child.origin_b, 0)] == HEAD)
        assert heads.any(), (child.origin_a, child.origin_b)                # one joint holds a head joint of each parent
        _ends_are_the_parents(a, b)
        _bones_are_the_parents(a, b)


def test_match_pairs_a_thorax_s_legs_with_both_the_front_and_the_hind_legs():
    # INSECT2's thorax (a trunk branch off its root) carries all four legs; the dog hangs its hind legs from its root and
    # its front legs from its spine, which the insect's shorter path leaves virtual. The thorax keeps its own place
    # (under the dog's root, with the hind legs) and a copy hung after the dog's spine (with the front legs)
    a = Skeleton(INSECT2_JOINTS.copy(), INSECT2_PARENTS.copy(), np.zeros(13, bool))
    for x, y, flip in ((a, dog(), False), (dog(), a, True)):
        cx, cy, m = _match(x, y)
        pairs = {nodes_of(cx)[i]: nodes_of(cy)[j] for i, j in m.items()}
        if flip:
            pairs = {v: k for k, v in pairs.items()}
        assert pairs.get((3, 4)) == (6, 7) and pairs.get((5, 6)) == (8, 9), pairs     # front legs <-> front legs
        assert pairs.get((7, 8)) == (10, 11) and pairs.get((9, 10)) == (12, 13), pairs  # back legs <-> hind legs
        _ends_are_the_parents(x, y)
        _bones_are_the_parents(x, y)
        child = fuse(x, y, 0.5)
        thorax = np.where((child.origin_a if not flip else child.origin_b) == 2)[0]
        assert len(thorax) == 2                                                        # the thorax stands twice


def test_limb_region_is_named_by_its_top_chain():
    # The dog's left hind foot carries three toes its rig names like fingers (an arm's words, FRONT): the leg stays HIND
    from data.axl.chimera import limb_region
    parents = np.append(DOG_PARENTS, [11, 11, 11])
    joints = np.concatenate([DOG_JOINTS, [[0.05, -1, 0.15], [0.05, -1, 0.2], [0.05, -1, 0.25]]])
    regions = np.append(DOG_REGIONS, [FRONT, FRONT, FRONT, FRONT][:3]).astype(np.int8)
    regions[11] = HIND
    toed = Skeleton(joints, parents, np.zeros(17, bool), regions)
    chains = split_chains(parents)
    assert limb_region(toed, chains, _chain_of(chains, 10)) == HIND
    unnamed_top = toed.region.copy()
    unnamed_top[[10, 11]] = 0
    assert limb_region(replace_region(toed, unnamed_top), chains, _chain_of(chains, 10)) == FRONT   # else the subtree's


def replace_region(skel, region):
    return Skeleton(skel.joints, skel.parents, skel.appendage, region)


# A long creature: root 0 (a tail 4), spine 1 carrying the hind legs 5 -> 6, 7 -> 8, spine 2 carrying the front legs
# 9 -> 10, 11 -> 12, head 3. Against INSECT2, both spine chains are virtual and its root carries nothing: the insect's
# thorax hangs twice, after each spine chain, and not in its own place
LONG_PARENTS = np.array([-1, 0, 1, 2, 0, 1, 5, 1, 7, 2, 9, 2, 11])
LONG_JOINTS = np.array([[0, 0, 0], [0.2, 0.02, 0], [0.45, 0.05, 0], [0.65, 0.25, 0], [-0.3, 0, 0],
                        [0.2, -0.5, 0.15], [0.2, -1, 0.15], [0.2, -0.5, -0.15], [0.2, -1, -0.15],
                        [0.45, -0.5, 0.15], [0.45, -1, 0.15], [0.45, -0.5, -0.15], [0.45, -1, -0.15]], float)


def test_match_hangs_a_thorax_after_each_spine_chain_its_legs_meet():
    a = Skeleton(INSECT2_JOINTS.copy(), INSECT2_PARENTS.copy(), np.zeros(13, bool))
    b = Skeleton(LONG_JOINTS.copy(), LONG_PARENTS.copy(), np.zeros(13, bool))
    for x, y, flip in ((a, b, False), (b, a, True)):
        cx, cy, m = _match(x, y)
        pairs = {nodes_of(cx)[i]: nodes_of(cy)[j] for i, j in m.items()}
        if flip:
            pairs = {v: k for k, v in pairs.items()}
        assert [pairs.get(leg) for leg in ((3, 4), (5, 6), (7, 8), (9, 10))] == [(9, 10), (11, 12), (5, 6), (7, 8)], pairs
        _ends_are_the_parents(x, y)
        _bones_are_the_parents(x, y)
        child = fuse(x, y, 0.5)
        assert len(np.where((child.origin_b if flip else child.origin_a) == 2)[0]) == 2       # two hung copies only


def test_limb_cost_keeps_an_unnamed_central_limb_off_the_side_ones():
    from data.axl.chimera import BIG, _limb_cost
    limb = lambda side, region=0: {"s": 0.0, "rank": None, "direction": np.array([0.0, -1.0, 0.0]), "reach": 1.0,
                                   "ground": False, "side": side, "appendage": False, "region": region}
    assert _limb_cost(limb(0.0), limb(0.3)) == BIG                       # a tail never with a leg when unnamed
    assert _limb_cost(limb(0.0), limb(0.02)) < BIG                       # two central limbs pair
    assert _limb_cost(limb(0.0, FRONT), limb(0.3, FRONT)) < BIG          # the names tell: a front leg measured central


def test_limb_cost_weighs_the_guessed_regions_when_unnamed():
    from data.axl.chimera import FRONT_HIND, GUESS_WEIGHT, REGION_BONUS, _limb_cost
    from data.axl.limb_model import CLASSES
    one = lambda r: np.eye(len(CLASSES))[CLASSES.index(r)]

    def limb(ground, guess=None, region=0):
        return {"s": 0.0, "rank": None, "direction": np.array([0.0, -1.0, 0.0]) if ground else np.array([1.0, 0, 0]),
                "reach": 1.0, "ground": ground, "side": 0.3, "appendage": False, "region": region, "guess": guess}
    plain = _limb_cost(limb(True), limb(False))                          # direction 1 + ground 1
    assert np.isclose(plain, 2.0)
    same, front_hind = -GUESS_WEIGHT * REGION_BONUS, GUESS_WEIGHT * FRONT_HIND
    assert np.isclose(_limb_cost(limb(True, one(FRONT)), limb(False, one(FRONT))), plain + same)
    assert np.isclose(_limb_cost(limb(True, one(FRONT)), limb(False, one(HIND))), plain + front_hind)
    half = 0.5 * one(FRONT) + 0.5 * one(HIND)
    assert np.isclose(_limb_cost(limb(True, half), limb(False, one(FRONT))), plain + 0.5 * (same + front_hind))
    assert np.isclose(_limb_cost(limb(True, one(FRONT)), limb(False)), plain)              # one side unguessed
    # The names, when both rigs give them, overrule the guesses (and their weight)
    assert np.isclose(_limb_cost(limb(True, one(HIND), FRONT), limb(False, one(FRONT), FRONT)), plain - REGION_BONUS)


def test_learned_head_scorer_never_picks_a_chain_made_only_of_appendage_bones(monkeypatch):
    import data.axl.region_model as region_model
    from data.axl.chimera import head_chain
    extra = np.array([[0.85, 0.55, 0.0], [0.95, 0.6, 0.05], [1.05, 0.62, 0.08], [0.95, 0.6, -0.05], [1.05, 0.62, -0.08]])
    appendage = np.zeros(19, bool)
    appendage[14:] = True                                       # a snout bone branching into two appendage chains
    skel = Skeleton(np.concatenate([DOG_JOINTS, extra]), np.concatenate([DOG_PARENTS, [3, 14, 15, 14, 17]]), appendage)
    chains = split_chains(skel.parents)
    fooled = np.array([5.0 if set(c.nodes.tolist()) <= {15, 16, 17, 18} else 0.0 for c in chains])
    fooled[[k for k, c in enumerate(chains) if 3 in c.nodes]] = 1.0
    monkeypatch.setattr(region_model, "scores", lambda s, c: fooled)
    assert 3 in chains[head_chain(skel, chains)].nodes

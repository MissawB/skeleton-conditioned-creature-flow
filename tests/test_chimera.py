import numpy as np
from data.axl.chimera import Skeleton, chain_features, match_chains, split_chains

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

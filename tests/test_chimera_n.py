import numpy as np
from data.axl.chimera import MEMBER, Skeleton, fuse
from data.axl.chimera_n import union_skeleton
from tests.test_chimera import BIRD_JOINTS, bird, bird2, dog, dog2

# The bird without its legs: its wings are the same as the bird's
INSECT_KEEP = [0, 1, 2, 3, 4, 9, 10, 11, 12]
INSECT_PARENTS = np.array([-1, 0, 1, 2, 0, 1, 5, 1, 7])


def insect():
    return Skeleton(BIRD_JOINTS[INSECT_KEEP].copy(), INSECT_PARENTS.copy(), np.zeros(9, bool))


def test_union_of_one_is_the_parent():
    u = union_skeleton([dog()])
    assert np.array_equal(u.parents, dog().parents) and np.allclose(u.pos[0], dog().joints)
    assert (u.role == MEMBER).all() and np.array_equal(u.origin[0], np.arange(14))


def test_union_of_two_matches_fuse():
    u = union_skeleton([dog2(), bird2()])
    child = fuse(dog2(), bird2(), 0.4)
    assert np.array_equal(u.parents, child.parents)
    assert np.array_equal(u.role[0], child.role_a) and np.array_equal(u.role[1], child.role_b)
    assert np.array_equal(u.origin[0], child.origin_a) and np.array_equal(u.origin[1], child.origin_b)


def test_union_merges_parts_shared_by_later_parents():
    u = union_skeleton([dog(), bird(), insect()])
    bird_wings = np.isin(u.origin[1], [9, 10, 11, 12])
    assert bird_wings.sum() == 4
    assert np.isin(u.origin[2][bird_wings], [5, 6, 7, 8]).all()
    insect_wings = np.isin(u.origin[2], [5, 6, 7, 8])
    assert insect_wings.sum() == 4 and np.isin(u.origin[1][insect_wings], [9, 10, 11, 12]).all()   # not added twice


def test_union_positions_at_the_parents():
    for skels in ([dog(), bird(), insect()], [dog2(), bird2(), dog()]):
        u = union_skeleton(skels)
        for i, s in enumerate(skels):
            here = u.origin[i] >= 0
            assert np.allclose(u.pos[i][here], s.joints[u.origin[i][here]])
            assert set(u.origin[i][here].tolist()) == set(range(len(s.parents)))

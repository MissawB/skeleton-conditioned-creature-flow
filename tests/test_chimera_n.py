import numpy as np
from data.axl.chimera import MEMBER, Skeleton, fuse
import pytest
from data.axl.chimera_n import fuse_n, part_weights, parts_of, union_skeleton
from tests.test_chimera import BIRD_JOINTS, DOG_JOINTS, DOG_PARENTS, _random_joints, bird, bird2, dog, dog2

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


def _same_child(x, y):
    assert np.array_equal(x.parents, y.parents)
    assert np.allclose(x.joints, y.joints, atol=1e-6) and np.allclose(x.presence, y.presence, atol=1e-6)


def test_fuse_n_two_parents_without_chance_is_fuse():
    for a, b in ((dog(), bird()), (dog2(), bird2())):
        for w in (0.0, 0.3, 0.8, 1.0):
            _same_child(fuse_n([a, b], [w, 1 - w], dose=0), fuse(a, b, w))
            _same_child(fuse_n([a, b], [w, 1 - w], dose=0, presence_curve=lambda p: p ** 2),
                        fuse(a, b, w, presence_curve=lambda p: p ** 2))


def test_fuse_n_topology_ignores_weights_seed_and_dose():
    skels = [dog(), bird(), dog2()]
    u = union_skeleton(skels)
    tops = [fuse_n(skels, w, seed=s, dose=d, union=u).parents
            for w in ([1, 1, 1], [0.7, 0.2, 0.1], [0, 0.5, 0.5]) for s in (0, 1, 2) for d in (0, 0.8)]
    assert all(np.array_equal(t, tops[0]) for t in tops)


def test_fuse_n_parent_at_zero_is_invisible():
    three = fuse_n([dog(), bird(), insect()], [0.5, 0.5, 0], dose=0)
    two = fuse_n([dog(), bird()], [0.5, 0.5], dose=0)
    for k3 in np.where(three.origin[0] >= 0)[0]:
        k2 = np.where(two.origin[0] == three.origin[0][k3])[0][0]
        assert np.allclose(three.joints[k3], two.joints[k2], atol=1e-6)
    horned = _dog_with([2, 14], np.array([[0.65, 0.45, 0], [0.55, 0.5, 0]]))
    horned.appendage[14:] = True                           # an appendage bone none of the others has
    chance = fuse_n([dog(), bird(), horned], [0.5, 0.5, 0], dose=0.8, seed=3)
    u = union_skeleton([dog(), bird(), horned])
    only_third = (u.role[2] != 0) & (u.role[0] == 0) & (u.role[1] == 0)
    assert only_third.any() and (chance.presence[only_third] == 0).all()


def _dog_with(extra_parents, extra_joints):
    return Skeleton(np.concatenate([DOG_JOINTS, extra_joints]), np.concatenate([DOG_PARENTS, extra_parents]),
                    np.zeros(14 + len(extra_parents), bool))


def test_parts_keep_limbs_whole_and_mirror():
    toes = _dog_with([7, 7], np.array([[0.6, -1.05, 0.25], [0.6, -1.05, 0.15]]))
    part, mirror = parts_of(union_skeleton([toes]))
    assert part[6] == part[7] == part[14] == part[15]
    part, mirror = parts_of(union_skeleton([dog()]))          # toes on one side only would break the symmetry
    assert mirror[part[6]] == part[8] and mirror[part[10]] == part[12]
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    part, _ = parts_of(union_skeleton([ears]))
    assert part[14] == part[15] != part[2] and part[2] == part[1] == part[0]


def test_part_weights():
    w = np.array([0.5, 0.3, 0.2, 0.0])
    mirror = [0, 2, 1, 3]
    assert np.allclose(part_weights(w, 4, mirror, 0, 0.0), w)
    pw = part_weights(w, 4, mirror, 0, 0.8)
    assert (pw[:, 3] == 0).all() and np.allclose(pw.sum(1), 1) and np.allclose(pw[1], pw[2])
    near = part_weights(w + np.array([1e-3, -1e-3, 0, 0]), 4, mirror, 0, 0.8)
    assert np.abs(near - pw).max() < 1e-2
    assert np.allclose(part_weights(w, 4, mirror, 0, 0.8), pw) and not np.allclose(part_weights(w, 4, mirror, 1, 0.8), pw)


def test_fuse_n_single_parent():
    for dose in (0.0, 0.8):
        child = fuse_n([dog()], [1.0], dose=dose)
        assert np.allclose(child.joints, DOG_JOINTS) and (child.presence == 1).all()


def test_fuse_n_same_parent_twice():
    for w in (0.0, 0.3, 1.0):
        child = fuse_n([dog(), dog()], [w, 1 - w], dose=0.8, seed=5)
        assert len(child.parents) == 14 and np.allclose(child.joints, DOG_JOINTS[child.origin[0]])


def test_fuse_n_normalises_weights():
    _same_child(fuse_n([dog(), bird()], [2, 2]), fuse_n([dog(), bird()], [0.5, 0.5]))
    with pytest.raises(ValueError):
        fuse_n([dog(), bird()], [0, 0])


def test_fuse_n_other_order_still_consistent():
    skels = [insect(), bird(), dog()]
    tops = [fuse_n(skels, w).parents for w in ([1, 1, 1], [0.1, 0.1, 0.8])]
    assert np.array_equal(tops[0], tops[1])


def test_fuse_n_random_trees():
    rng = np.random.default_rng(2)
    for _ in range(100):
        skels = []
        for _ in range(3):
            n = int(rng.integers(2, 20))
            parents = np.array([-1] + [int(rng.integers(0, k)) for k in range(1, n)])
            skels.append(Skeleton(_random_joints(parents, rng), parents, rng.random(n) < 0.2))
        u = union_skeleton(skels)
        tops = []
        for w in ([1, 1, 1], [0.6, 0.3, 0.1], [0, 0, 1]):
            child = fuse_n(skels, w, seed=int(rng.integers(100)), union=u)
            assert np.isfinite(child.joints).all()
            tops.append(child.parents)
        assert all(np.array_equal(t, tops[0]) for t in tops)
        for i in range(3):
            child = fuse_n(skels, np.eye(3)[i], union=u)
            here = child.origin[i] >= 0
            assert np.allclose(child.joints[here], skels[i].joints[child.origin[i][here]], atol=1e-6)


def test_parts_mirror_off_centre_and_with_one_sided_toes():
    shifted = dog()
    shifted.joints[:, 2] += 0.3
    part, mirror = parts_of(union_skeleton([shifted]))
    assert mirror[part[6]] == part[8] and mirror[part[10]] == part[12]
    toes = _dog_with([7, 7], np.array([[0.6, -1.05, 0.25], [0.6, -1.05, 0.15]]))
    toes.appendage[14:] = True
    part, mirror = parts_of(union_skeleton([toes]))
    assert mirror[part[6]] == part[8]


def test_fuse_n_relative_size_keeps_the_heaviest_parents_parts_whole():
    skels = [dog(), bird(), insect()]
    u = union_skeleton(skels)
    only_dog = (u.role[0] != 0) & (u.role[1] == 0) & (u.role[2] == 0)
    assert only_dog.any()
    child = fuse_n(skels, [0.5, 0.25, 0.25], dose=0, relative_size=True)
    assert np.allclose(child.presence[only_dog], 1.0)
    assert np.allclose(fuse_n(skels, [0.5, 0.25, 0.25], dose=0, relative_size=False).presence[only_dog], 0.5)
    assert np.allclose(fuse_n(skels, [0.5, 0.25, 0.25], dose=0).presence[only_dog], 1.0)    # the default
    bird_wings = np.isin(u.origin[1], [9, 10, 11, 12])
    assert np.allclose(child.presence[bird_wings], 1.0)     # wings of bird and insect: 0.25 + 0.25 against the 0.5 maximum


def test_union_skeleton_keeps_the_named_regions():
    from tests.test_chimera import DOG_REGIONS, HUMAN_JOINTS, HUMAN_PARENTS, HUMAN_REGIONS
    named_dog = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    human = Skeleton(HUMAN_JOINTS.copy(), HUMAN_PARENTS.copy(), np.zeros(11, bool), HUMAN_REGIONS.copy())
    u = union_skeleton([named_dog, human, named_dog])
    for i, regions in enumerate((DOG_REGIONS, HUMAN_REGIONS, DOG_REGIONS)):
        here = u.origin[i] >= 0
        first = here & (u.origin[:i] < 0).all(0) if i else here
        assert (u.region[first] == regions[u.origin[i][first]]).all()
    assert union_skeleton([dog(), dog()]).region is None


def test_parts_of_finds_a_named_head():
    from data.axl.regions import HEAD
    from tests.test_chimera import DOG_REGIONS
    regions = DOG_REGIONS.copy()
    regions[3], regions[5] = 1, HEAD                      # the rig names the tail end as the head
    named = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), regions)
    part, _ = parts_of(union_skeleton([named]))
    assert part[5] == part[0] and part[3] != part[0]      # the "head" chain is on the body path, the old one hangs off it

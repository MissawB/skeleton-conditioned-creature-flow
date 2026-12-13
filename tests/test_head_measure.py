import numpy as np

from data.axl.chimera_n import head_joints, union_skeleton
from pipeline.head_measure import (head_mask, head_points, head_segment, parent_head_joints, pieces, segment_transform,
                                   threshold_share)
from tests.test_chimera import dog
from tests.test_chimera_n import _dog_with


def test_head_joints_are_the_head_chain_and_what_hangs_from_it():
    assert np.flatnonzero(head_joints(union_skeleton([dog()]))).tolist() == [2, 3]
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    assert np.flatnonzero(head_joints(union_skeleton([ears]))).tolist() == [2, 3, 14, 15]


def test_parent_head_joints_follow_the_origins_and_their_subtrees():
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    u = union_skeleton([dog(), ears])
    head = head_joints(u)
    assert np.flatnonzero(parent_head_joints(u, 0, head, dog().parents)).tolist() == [2, 3]
    assert np.flatnonzero(parent_head_joints(u, 1, head, ears.parents)).tolist() == [2, 3, 14, 15]


def test_head_segment_runs_from_the_attach_to_the_chain_tip():
    u = union_skeleton([dog()])
    assert head_segment(u, head_joints(u)) == (1, 3)


def test_segment_transform_is_rigid_and_maps_the_segment():
    rng = np.random.default_rng(0)
    a, b = np.array([0.0, 0, 0]), np.array([0.0, 1, 0])
    c, d = np.array([2.0, 1, 0]), np.array([2.0, 1, 3])          # other place, direction and length
    points = rng.normal(size=(50, 3))
    moved = segment_transform(points, a, b, c, d)
    assert np.allclose(segment_transform(a[None], a, b, c, d), c[None])
    assert np.allclose(np.linalg.norm(moved[:, None] - moved[None], axis=-1),
                       np.linalg.norm(points[:, None] - points[None], axis=-1))
    tip = segment_transform(b[None], a, b, c, d)[0]
    assert np.allclose((tip - c) / np.linalg.norm(tip - c), [0, 0, 1])


def test_head_points_keep_the_points_nearest_to_head_bones():
    u = union_skeleton([dog()])
    near_head = np.array([[0.75, 0.42, 0.0], [0.82, 0.52, 0.01]])
    near_tail = np.array([[-0.45, 0.15, 0.0]])
    kept = head_points(np.concatenate([near_head, near_tail]), dog().joints, dog().parents, head_joints(u))
    assert np.allclose(kept, near_head)


def test_pieces_count_the_separate_lumps_and_ignore_specks():
    rng = np.random.default_rng(0)
    lump = rng.normal(scale=0.05, size=(500, 3))
    assert pieces(lump) == 1
    assert pieces(np.concatenate([lump, lump + [1.0, 0, 0]])) == 2
    assert pieces(np.concatenate([lump, rng.normal(scale=0.01, size=(5, 3)) + [1.0, 0, 0]])) == 1


def test_threshold_share_counts_the_points_where_parents_firmly_disagree():
    logits = np.array([[5.0, -5.0, 5.0, 0.5], [-5.0, -5.0, 4.0, -5.0]])       # (parents, points)
    assert threshold_share(logits) == 0.25


def test_head_zone_starts_at_each_parent_s_head_and_keeps_the_highest():
    from data.axl.chimera import Skeleton
    from pipeline.head_measure import head_zone
    from tests.test_chimera import DOG_JOINTS, DOG_PARENTS, DOG_REGIONS
    named = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), DOG_REGIONS.copy())
    u = union_skeleton([named])
    assert np.flatnonzero(head_zone(u, [named])).tolist() == [3]                # the neck is left out
    assert head_segment(u, head_zone(u, [named])) == (2, 3)
    assert np.flatnonzero(head_zone(union_skeleton([dog()]), [dog()])).tolist() == [3]    # unnamed: its last head bone
    # A parent naming its whole neck as head lifts the zone for both
    neck = DOG_REGIONS.copy()
    neck[2] = DOG_REGIONS[3]
    long_head = Skeleton(DOG_JOINTS.copy(), DOG_PARENTS.copy(), np.zeros(14, bool), neck)
    both = [dog(), long_head]
    u = union_skeleton(both)
    assert sorted(u.origin[0][head_zone(u, both)].tolist()) == [2, 3]          # the union numbers its joints its own way


def test_parent_head_joints_stop_at_joints_the_union_places_elsewhere():
    from data.axl.chimera_n import union_skeleton as us
    u = us([dog()])
    zone = np.zeros(14, bool)
    zone[1] = True                                    # a zone whose top is the dog's spine, which carries the front legs
    zone[[2, 3]] = True
    assert np.flatnonzero(parent_head_joints(u, 0, zone, dog().parents)).tolist() == [1, 2, 3]


def test_unnamed_head_does_not_start_on_an_appendage_bone_prolonging_its_chain():
    from data.axl.chimera import Skeleton
    from pipeline.head_measure import head_zone, own_head_top
    from tests.test_chimera import DOG_JOINTS, DOG_PARENTS
    snout = np.array([[0.85, 0.55, 0.0], [0.92, 0.5, 0.0]])          # appendage bones running on from the head
    appendage = np.zeros(16, bool)
    appendage[14:] = True
    skel = Skeleton(np.concatenate([DOG_JOINTS, snout]), np.concatenate([DOG_PARENTS, [3, 14]]), appendage)
    assert own_head_top(skel) == 3                                    # the last bone of its own, not the snout's tip
    u = union_skeleton([skel])
    assert sorted(u.origin[0][head_zone(u, [skel])].tolist()) == [3, 14, 15]


def test_unnamed_head_chain_made_only_of_appendage_bones_starts_at_their_own_ancestor(monkeypatch):
    import data.axl.chimera_n as chimera_n
    from data.axl.chimera import Skeleton
    from pipeline.head_measure import own_head_top
    from tests.test_chimera import DOG_JOINTS, DOG_PARENTS
    extra = np.array([[0.85, 0.55, 0.0], [0.95, 0.6, 0.05], [1.05, 0.62, 0.08], [0.95, 0.6, -0.05], [1.05, 0.62, -0.08]])
    appendage = np.zeros(19, bool)
    appendage[14:] = True                             # a snout bone branching into two appendage chains, as the sheep's
    skel = Skeleton(np.concatenate([DOG_JOINTS, extra]), np.concatenate([DOG_PARENTS, [3, 14, 15, 14, 17]]), appendage)
    real = chimera_n._head_of

    def appendage_head(u):                            # the head scorer picking one of the appendage chains
        chains, _ = real(u)
        return chains, next(k for k, c in enumerate(chains) if c.nodes.tolist() == [17, 18])
    monkeypatch.setattr(chimera_n, "_head_of", appendage_head)
    assert own_head_top(skel) == 3


def _neck_cloud():
    # a head point on the head bone (1 -> 2), a neck point on the bone 0 -> 1 at 0.023 from it, a paw point far away
    return np.array([[0.51, 0.11, 0.0], [0.49, 0.098, 0.0], [0.5, -1.0, 0.2], [0.75, 0.42, 0.0]])


def test_head_mask_without_band_selects_what_head_points_returns():
    u = union_skeleton([dog()])
    cloud = _neck_cloud()
    m = head_mask(cloud, dog().joints, dog().parents, head_joints(u))
    assert m.dtype == bool and m.shape == (4,)
    assert np.array_equal(cloud[m], head_points(cloud, dog().joints, dog().parents, head_joints(u)))


def test_neck_band_adds_only_points_near_the_head():
    u = union_skeleton([dog()])
    m0 = head_mask(_neck_cloud(), dog().joints, dog().parents, head_joints(u), neck_band=0.0)
    m = head_mask(_neck_cloud(), dog().joints, dog().parents, head_joints(u), neck_band=0.03)
    assert m0.tolist() == [True, False, False, True]
    assert m.tolist() == [True, True, False, True]


def test_head_mask_is_empty_without_head_joints():
    assert not head_mask(_neck_cloud(), dog().joints, dog().parents, np.zeros(len(dog().joints), bool), neck_band=0.03).any()


def test_head_islands_give_each_lump_its_share_and_gap_to_the_largest():
    from scripts.head_islands import kind_of, lumps
    def sheet(n, step, at):
        g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * step
        return np.concatenate([g, np.zeros((len(g), 1))], 1) + at
    big = sheet(60, 0.01, [0, 0, 0])                                  # 3600 points
    small = sheet(30, 0.01, [3, 0, 0])                                # 900 points, far away, as dense
    found = lumps(np.concatenate([big, small]))
    assert len(found) == 2 and found[0][0] == 0.8 and found[1][0] == 0.2
    assert found[0][1] == 0.0 and found[1][1] > 200
    assert kind_of("0d5858a8_parent1") == "parent"
    assert kind_of("0d5858a8_80-20_face_field_own") == "face_field_own" and kind_of("0d5858a8_80-20_direct") == "direct"


def test_pieces_keep_random_draws_on_a_connected_surface_whole():
    for seed in range(20):
        x = np.random.default_rng(seed).normal(size=(1024, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for scale in ([1, 1, 1], [1, 0.3, 0.15], [1, 0.12, 0.12]):      # sphere, flat and long ellipsoids
            assert pieces(x * scale) == 1
    a = np.random.default_rng(0).normal(size=(512, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    assert pieces(np.concatenate([a, a + [2.4, 0, 0]])) == 2          # two spheres 0.4 radius apart

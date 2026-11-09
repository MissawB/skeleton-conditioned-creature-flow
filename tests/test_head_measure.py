import numpy as np

from data.axl.chimera_n import head_joints, union_skeleton
from pipeline.head_measure import (head_points, head_segment, parent_head_joints, pieces, segment_transform,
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

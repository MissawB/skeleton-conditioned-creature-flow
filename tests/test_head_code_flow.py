import numpy as np
from scripts.head_code_flow import head_scores, head_recognition, subtree


def _sphere(n, radius=0.1, center=(0, 0, 0), seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return (p / np.linalg.norm(p, axis=1, keepdims=True) * radius + np.asarray(center)).astype(np.float32)


def test_subtree_takes_the_joint_and_all_its_descendants():
    parents = np.array([-1, 0, 1, 2, 1, 0])
    assert subtree(parents, 1).tolist() == [False, True, True, True, True, False]


def test_head_scores_of_the_real_head_itself_are_near_zero_and_a_haze_is_far():
    real = _sphere(3000)
    same = head_scores(_sphere(3000, seed=1), real)
    assert same["gen_to_real"] < 0.005 and same["out>0.02"] < 0.01 and same["lost>0.03"] < 0.01
    haze = _sphere(3000, seed=2) + np.random.default_rng(3).normal(scale=0.03, size=(3000, 3)).astype(np.float32)
    far = head_scores(haze, real)
    assert far["gen_to_real"] > same["gen_to_real"] and far["out>0.02"] > 0.3 and far["chamfer"] > same["chamfer"]


def test_head_scores_count_missing_parts_on_the_real_side():
    real = np.concatenate([_sphere(2000), _sphere(1000, 0.03, (0.3, 0, 0))])     # a skull and a snout
    skull_only = head_scores(_sphere(2000, seed=1), real)
    assert skull_only["out>0.02"] < 0.01 and skull_only["lost>0.03"] > 0.25


def test_thickness_tells_a_thin_surface_from_a_haze_whatever_its_shape():
    from scripts.head_code_flow import thickness
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(-0.1, 0.1, (2000, 2)), np.zeros(2000)].astype(np.float32)
    slab = plane + np.c_[np.zeros((2000, 2)), rng.normal(scale=0.01, size=2000)].astype(np.float32)
    assert thickness(plane) < 1e-4 and thickness(slab) > 5 * thickness(plane) + 1e-3
    assert thickness(_sphere(2000)) < thickness(slab)


def test_head_recognition_finds_each_head_among_the_real_ones():
    reals = [_sphere(800, r, seed=k) for k, r in enumerate((0.05, 0.1, 0.2))]
    gens = [_sphere(800, r, seed=10 + k) for k, r in enumerate((0.05, 0.1, 0.2))]
    assert head_recognition(gens, reals) == 1.0
    assert head_recognition(gens[::-1], reals) == 1 / 3

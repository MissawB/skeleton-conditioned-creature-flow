import numpy as np


def test_lump_bones_splits_two_balls_and_names_their_bones():
    from scripts.neck_lumps import lump_bones
    rng = np.random.default_rng(0)
    def ball(center, n):
        d = rng.normal(size=(n, 3))
        return center + 0.1 * d / np.linalg.norm(d, axis=1, keepdims=True)
    points = np.concatenate([ball(np.array([0.0, -0.5, 0.0]), 2000), ball(np.array([0.0, 2.0, 0.0]), 2000)])
    joints = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    parents = np.array([-1, 0, 1])
    head = np.array([False, False, True])
    out = lump_bones(points, joints, parents, head, link=4.0)
    assert len(out) == 2 and abs(out[0]["share"] - 0.5) < 0.02 and abs(out[1]["share"] - 0.5) < 0.02
    assert out[0]["gap"] == 0.0 and out[1]["gap"] > 4.0
    assert sorted(l["on_head"] for l in out) == [0.0, 1.0]

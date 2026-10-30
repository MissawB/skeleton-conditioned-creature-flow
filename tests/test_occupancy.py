import numpy as np
from data.axl.occupancy import occupancy, sharp_edge_points


def _box(half=0.5):
    """Axis-aligned cube, 12 triangles with outward normals."""
    v = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for a, b, c, d in quads:
        f += [[a, b, c], [a, c, d]]
    return v, np.array(f)


def _icosphere(subdivisions=3):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7],
         [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        cache, out = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = out
    return np.array(v), np.array(f)


def test_closed_box_inside_outside():
    v, f = _box(half=0.5)
    q = np.array([[0, 0, 0], [0.45, 0, 0], [0.6, 0, 0], [2, 2, 2]], float)
    assert occupancy(q, v, f, thickness=0.0).tolist() == [True, True, False, False]


def test_occupancy_ignores_face_orientation():
    v, f = _box(half=0.5)
    f = np.concatenate([f[:, ::-1], f[:3]])      # every face flipped, a few duplicated
    q = np.array([[0, 0, 0], [0.6, 0, 0]], float)
    assert occupancy(q, v, f, thickness=0.0).tolist() == [True, False]


def test_open_sheet_is_thickened():
    v = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    q = np.array([[0, 0, 0.004], [0, 0, -0.004], [0, 0, 0.02]], float)
    assert occupancy(q, v, f, thickness=0.008).tolist() == [True, True, False]


def test_sharp_edges_lie_on_box_edges():
    v, f = _box(half=0.5)
    p = sharp_edge_points(v, f, 500, np.random.default_rng(0))
    assert len(p) == 500
    assert np.allclose(np.sort(np.abs(p), axis=1)[:, 1:], 0.5, atol=1e-6)   # two coordinates at +-0.5: on an edge


def test_smooth_mesh_has_no_sharp_edges():
    v, f = _icosphere(subdivisions=3)
    assert sharp_edge_points(v, f, 100, np.random.default_rng(0)).shape == (0, 3)

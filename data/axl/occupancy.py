"""
Inside/outside labels and sharp-edge samples taken from a creature mesh, for the per-joint field cache.
Game meshes are often open or single-sided (wings, capes, antennae as one sheet): the generalized winding number gives
the inside of closed parts, and a thin shell of thickness around the surface gives sheets a volume.
"""
import numpy as np

def occupancy(query: np.ndarray, vertices: np.ndarray, faces: np.ndarray, thickness: float) -> np.ndarray:
    """(Q,) bool: |winding number| > 0.5 (orientation-free), or closer than thickness to the surface."""
    import igl                      # only the cache build needs it: the training (Kaggle) imports this module without it
    q = np.ascontiguousarray(query, dtype=np.float64)
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    inside = np.abs(igl.fast_winding_number(v, f, q)) > 0.5
    if thickness > 0:
        sq_dist, _, _ = igl.point_mesh_squared_distance(q, v, f)
        inside |= sq_dist < thickness ** 2
    return inside

def sharp_edge_points(vertices: np.ndarray, faces: np.ndarray, num_points: int, rng: np.random.Generator,
                      angle_deg: float = 30.0) -> np.ndarray:
    """Points drawn uniformly along the edges whose dihedral angle exceeds angle_deg, and along boundary edges."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    owner = np.tile(np.arange(len(f)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    starts = np.concatenate([[True], np.any(key[1:] != key[:-1], axis=1)])
    group = np.cumsum(starts) - 1
    count = np.bincount(group)
    first = np.where(starts)[0]
    sharp = count[group[first]] == 1                          # boundary edge
    # Edges shared by two faces or more: compare the first two (non-manifold edges are rare and count as sharp)
    pair = count[group[first]] >= 2
    a, b = owner[first[pair]], owner[np.minimum(first[pair] + 1, len(owner) - 1)]
    # |cos| ignores inconsistent face orientation
    cos = np.abs(np.einsum("ij,ij->i", normals[a], normals[b]))
    sharp[pair] = (cos < np.cos(np.radians(angle_deg))) | (count[group[first[pair]]] > 2)
    chosen = key[first[sharp]]
    if len(chosen) == 0:
        return np.zeros((0, 3))
    p0, p1 = v[chosen[:, 0]], v[chosen[:, 1]]
    length = np.linalg.norm(p1 - p0, axis=1)
    if length.sum() <= 0:
        return np.zeros((0, 3))
    pick = rng.choice(len(chosen), size=num_points, p=length / length.sum())
    t = rng.random((num_points, 1))
    return p0[pick] + t * (p1[pick] - p0[pick])

"""
Bones for appendages: the generator dresses bones well and loses what has none (wings, antennae, cubic corners). The
points far from a creature's rig are split into connected regions; each region gets a branch that follows its axis,
from the centroids of geodesic distance levels measured from the point nearest to the rig, split where the region forks.
"""
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from pipeline.creature_eval import distance_to_skeleton

MIN_LEVEL_POINTS = 5        # smaller pieces of a level get no joint: they follow the joint below them

def _graph(points: np.ndarray, link: float):
    pairs = cKDTree(points).query_pairs(link, output_type="ndarray")
    w = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1) + 1e-9
    n = len(points)
    return coo_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()

def _branch(points: np.ndarray, graph, root: int, attach: int, step: float, first_joint: int):
    """Joints (M,3), their parents (global indices) and the joint owning each point of one connected region."""
    geo, pred = dijkstra(graph, indices=root, return_predecessors=True)
    level = np.floor(geo / step).astype(np.int64)
    comp = np.full(len(points), -1)
    joints, parents, owner = [], [], np.full(len(points), attach)
    for lv in range(level.max() + 1):
        members = np.where(level == lv)[0]
        if not len(members):
            continue
        sub = graph[members][:, members]
        _, labels = connected_components(sub, directed=False)
        for lab in np.unique(labels):
            pts = members[labels == lab]
            # the joint below: follow the shortest paths back to a lower level, take the most frequent joint there
            below = []
            for k in pts:
                while k >= 0 and level[k] == lv:
                    k = pred[k]
                below.append(comp[k] if k >= 0 else -1)
            below = [b for b in below if b >= 0]
            parent = np.bincount(below).argmax() if below else attach
            if len(pts) < MIN_LEVEL_POINTS:
                comp[pts] = parent
                owner[pts] = parent if parent == attach else parents[parent - first_joint]
                continue
            index = first_joint + len(joints)
            joints.append(points[pts].mean(axis=0))
            parents.append(parent)
            comp[pts] = index
            owner[pts] = parent               # a joint owns the segment towards its children
    return np.array(joints).reshape(-1, 3), np.array(parents, dtype=np.int64), owner

def extend_rig(points: np.ndarray, joints: np.ndarray, parents: np.ndarray, reach: float = 0.25, link: float = 0.04,
               step: float = 0.06, min_points: int = 30, max_bones: int = 48) -> dict:
    """
    The rig with branches added for the regions farther than reach from it: joints and parents (original first),
    point_joint (joint owning each point, -1 when its skin is unchanged) and the number of joints added.
    """
    points, joints, parents = np.asarray(points, np.float64), np.asarray(joints, np.float64), np.asarray(parents, np.int64)
    out = {"joints": joints.copy(), "parents": parents.copy(), "point_joint": np.full(len(points), -1), "added": 0}
    d = distance_to_skeleton(torch.from_numpy(points).float(), torch.from_numpy(joints).float(), torch.from_numpy(parents)).numpy()
    far = np.where(d > reach)[0]
    if len(far) < min_points:
        return out
    graph = _graph(points[far], link)
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    real = np.where(parents >= -1)[0]             # padding (-2) never anchors a branch
    new_joints, new_parents = [joints], [parents]
    count = 0
    for region in np.argsort(-sizes, kind="stable"):
        if sizes[region] < min_points or count >= max_bones:
            break
        idx = far[labels == region]
        sub = graph[labels == region][:, labels == region]
        root = int(np.argmin(d[idx]))
        attach = int(real[np.argmin(np.linalg.norm(joints[real] - points[idx[root]], axis=1))])
        # A region that would need more joints than are left gets coarser levels instead of being dropped
        region_step = step
        while True:
            bj, bp, owner = _branch(points[idx], sub, root, attach, region_step, len(joints) + count)
            if count + len(bj) <= max_bones:
                break
            region_step *= 2
        new_joints.append(bj)
        new_parents.append(bp)
        out["point_joint"][idx] = owner
        count += len(bj)
    out["joints"], out["parents"], out["added"] = np.concatenate(new_joints), np.concatenate(new_parents), count
    return out

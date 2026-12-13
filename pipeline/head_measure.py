"""
Measures of the head of a chimera alone (reports/État de l'art fusion des têtes.md, option M): which points of a cloud
belong to the head, the head of each parent brought onto the child's head bone, how many lumps the head breaks into,
and how much of its surface stands where the parents firmly disagree (a threshold surface of the blend, not a feature
of either parent). Pure numpy and scipy, but for the nearest bone shared with pipeline.field_blend.
"""
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from data.axl.chimera import _children

MIN_PIECE = 0.02        # a lump holding less than this share of the head's points is a speck, not a piece
LINK = 4.0              # two points are joined when closer than this many median spacings: 2.5 broke random draws on
                        # a connected surface into ~5 lumps (reports/État de l'art têtes nettes.md, §33)
FIRM = 2.0              # a parent's logit beyond +-FIRM firmly holds a point inside or outside


def _ancestors(parents: np.ndarray, j: int) -> list:
    """j and the joints above it, up to the root."""
    out = []
    while j >= 0:
        out.append(int(j))
        j = parents[j]
    return out


def subtree(parents: np.ndarray, top: int) -> np.ndarray:
    """(K,) bool: joint top and all its descendants."""
    def below(j):
        while j >= 0:
            if j == top:
                return True
            j = parents[j]
        return False
    return np.array([below(j) for j in range(len(parents))])


def own_head_top(skel) -> int:
    """The joint a parent's head starts at, on its own: the highest joint below its head chain's top
    (data.axl.chimera_n) it names as a head, or, naming none, the end of its head chain, brought up to the nearest of
    its own bones: appendage bones hanging from the head (a snout, a horn), even a whole chain of them the head scorer
    took for the head, must not take the head's place."""
    from data.axl.chimera_n import _head_of, head_joints, union_skeleton
    from data.axl.regions import HEAD
    u = union_skeleton([skel])                          # a union of one is the parent, joint for joint
    chains, head = _head_of(u)
    named = [] if skel.region is None else [j for j in np.flatnonzero(head_joints(u)) if skel.region[j] == HEAD]
    if named:
        return min(named, key=lambda j: len(_ancestors(skel.parents, j)))
    j = int(chains[head].nodes[-1])
    while skel.appendage[j] and skel.parents[j] >= 0:  # up to the nearest bone of its own
        j = int(skel.parents[j])
    return j


def head_zone(u, skeletons: list) -> np.ndarray:
    """
    (K,) bool: the head of the union without the neck it may share a chain with. Each parent's head starts where it
    does on its own (own_head_top); the zone is everything below the deepest union joint above all these starts, the
    union's head chain (data.axl.chimera_n.head_joints) when no parent's start stands in the union.
    """
    from data.axl.chimera import MEMBER
    from data.axl.chimera_n import head_joints
    starts = []
    for i, skel in enumerate(skeletons):
        top = own_head_top(skel)
        held = np.flatnonzero((u.origin[i] == top) & (u.role[i] == MEMBER))
        if len(held):
            starts.append(int(held[0]))
    if not starts:
        return head_joints(u)
    top = starts[0]
    for j in starts[1:]:                                # the deepest joint above every start
        ancestors = set(_ancestors(u.parents, j))
        while top not in ancestors:
            top = int(u.parents[top])
    out = np.zeros(len(u.parents), bool)
    children = _children(u.parents)
    stack = [top]
    while stack:
        j = stack.pop()
        out[j] = True
        stack.extend(children[j])
    return out


def parent_head_joints(u, i: int, head: np.ndarray, parent_parents: np.ndarray) -> np.ndarray:
    """(K_i,) bool: the joints of parent i standing under the child's head joints, with their descendants, except those
    the union places outside the head (a spine joint carrying the legs keeps its legs out)."""
    out = np.zeros(len(parent_parents), bool)
    children = _children(parent_parents)
    elsewhere = set(int(j) for j in u.origin[i][~head] if j >= 0)
    stack = [int(j) for j in u.origin[i][head] if j >= 0]
    while stack:
        j = stack.pop()
        if not out[j]:
            out[j] = True
            stack.extend(c for c in children[j] if c not in elsewhere)
    return out


def head_segment(u, head: np.ndarray) -> tuple:
    """(attach, tip) joints of the union: the joint the head hangs from and the end of the head chain's main line
    (the deepest head joint reached by first children), or None when the head is the root."""
    top = int(np.flatnonzero(head)[0])
    attach = int(u.parents[top])
    if attach < 0:
        return None
    children = _children(u.parents)
    tip = top
    while len(children[tip]) == 1:
        tip = children[tip][0]
    return attach, tip


def segment_rotation(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """(3,3) smallest rotation turning the direction a -> b to c -> d (a half turn about a normal axis when opposite)."""
    u = (b - a) / max(np.linalg.norm(b - a), 1e-12)
    v = (d - c) / max(np.linalg.norm(d - c), 1e-12)
    w, cos = np.cross(u, v), float(u @ v)
    if cos < -0.9999:
        axis = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + k + k @ k / (1 + cos)


def segment_transform(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """points moved rigidly so that a goes to c and the direction a -> b turns to c -> d (no scaling)."""
    return (points - a) @ segment_rotation(a, b, c, d).T + c


def head_mask(cloud: np.ndarray, joints: np.ndarray, parents: np.ndarray, head: np.ndarray, neck_band: float = 0.0) -> np.ndarray:
    """
    (N,) bool: the points of cloud whose nearest bone (named by its child joint) is a head joint, and with neck_band > 0
    also the points closer than neck_band to one of them, so that a redrawn head joins its neck.
    """
    from pipeline.field_blend import _nearest_bone
    if not np.asarray(head).any() or len(cloud) == 0:
        return np.zeros(len(cloud), bool)
    bone, _ = _nearest_bone(torch.as_tensor(cloud, dtype=torch.float32), torch.as_tensor(joints, dtype=torch.float32),
                            torch.as_tensor(parents, dtype=torch.long))
    mask = np.asarray(head)[bone.numpy()].astype(bool)
    if neck_band > 0 and mask.any() and not mask.all():
        distance, _ = cKDTree(cloud[mask]).query(cloud[~mask], distance_upper_bound=neck_band)
        mask[np.flatnonzero(~mask)[distance < neck_band]] = True
    return mask


def head_points(cloud: np.ndarray, joints: np.ndarray, parents: np.ndarray, head: np.ndarray) -> np.ndarray:
    """The points of cloud whose nearest bone (named by its child joint) is a head joint."""
    return cloud[head_mask(cloud, joints, parents, head)]


def pieces(points: np.ndarray, min_share: float = MIN_PIECE, link: float = LINK) -> int:
    """Number of lumps of points holding at least min_share of them, points closer than link median spacings joined."""
    if len(points) < 2:
        return len(points)
    tree = cKDTree(points)
    spacing = float(np.median(tree.query(points, k=2)[0][:, 1]))
    pairs = tree.query_pairs(link * max(spacing, 1e-9), output_type="ndarray")
    from scipy.sparse import coo_matrix
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return int((sizes >= min_share * len(points)).sum())


def threshold_share(logits: np.ndarray, firm: float = FIRM) -> float:
    """Share of the points (columns) where one parent (row) holds them firmly inside and another firmly outside (a parent
    taking no part in a point gives it 0, neither)."""
    logits = np.asarray(logits)
    return float(((logits.max(0) > firm) & (logits.min(0) < -firm)).mean()) if logits.size else 0.0

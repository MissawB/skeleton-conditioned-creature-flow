"""
Head of a rig whose bones are unnamed ("reports/État de l'art appariement limites restantes.md", option C): each chain
gets a score from a small network trained on the rigs that name their head (scripts/train_region_model.py, the names
being the only labels, as SAMoR and Rigel3D do), and the best scoring chain is the head chain. Inference is pure numpy,
the weights a small JSON file, so it ports to the browser like data.axl.chimera.
"""
import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("region_model.json")
MIRROR_TOL = 0.15     # two chains mirror each other when the flipped end of one lies this close (share of the scale)


def chain_table(skel, chains: list) -> np.ndarray:
    """
    (C, F) features of each chain, in the root's frame scaled by the rig's size: where its end and its start lie, its
    side, length and joint count, whether it touches the ground, is an appendage, a leaf, how deep it hangs, what it
    carries (descendant joints, leaves, child chains), whether a chain mirrors it, and the rank of its end among the
    chains by height, by forwardness and by distance from the root.
    """
    from data.axl.chimera import _children, chain_features
    feats = chain_features(skel, chains)
    joints = skel.joints
    root = joints[skel.parents < 0][0]
    scale = max(float(np.linalg.norm(joints.max(0) - joints.min(0))), 1e-6)
    kids = _children(skel.parents)
    n = len(chains)
    child_chains = [[q for q, d in enumerate(chains) if d.parent == k] for k in range(n)]
    depth = np.zeros(n)
    for k, c in enumerate(chains):
        depth[k] = depth[c.parent] + 1 if c.parent >= 0 else 0
    leaves = np.array([sum(1 for j in _subtree_joints(kids, int(c.nodes[0])) if not kids[j]) for c in chains], float)
    ends = np.array([(f["end"] - root) / scale for f in feats])
    starts = np.array([(f["start"] - root) / scale for f in feats])
    flipped = ends * np.array([1.0, 1.0, -1.0])
    mirror = np.array([any(q != k and np.linalg.norm(flipped[k] - ends[q]) < MIRROR_TOL and abs(ends[k, 2]) > 0.02
                           for q in range(n)) for k in range(n)], float)
    dist = np.linalg.norm(ends, axis=1)

    def rank(v):
        return np.argsort(np.argsort(v)) / max(n - 1, 1)
    table = np.column_stack([
        ends[:, 0], ends[:, 1], np.abs(ends[:, 2]), starts[:, 0], starts[:, 1], np.abs(starts[:, 2]),
        np.array([abs(f["side"]) for f in feats]) / scale,
        np.array([f["length"] for f in feats]) / scale, np.log1p([len(c.nodes) for c in chains]),
        np.array([f["ground"] for f in feats], float), np.array([f["appendage"] for f in feats], float),
        np.array([not cc for cc in child_chains], float), depth / max(depth.max(), 1), np.log1p(depth),
        np.log1p([f["descendants"] for f in feats]), np.array([f["descendants"] for f in feats]) / len(joints),
        np.log1p(leaves), np.log1p([len(cc) for cc in child_chains]), mirror, dist,
        rank(ends[:, 1]), rank(ends[:, 0]), rank(ends[:, 0] + ends[:, 1]), rank(dist),
    ])
    return table.astype(np.float64)


def _subtree_joints(kids: list, root: int) -> list:
    out, stack = [], [root]
    while stack:
        j = stack.pop()
        out.append(j)
        stack.extend(kids[j])
    return out


def _load(path: Path = WEIGHTS):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: np.asarray(v, np.float64) for k, v in raw.items()}


_MODEL = {}
_RECENT = {}          # a fusion asks for the head of the same rig many times: the last scores, by rig and chains
RECENT_SIZE = 16


def scores(skel, chains: list, path: Path = WEIGHTS):
    """(C,) score of each chain as the head chain, None when no trained weights exist."""
    if path not in _MODEL:
        _MODEL[path] = _load(path)
    m = _MODEL[path]
    if m is None:
        return None
    key = (str(path), skel.joints.tobytes(), skel.parents.tobytes(), skel.appendage.tobytes(),
           tuple(int(c.nodes[0]) for c in chains), tuple(len(c.nodes) for c in chains))
    if key not in _RECENT:
        x = (chain_table(skel, chains) - m["mean"]) / m["std"]
        h = np.maximum(x @ m["w1"] + m["b1"], 0.0)
        h = np.maximum(h @ m["w2"] + m["b2"], 0.0)
        if len(_RECENT) >= RECENT_SIZE:
            _RECENT.pop(next(iter(_RECENT)))
        _RECENT[key] = (h @ m["w3"] + m["b3"]).ravel()
    return _RECENT[key].copy()

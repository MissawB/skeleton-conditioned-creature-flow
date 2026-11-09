"""
Regions of the limbs of a rig whose bones are unnamed (the second half of option C of "reports/État de l'art appariement
limites restantes.md"): each limb hanging from the body gets the probabilities of being a head accessory, a tail, a
wing, a front or a hind limb from a small network trained on the rigs that name them (scripts/train_limb_model.py, the
names being the only labels). data.axl.chimera weighs its limb pairs by them when the names do not tell. Inference is
pure numpy, the weights a small JSON file, as data.axl.region_model.
"""
import json
from pathlib import Path

import numpy as np

from data.axl.regions import FRONT, HEAD, HIND, TAIL, WING

WEIGHTS = Path(__file__).with_name("limb_model.json")
CLASSES = (HEAD, TAIL, WING, FRONT, HIND)
FEATURES = 28        # columns of limb_table
MIRROR_TOL = 0.25     # two limbs on one body chain mirror each other when their sides and reaches agree this closely


def body_limbs(skel, chains: list) -> list:
    """The chains hanging from the body (the path to the head chain and the trunk branches), as
    data.axl.chimera.match_skeletons pairs them."""
    from data.axl.chimera import _trunk_branches, body_path, chain_features, head_chain
    feats = chain_features(skel, chains)
    path = body_path(chains, head_chain(skel, chains, feats))
    body = set(path) | set(_trunk_branches(skel, chains, feats, set(path)))
    return [k for k, c in enumerate(chains) if k not in body and c.parent in body]


def limb_table(skel, chains: list, tops: list) -> np.ndarray:
    """
    (L, F) features of each limb (tops: its top chain), in the body's frame (data.axl.chimera.body_axis) scaled by the
    rig's size: where it hangs along the body and where its foot stands, its foot's rank among the ground limbs, its
    direction from the attach (forward along the body's horizontal axis, up, sideways), reach, ground contact, side, whether it is an appendage, what it
    carries, whether it hangs from the head chain or a trunk branch, the heights of its attach and foot, how far its
    attach lies from the head, whether a limb mirrors it, how many limbs share its body chain, how many touch the
    ground, and the ranks of its attach and its foot along the body among the limbs.
    """
    from data.axl.chimera import (_children, _limb_features, _rank_feet, _subtree, attach_positions, body_axis,
                                  body_path, chain_features, head_chain)
    feats = chain_features(skel, chains)
    head = head_chain(skel, chains, feats)
    path = set(body_path(chains, head))
    at = attach_positions(skel, chains, feats)
    rear, axis = body_axis(skel, chains, feats)
    limbs = [_limb_features(skel, chains, k, at, (rear, axis)) for k in tops]
    _rank_feet(limbs)
    joints = skel.joints
    scale = max(float(np.linalg.norm(joints.max(0) - joints.min(0))), 1e-6)
    y_min, height = joints[:, 1].min(), max(float(np.ptp(joints[:, 1])), 1e-6)
    length = float(axis @ axis)
    flat = axis * np.array([1.0, 0.0, 1.0])
    unit = flat / np.linalg.norm(flat) if float(flat @ flat) > 1e-12 else np.zeros(3)    # forward, horizontal
    tip = rear + axis
    kids = _children(skel.parents)
    rows = []
    for k, f in zip(tops, limbs):
        c = chains[k]
        sub = _subtree(kids, int(c.nodes[0]))
        rel = joints[sub] - joints[c.attach]
        foot = joints[sub[int(np.argmax(np.linalg.norm(rel, axis=1)))]]
        twins = [g for q, g in zip(tops, limbs) if q != k and chains[q].parent == c.parent]
        mirror = any(f["side"] * g["side"] < 0 and abs(abs(f["side"]) - abs(g["side"])) < MIRROR_TOL * scale
                     and abs(np.log(f["reach"] / g["reach"])) < MIRROR_TOL for g in twins)
        rows.append([
            f["s"], f["foot"] is not None, f["foot"] if f["foot"] is not None else 0.0,
            f["rank"] is not None, f["rank"] if f["rank"] is not None else 0.0,
            float(f["direction"] @ unit), f["direction"][1], abs(f["direction"][2]),
            f["reach"] / scale, f["ground"], abs(f["side"]) / scale, f["appendage"],
            np.log1p(len(sub)), np.log1p(sum(1 for j in sub if not kids[j])),
            np.log1p(sum(1 for q, d in enumerate(chains) if int(d.nodes[0]) in sub)),
            c.parent == head, c.parent in path,
            (joints[c.attach, 1] - y_min) / height, (foot[1] - y_min) / height,
            float((foot - rear) @ axis / length) if length > 1e-12 else 0.0,
            float(np.linalg.norm(joints[c.attach] - tip)) / scale, (foot[1] - tip[1]) / height,
            mirror, np.log1p(len(twins)), np.log1p(len(tops)), np.log1p(sum(g["ground"] for g in limbs)),
        ])
    if not rows:
        return np.zeros((0, FEATURES))
    table = np.array(rows, np.float64)
    rank = lambda v: np.argsort(np.argsort(v)) / max(len(tops) - 1, 1)
    return np.column_stack([table, rank(table[:, 0]), rank(table[:, 19])])     # attach and foot ranks along the body


def _load(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: np.asarray(v, np.float64) for k, v in raw.items()}


_MODEL = {}
_RECENT = {}          # a fusion asks for the same rig's limbs more than once: the last guesses, by rig and limbs
RECENT_SIZE = 16


def guesses(skel, chains: list, tops: list, path: Path = WEIGHTS):
    """(L, len(CLASSES)) probabilities of each limb's region, None when no trained weights exist."""
    if path not in _MODEL:
        _MODEL[path] = _load(path)
    m = _MODEL[path]
    if m is None:
        return None
    key = (str(path), skel.joints.tobytes(), skel.parents.tobytes(), skel.appendage.tobytes(),
           tuple(int(c.nodes[0]) for c in chains), tuple(len(c.nodes) for c in chains), tuple(tops))
    if key not in _RECENT:
        if not len(tops):
            return np.zeros((0, len(CLASSES)))
        x = (limb_table(skel, chains, tops) - m["mean"]) / m["std"]
        h = np.maximum(x @ m["w1"] + m["b1"], 0.0)
        h = np.maximum(h @ m["w2"] + m["b2"], 0.0)
        logits = h @ m["w3"] + m["b3"]
        p = np.exp(logits - logits.max(1, keepdims=True))
        if len(_RECENT) >= RECENT_SIZE:
            _RECENT.pop(next(iter(_RECENT)))
        _RECENT[key] = p / p.sum(1, keepdims=True)
    return _RECENT[key].copy()

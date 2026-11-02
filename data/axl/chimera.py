"""
Skeleton fusion for chimeras (docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md): two extended rigs of any
topology are cut into chains, the chains are matched hierarchically (Hungarian assignment with an unmatched option and
structural rules), and a child skeleton is built whose topology does not depend on the weight. Pure numpy and scipy, so
it can be ported to the browser.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

GROUND_FRAC = 0.1     # a chain whose end is this close (share of the height) to the lowest joint touches the ground
UNMATCHED_COST = 0.6  # cost of leaving a chain unmatched, against start + end + length distances in unit-sphere units
DESC_RATIO = 3        # two chains whose subtrees differ more than this (plus 2 joints) never match
SIDE_EPS = 0.05       # chains farther than this from the mid-plane have a side, and never match the other side
BIG = 1e6


@dataclass
class Skeleton:
    joints: np.ndarray        # (J, 3)
    parents: np.ndarray       # (J,), root -1
    appendage: np.ndarray     # (J,) bool, appendage bones of the annex


@dataclass
class Chain:
    nodes: np.ndarray         # joint indices, top to bottom
    attach: int               # parent joint of nodes[0], -1 for the root chain
    parent: int               # index of the parent chain, -1 for the root chain


def _children(parents: np.ndarray) -> list:
    children = [[] for _ in parents]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)
    return children


def split_chains(parents: np.ndarray) -> list:
    """Chains cut at the joints with 0 or several children, root chain first, then breadth first."""
    children = _children(parents)
    root = int(np.where(parents == -1)[0][0])
    chains, queue = [], [(root, -1)]
    while queue:
        start, parent_chain = queue.pop(0)
        nodes = [start]
        while len(children[nodes[-1]]) == 1:
            nodes.append(children[nodes[-1]][0])
        chains.append(Chain(np.array(nodes), int(parents[start]), parent_chain))
        queue.extend((c, len(chains) - 1) for c in children[nodes[-1]])
    return chains


def _subtree_size(children: list, root: int) -> int:
    stack, count = [root], 0
    while stack:
        j = stack.pop()
        count += 1
        stack.extend(children[j])
    return count


def chain_features(skel: Skeleton, chains: list) -> list:
    """Geometric description of each chain: start (attach), end, length, side (mean z), descendants, ground, appendage."""
    children = _children(skel.parents)
    y_min, y_max = skel.joints[:, 1].min(), skel.joints[:, 1].max()
    feats = []
    for c in chains:
        line = skel.joints[c.nodes] if c.attach < 0 else np.concatenate([skel.joints[[c.attach]], skel.joints[c.nodes]])
        end = skel.joints[c.nodes[-1]]
        feats.append({"start": line[0], "end": end, "length": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()),
                      "side": float(skel.joints[c.nodes, 2].mean()),
                      "descendants": _subtree_size(children, int(c.nodes[0])),
                      "ground": bool(end[1] < y_min + GROUND_FRAC * (y_max - y_min)),
                      "appendage": bool(skel.appendage[c.nodes].all())})
    return feats


def _cost(fa: dict, fb: dict) -> float:
    big = (fa["ground"] != fb["ground"] or fa["appendage"] != fb["appendage"]
           or max(fa["descendants"], fb["descendants"]) > DESC_RATIO * min(fa["descendants"], fb["descendants"]) + 2
           or (abs(fa["side"]) > SIDE_EPS and abs(fb["side"]) > SIDE_EPS and fa["side"] * fb["side"] < 0))
    if big:
        return BIG
    return float(np.linalg.norm(fa["start"] - fb["start"]) + np.linalg.norm(fa["end"] - fb["end"])
                 + abs(fa["length"] - fb["length"]))


def match_chains(a: Skeleton, ca: list, b: Skeleton, cb: list, unmatched_cost: float = UNMATCHED_COST) -> dict:
    """
    Chain index of A -> chain index of B. The roots match; the child chains of each matched pair are assigned by the
    Hungarian algorithm with an unmatched option, and an unmatched chain takes its whole subtree with it.
    """
    fa, fb = chain_features(a, ca), chain_features(b, cb)
    kids_a = [[k for k, c in enumerate(ca) if c.parent == i] for i in range(len(ca))]
    kids_b = [[k for k, c in enumerate(cb) if c.parent == j] for j in range(len(cb))]
    matched, queue = {0: 0}, [(0, 0)]
    while queue:
        i, j = queue.pop(0)
        ra, rb = kids_a[i], kids_b[j]
        n, m = len(ra), len(rb)
        if n == 0 or m == 0:
            continue
        cost = np.zeros((n + m, n + m))
        cost[:n, :m] = [[_cost(fa[x], fb[y]) for y in rb] for x in ra]
        cost[:n, m:] = BIG
        cost[n:, :m] = BIG
        cost[np.arange(n), m + np.arange(n)] = unmatched_cost      # row x left unmatched
        cost[n + np.arange(m), np.arange(m)] = unmatched_cost      # column y left unmatched
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if r < n and c < m and cost[r, c] < BIG:
                matched[ra[r]] = rb[c]
                queue.append((ra[r], rb[c]))
    return matched


@dataclass
class Child:
    joints: np.ndarray        # (K, 3)
    parents: np.ndarray       # (K,)
    presence: np.ndarray      # (K,) float32
    origin_a: np.ndarray      # (K,) joint of A standing exactly here at w = 1, or -1
    origin_b: np.ndarray      # (K,) joint of B standing exactly here at w = 0, or -1
    presence_a: np.ndarray    # (J_A,) presence of each joint of A in the child
    presence_b: np.ndarray    # (J_B,)
    matched: dict             # chain of A -> chain of B
    from_a: np.ndarray        # (K,) joint of an unmatched part of A
    from_b: np.ndarray        # (K,) joint of an unmatched part of B


MERGE_EPS = 1e-3      # arc parameters of A and B closer than this make one joint of the child


def arc_params(points: np.ndarray) -> np.ndarray:
    """Normalised cumulative arc length of a polyline, in [0, 1]; evenly spread when the polyline has no length."""
    if len(points) < 2:
        return np.zeros(len(points))
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return cum / cum[-1] if cum[-1] > 1e-12 else np.linspace(0.0, 1.0, len(points))


def _at(line: np.ndarray, params: np.ndarray, t: float) -> np.ndarray:
    if len(line) == 1:
        return line[0]
    k = int(np.clip(np.searchsorted(params, t, side="right") - 1, 0, len(line) - 2))
    seg = params[k + 1] - params[k]
    if t <= params[k] or seg <= 1e-12:
        return line[k]
    if t >= params[k + 1]:
        return line[k + 1]
    return line[k] + (t - params[k]) / seg * (line[k + 1] - line[k])


def _line(skel: Skeleton, c: Chain) -> tuple:
    """Polyline of a chain (attach joint first unless root) and the arc parameters of its nodes."""
    if c.attach < 0:
        line = skel.joints[c.nodes]
        t = arc_params(line)
        return line, t, t
    line = np.concatenate([skel.joints[[c.attach]], skel.joints[c.nodes]])
    t = arc_params(line)
    return line, t, t[1:]


def _union(ta: np.ndarray, tb: np.ndarray) -> list:
    """(t, joint index in the A chain or -1, in the B chain or -1), sorted; a B parameter close to a free A one merges."""
    entries = [[t, k, -1] for k, t in enumerate(ta)]
    for k, t in enumerate(tb):
        free = [e for e in entries if e[2] < 0 and e[1] >= 0 and abs(e[0] - t) < MERGE_EPS]
        if free:
            min(free, key=lambda e: abs(e[0] - t))[2] = k
        else:
            entries.append([t, -1, k])
    return sorted(entries, key=lambda e: (e[0], e[1] < 0))


def fuse(a: Skeleton, b: Skeleton, w: float, presence_curve=lambda p: p) -> Child:
    """
    Child skeleton for weight w of A (1 - w of B). Matched chains: union of both parents' arc parameters, positions
    lerped. Unmatched chains with their subtrees: shrunk towards their attach as in training (attach + p (joint - attach)),
    with presence p = presence_curve(weight of their parent). The topology depends only on A and B.
    """
    ca, cb = split_chains(a.parents), split_chains(b.parents)
    matched = match_chains(a, ca, b, cb)
    joints, parents, presence, origin_a, origin_b, from_a, from_b = [], [], [], [], [], [], []
    a2c, b2c = {}, {}

    def add(x, parent, p, oa, ob, fa=False, fb=False):
        joints.append(x); parents.append(parent); presence.append(p)
        origin_a.append(oa); origin_b.append(ob); from_a.append(fa); from_b.append(fb)
        return len(joints) - 1

    for i, c in enumerate(ca):                         # breadth first: a matched chain's parent chain comes first
        if i not in matched:
            continue
        d = cb[matched[i]]
        line_a, ta, na = _line(a, c)
        line_b, tb, nb = _line(b, d)
        parent = a2c[c.attach] if c.attach >= 0 else -1
        for t, ka, kb in _union(na, nb):
            x = w * _at(line_a, ta, t) + (1 - w) * _at(line_b, tb, t)
            ja, jb = (int(c.nodes[ka]) if ka >= 0 else -1), (int(d.nodes[kb]) if kb >= 0 else -1)
            parent = add(x, parent, 1.0, ja, jb)
            if ja >= 0:
                a2c[ja] = parent
            if jb >= 0:
                b2c[jb] = parent

    presence_a, presence_b = np.ones(len(a.parents), np.float32), np.ones(len(b.parents), np.float32)
    joints_arr = lambda: np.array(joints)
    for skel, chains, own, to_child, weight, side in ((a, ca, set(matched), a2c, w, "a"),
                                                      (b, cb, set(matched.values()), b2c, 1 - w, "b")):
        p = float(presence_curve(weight))
        children = _children(skel.parents)
        for k, c in enumerate(chains):
            if k in own or c.parent not in own:          # only the top chain of each unmatched subtree
                continue
            anchor = joints_arr()[to_child[c.attach]]
            stack = [int(c.nodes[0])]
            while stack:
                j = stack.pop(0)
                x = anchor + p * (skel.joints[j] - skel.joints[c.attach])
                to_child[j] = add(x, to_child[int(skel.parents[j])], p, j if side == "a" else -1,
                                  j if side == "b" else -1, side == "a", side == "b")
                (presence_a if side == "a" else presence_b)[j] = p
                stack.extend(children[j])
    return Child(np.array(joints), np.array(parents, np.int64), np.array(presence, np.float32),
                 np.array(origin_a, np.int64), np.array(origin_b, np.int64), presence_a, presence_b, matched,
                 np.array(from_a), np.array(from_b))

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

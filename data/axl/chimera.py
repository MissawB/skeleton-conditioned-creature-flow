"""
Skeleton fusion for chimeras (docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md): two extended rigs of any
topology are cut into chains, the chains are matched hierarchically (Hungarian assignment with an unmatched option and
structural rules), and a child skeleton is built whose topology does not depend on the weight. Pure numpy and scipy, so
it can be ported to the browser.
"""
from dataclasses import dataclass

import numpy as np

GROUND_FRAC = 0.1     # a chain whose end is this close (share of the height) to the lowest joint touches the ground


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

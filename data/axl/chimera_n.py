"""
Chimeras of N parents (docs/superpowers/specs/2026-11-03-chimeres-n-parents-design.md): a common skeleton is built by
fusing the parents one after the other in the order of the list (data/axl/chimera.py), each joint keeping, for every
parent, its position in that parent and how the parent takes part in it (member, carrier or absent). The topology thus
depends only on the ordered list of parents, never on the weights. Pure numpy and scipy.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from data.axl.chimera import (ABSENT, CARRIER, MEMBER, SIDE_EPS, Skeleton, _children, chain_features, fuse, head_chain,
                              split_chains)

DOSE = 0.8            # default dose of chance: spread of the per-part weights around the global ones
MIRROR_EPS = 0.1      # two parts are mirror images when one's centre, flipped in z, is this close to the other's


@dataclass
class Union:
    parents: np.ndarray       # (K,)
    reference: np.ndarray     # (K, 3) equal weights, nothing shrunk: what the next parent is matched against
    appendage: np.ndarray     # (K,) bool
    pos: np.ndarray           # (N, K, 3) position of each joint in each parent
    role: np.ndarray          # (N, K) int8 ABSENT / MEMBER / CARRIER
    origin: np.ndarray        # (N, K) joint of the parent standing exactly here, or -1
    region: Optional[np.ndarray] = None   # (K,) int8 named region of each joint (data.axl.regions), None if none named


def union_skeleton(parents: list) -> Union:
    first = parents[0]
    k = len(first.parents)
    u = Union(first.parents.copy(), first.joints.astype(np.float64), first.appendage.copy(),
              first.joints[None].astype(np.float64), np.full((1, k), MEMBER, np.int8), np.arange(k)[None],
              None if first.region is None else first.region.copy())
    for i, skel in enumerate(parents[1:], start=2):
        child = fuse(Skeleton(u.reference, u.parents, u.appendage, u.region), skel, (i - 1) / i, presence_curve=lambda p: 1.0)
        n, k = len(u.pos), len(child.parents)
        pos, role = np.zeros((n + 1, k, 3)), np.full((n + 1, k), ABSENT, np.int8)
        origin, appendage = np.full((n + 1, k), -1, np.int64), np.zeros(k, bool)
        for j in range(k):
            if child.role_a[j] == MEMBER:
                s0, s1 = child.src_a[j]
                f = child.frac_a[j]
                pos[:n, j] = (1 - f) * u.pos[:, s0] + f * u.pos[:, s1]
                role[:n, j] = u.role[:, s1]                        # s1 is the deeper end of the segment
                if s0 == s1 and f == 0.0:
                    origin[:n, j] = u.origin[:, s0]
                appendage[j] |= u.appendage[s1]
            elif child.role_a[j] == CARRIER:
                par = child.parents[j]
                pos[:n, j] = pos[:n, par]
                role[:n, j] = np.where(role[:n, par] == ABSENT, ABSENT, CARRIER)
            if child.role_b[j] != ABSENT:
                s0, s1 = child.src_b[j]
                f = child.frac_b[j]
                pos[n, j] = (1 - f) * skel.joints[s0] + f * skel.joints[s1]
                if child.role_b[j] == MEMBER:
                    appendage[j] |= skel.appendage[s1]
            role[n, j], origin[n, j] = child.role_b[j], child.origin_b[j]
        u = Union(child.parents, child.joints, appendage, pos, role, origin, child.region)
    return u


def _head_of(u: Union) -> tuple:
    """(chains of the union, the head chain as parts_of takes it)."""
    skel = Skeleton(u.reference, u.parents, u.appendage, u.region)
    chains = split_chains(u.parents)
    feats = chain_features(skel, chains)
    head = head_chain(skel, chains, feats)
    # Ears, horns or a jaw often rise above the head joint: a leaf whose siblings include another leaf off the ground
    # belongs to the head, which is then the chain they hang from
    kids = [[k for k, ch in enumerate(chains) if ch.parent == c] for c in range(len(chains))]
    siblings = [k for k in kids[chains[head].parent] if k != head] if chains[head].parent >= 0 else []
    if not kids[head] and any(not kids[k] and not feats[k]["ground"] for k in siblings):
        head = chains[head].parent
    return chains, head


def head_joints(u: Union) -> np.ndarray:
    """(K,) bool: the head chain of the union (as parts_of takes it) and every joint hanging below it."""
    chains, head = _head_of(u)
    children = _children(u.parents)
    out = np.zeros(len(u.parents), bool)
    stack = [int(chains[head].nodes[0])]
    while stack:
        j = stack.pop()
        out[j] = True
        stack.extend(children[j])
    return out


def parts_of(u: Union) -> tuple:
    """
    Part id of each joint, and each part's mirror part (itself if none). The body is the path of chains from the root to
    the head (data.axl.chimera.head_chain: the named head, else the end, off the ground and not an appendage, with the
    largest x + y); the head part is everything hanging from the path's last chain; every other subtree hanging from the
    path is a part of its own.
    """
    chains, head = _head_of(u)
    path, c = [], head
    while c >= 0:
        path.append(c)
        c = chains[c].parent
    path = set(path)
    children = _children(u.parents)
    part = np.full(len(u.parents), -1, np.int64)
    for c in path:
        part[chains[c].nodes] = 0
    tops = [k for k, ch in enumerate(chains) if k not in path and ch.parent in path]
    groups = [[k for k in tops if chains[k].parent == head]] + [[k] for k in tops if chains[k].parent != head]
    groups = [g for g in groups if g]
    for pid, group in enumerate(groups, start=1):
        stack = [int(chains[k].nodes[0]) for k in group]
        while stack:
            j = stack.pop()
            part[j] = pid
            stack.extend(children[j])
    # Mirror parts: the main chain of each (its first chain, appendage joints left out so one-sided toes do not count)
    # reflected through the plane halfway between the two attach joints, which need not be the z = 0 plane
    mirror = list(range(len(groups) + 1))
    attach, centre = [None], [None]
    for g in groups:
        top = chains[g[0]]
        main = [j for j in top.nodes if not u.appendage[j]] or list(top.nodes)
        attach.append(int(u.parents[top.nodes[0]]) if len(g) == 1 else None)
        centre.append(u.reference[main].mean(0))
    for x in range(1, len(groups) + 1):
        for y in range(x + 1, len(groups) + 1):
            if mirror[x] != x or mirror[y] != y or attach[x] is None or attach[y] is None:
                continue
            ax, ay = u.reference[attach[x]], u.reference[attach[y]]
            if np.linalg.norm(ax[:2] - ay[:2]) >= MIRROR_EPS:
                continue
            mid = (ax[2] + ay[2]) / 2
            flipped = np.array([centre[x][0], centre[x][1], 2 * mid - centre[x][2]])
            if (centre[x][2] - mid) * (centre[y][2] - mid) < 0 and min(abs(centre[x][2] - mid), abs(centre[y][2] - mid)) > \
                    SIDE_EPS and np.linalg.norm(flipped - centre[y]) < MIRROR_EPS:
                mirror[x], mirror[y] = y, x
    return part, mirror


def part_weights(w: np.ndarray, num_parts: int, mirror: list, seed: int, dose: float) -> np.ndarray:
    """(num_parts, N) weights: w_i exp(dose eps_i) renormalised, eps fixed by the seed, shared by mirror parts."""
    w = np.asarray(w, np.float64)
    eps = np.random.default_rng(seed).standard_normal((num_parts, len(w)))
    for p in range(num_parts):
        if mirror[p] < p:
            eps[p] = eps[mirror[p]]
    out = w[None] * np.exp(dose * eps)
    return out / out.sum(1, keepdims=True)


@dataclass
class ChildN:
    joints: np.ndarray            # (K, 3)
    parents: np.ndarray           # (K,)
    presence: np.ndarray          # (K,) float32
    origin: np.ndarray            # (N, K)
    parent_presence: list         # presence of each joint of each parent in the child
    part: np.ndarray              # (K,)
    weights: np.ndarray           # (num_parts, N)


def fuse_n(parents: list, w, seed: int = 0, dose: float = DOSE, presence_curve=lambda p: p, union: Union = None,
           relative_size: bool = True) -> ChildN:
    """
    Child of N parents. Each joint k moves from its parent joint by s_k sum_i w'_i (pos_i[k] - pos_i[parent]) over the
    parents taking part in it (members and carriers), w' being the weights of its part for this draw, p_k their sum (the
    presence) and s_k = presence_curve(p_k) / p_k: one rule blends shared parts, shrinks the parts of some parents only,
    and hangs each part on the child's body whatever its own draw. With relative_size (the default), a part's presence is taken against
    the largest weight of its draw (capped at 1): the heaviest parent's parts stay whole, the others keep their size
    relative to it, so that the child does not shrink as parents are added.
    """
    w = np.asarray(w, np.float64)
    if w.sum() <= 0:
        raise ValueError("chimera weights must not all be zero")
    w = w / w.sum()
    u = union_skeleton(parents) if union is None else union
    part, mirror = parts_of(u)
    weights = part_weights(w, len(mirror), mirror, seed, dose)
    active = u.role != ABSENT
    k_count = len(u.parents)
    joints, presence = np.zeros((k_count, 3)), np.zeros(k_count, np.float32)
    for k in range(k_count):                       # fuse adds a joint after its parent
        wk = weights[part[k]] * active[:, k]
        p = float(wk.sum())
        size = min(1.0, p / weights[part[k]].max()) if relative_size else p
        par = u.parents[k]
        presence[k] = presence_curve(size) if p > 0 else 0.0
        if par < 0:
            joints[k] = wk @ u.pos[:, k] / p if p > 0 else u.pos[:, k].mean(0)
        elif p > 0:
            joints[k] = joints[par] + presence_curve(size) / p * (wk @ (u.pos[:, k] - u.pos[:, par]))
        else:
            joints[k] = joints[par]
    parent_presence = []
    for i, skel in enumerate(parents):
        pp = np.zeros(len(skel.parents), np.float32)
        here = u.origin[i] >= 0
        pp[u.origin[i][here]] = presence[here]
        parent_presence.append(pp)
    return ChildN(joints, u.parents.copy(), presence, u.origin.copy(), parent_presence, part, weights)

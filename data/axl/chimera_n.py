"""
Chimeras of N parents (docs/superpowers/specs/2026-11-03-chimeres-n-parents-design.md): a common skeleton is built by
fusing the parents one after the other in the order of the list (data/axl/chimera.py), each joint keeping, for every
parent, its position in that parent and how the parent takes part in it (member, carrier or absent). The topology thus
depends only on the ordered list of parents, never on the weights. Pure numpy and scipy.
"""
from dataclasses import dataclass

import numpy as np

from data.axl.chimera import ABSENT, CARRIER, MEMBER, Skeleton, fuse


@dataclass
class Union:
    parents: np.ndarray       # (K,)
    reference: np.ndarray     # (K, 3) equal weights, nothing shrunk: what the next parent is matched against
    appendage: np.ndarray     # (K,) bool
    pos: np.ndarray           # (N, K, 3) position of each joint in each parent
    role: np.ndarray          # (N, K) int8 ABSENT / MEMBER / CARRIER
    origin: np.ndarray        # (N, K) joint of the parent standing exactly here, or -1


def union_skeleton(parents: list) -> Union:
    first = parents[0]
    k = len(first.parents)
    u = Union(first.parents.copy(), first.joints.astype(np.float64), first.appendage.copy(),
              first.joints[None].astype(np.float64), np.full((1, k), MEMBER, np.int8), np.arange(k)[None])
    for i, skel in enumerate(parents[1:], start=2):
        child = fuse(Skeleton(u.reference, u.parents, u.appendage), skel, (i - 1) / i, presence_curve=lambda p: 1.0)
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
        u = Union(child.parents, child.joints, appendage, pos, role, origin)
    return u

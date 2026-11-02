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
MAX_SKIP = 2          # trunk chains a match may reach through, below a matched pair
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


def _frontier(kids: list, feats: list, i: int, used: set) -> list:
    """Chains a match below chain i may take: its child chains, and below them through trunk chains (not on the ground,
    not appendages) down to MAX_SKIP levels, so that a spine cut in more chains in one parent still meets the other."""
    out, queue = [], [(k, 0) for k in kids[i]]
    while queue:
        c, depth = queue.pop(0)
        if c in used:
            continue
        out.append(c)
        if depth < MAX_SKIP and kids[c] and not feats[c]["ground"] and not feats[c]["appendage"]:
            queue.extend((k, depth + 1) for k in kids[c])
    return out


def match_chains(a: Skeleton, ca: list, b: Skeleton, cb: list, unmatched_cost: float = UNMATCHED_COST) -> dict:
    """
    Chain index of A -> chain index of B. The roots match; below each matched pair, the chains of both frontiers are
    assigned by the Hungarian algorithm with an unmatched option. An unmatched chain with no matched descendant takes
    its whole subtree with it; one with a matched descendant stays in the child as a virtual chain (see fuse).
    """
    fa, fb = chain_features(a, ca), chain_features(b, cb)
    kids_a = [[k for k, c in enumerate(ca) if c.parent == i] for i in range(len(ca))]
    kids_b = [[k for k, c in enumerate(cb) if c.parent == j] for j in range(len(cb))]
    matched, queue = {0: 0}, [(0, 0)]
    used_a, used_b = {0}, {0}
    while queue:
        i, j = queue.pop(0)
        ra, rb = _frontier(kids_a, fa, i, used_a), _frontier(kids_b, fb, j, used_b)
        n, m = len(ra), len(rb)
        if n == 0 or m == 0:
            continue
        cost = np.zeros((n + m, n + m))
        # Only one parent may reach a chain through skipped trunk chains: one tree cannot hold both parents' paths
        cost[:n, :m] = [[BIG if ca[x].parent != i and cb[y].parent != j else _cost(fa[x], fb[y]) for y in rb] for x in ra]
        cost[:n, m:] = BIG
        cost[n:, :m] = BIG
        # Leaving a chain unmatched costs unmatched_cost, except a deep frontier chain: it will meet the chains below its
        # own parent chain later, so leaving it here is free (otherwise crossed pairs between levels win)
        cost[np.arange(n), m + np.arange(n)] = [unmatched_cost if ca[x].parent == i else 0.0 for x in ra]
        cost[n + np.arange(m), np.arange(m)] = [unmatched_cost if cb[y].parent == j else 0.0 for y in rb]
        rows, cols = linear_sum_assignment(cost)
        # A frontier holds trunk chains with their own descendants: keep, cheapest first, only the pairs whose
        # ancestor relations agree with the pairs already kept, so no limb is matched across levels the wrong way
        pairs = [(cost[r, c], ra[r], rb[c]) for r, c in zip(rows, cols) if r < n and c < m and cost[r, c] < BIG]
        kept = []
        for _, x, y in sorted(pairs):
            if all(_above(ca, x, x2) == _above(cb, y, y2) and _above(ca, x2, x) == _above(cb, y2, y) for x2, y2 in kept):
                kept.append((x, y))
        for x, y in kept:
            matched[x] = y
            used_a.add(x); used_b.add(y)
            queue.append((x, y))
    return matched


def _above(chains: list, x: int, y: int) -> bool:
    """Whether chain x is an ancestor of chain y."""
    p = chains[y].parent
    while p >= 0:
        if p == x:
            return True
        p = chains[p].parent
    return False


def _virtual(chains: list, matched: set) -> set:
    """Unmatched chains with a matched descendant chain: they carry it, so they stay present."""
    out = set()
    for k in matched:
        p = chains[k].parent
        while p >= 0 and p not in matched:
            out.add(p)
            p = chains[p].parent
    return out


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
    role_a: np.ndarray        # (K,) int8 ABSENT / MEMBER / CARRIER: how A takes part in each joint
    role_b: np.ndarray
    src_a: np.ndarray         # (K, 2) joints of A whose blend (1 - frac_a, frac_a) is the joint's position in A, -1 if absent
    src_b: np.ndarray
    frac_a: np.ndarray        # (K,)
    frac_b: np.ndarray


ABSENT, MEMBER, CARRIER = 0, 1, 2   # a carrier passes through a virtual chain of the other parent, collapsed on its attach
MERGE_EPS = 1e-3      # arc parameters of A and B closer than this make one joint of the child


def arc_params(points: np.ndarray) -> np.ndarray:
    """Normalised cumulative arc length of a polyline, in [0, 1]; evenly spread when the polyline has no length."""
    if len(points) < 2:
        return np.zeros(len(points))
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return cum / cum[-1] if cum[-1] > 1e-12 else np.linspace(0.0, 1.0, len(points))


def _at_index(params: np.ndarray, t: float) -> tuple:
    """(k0, k1, f): the point at parameter t is (1 - f) line[k0] + f line[k1]."""
    if len(params) == 1:
        return 0, 0, 0.0
    k = int(np.clip(np.searchsorted(params, t, side="right") - 1, 0, len(params) - 2))
    seg = params[k + 1] - params[k]
    if t <= params[k] or seg <= 1e-12:
        return k, k, 0.0
    if t >= params[k + 1]:
        return k + 1, k + 1, 0.0
    return k, k + 1, float((t - params[k]) / seg)


def _at(line: np.ndarray, params: np.ndarray, t: float) -> np.ndarray:
    k0, k1, f = _at_index(params, t)
    return line[k0] if f == 0.0 else line[k0] + f * (line[k1] - line[k0])


def _line(skel: Skeleton, c: Chain) -> tuple:
    """Polyline of a chain (attach joint first unless root), its joints, and the arc parameters of the polyline and of
    its nodes."""
    if c.attach < 0:
        ids = np.asarray(c.nodes)
        line = skel.joints[ids]
        # A one-joint root chain ends where it starts: its joint is the chain's end, which the child chains hang from
        t = arc_params(line) if len(line) > 1 else np.ones(1)
        return line, ids, t, t
    ids = np.concatenate([[c.attach], c.nodes])
    line = skel.joints[ids]
    t = arc_params(line)
    return line, ids, t, t[1:]


def _union(ta: np.ndarray, tb: np.ndarray) -> list:
    """
    (parameter on A's chain, on B's, joint index in the A chain or -1, in the B chain or -1), sorted. A B parameter close
    to a free A one merges with it, each parent keeping its own parameter so its joint stays exact at its end.
    """
    entries = [[t, t, k, -1] for k, t in enumerate(ta)]
    for k, t in enumerate(tb):
        free = [e for e in entries if e[3] < 0 and e[2] >= 0 and abs(e[0] - t) < MERGE_EPS]
        if free:
            e = min(free, key=lambda e: abs(e[0] - t))
            e[1], e[3] = t, k
        else:
            entries.append([t, t, -1, k])
    return sorted(entries, key=lambda e: (e[0], e[2] < 0))


def fuse(a: Skeleton, b: Skeleton, w: float, presence_curve=lambda p: p, relative_size: bool = True) -> Child:
    """
    Child skeleton for weight w of A (1 - w of B). Matched chains: union of both parents' arc parameters, positions
    lerped. Virtual chains (unmatched, carrying a matched descendant): present, their other side collapsed on their
    attach, as CharacterMixer's virtual bones. Unmatched chains with their subtrees: shrunk towards their attach as in
    training (attach + p (joint - attach)), with presence p = presence_curve(weight of their parent), the weight taken
    against the larger of the two (relative_size, the default: the dominant parent's parts stay whole). The topology
    depends only on A and B.
    """
    ca, cb = split_chains(a.parents), split_chains(b.parents)
    matched = match_chains(a, ca, b, cb)
    virtual_a, virtual_b = _virtual(ca, set(matched)), _virtual(cb, set(matched.values()))
    chain_b = np.zeros(len(b.parents), np.int64)
    for k, c in enumerate(cb):
        chain_b[c.nodes] = k
    pos_a, pos_b, parents, presence, origin_a, origin_b, from_a, from_b = [], [], [], [], [], [], [], []
    role_a, role_b, src_a, src_b = [], [], [], []
    a2c, b2c = {}, {}

    def add(xa, xb, parent, p, oa, ob, ra, rb, sa, sb):
        pos_a.append(np.asarray(xa, np.float64)); pos_b.append(np.asarray(xb, np.float64)); parents.append(parent)
        presence.append(p); origin_a.append(oa); origin_b.append(ob); from_a.append(False); from_b.append(False)
        role_a.append(ra); role_b.append(rb); src_a.append(sa); src_b.append(sb)
        return len(parents) - 1

    def source(ids, params, t):
        k0, k1, f = _at_index(params, t)
        return int(ids[k0]), int(ids[k1]), f

    def ready(kind, k):
        if kind == "m":
            return ca[k].attach < 0 or (ca[k].attach in a2c and cb[matched[k]].attach in b2c)
        return ca[k].attach in a2c if kind == "va" else cb[k].attach in b2c

    # A chain is built once the joint it hangs from is in the child, in each parent it comes from
    pending = [("m", i) for i in sorted(matched)] + [("va", k) for k in sorted(virtual_a)] + \
              [("vb", k) for k in sorted(virtual_b)]
    while pending:
        item = next((it for it in pending if ready(*it)), None)
        if item is None:
            raise RuntimeError("chimera fusion: a chain hangs from no joint of the child")
        pending.remove(item)
        kind, k = item
        if kind == "m":
            c, d = ca[k], cb[matched[k]]
            line_a, ids_a, ta, na = _line(a, c)
            line_b, ids_b, tb, nb = _line(b, d)
            # Hang from the attach on a virtual chain if there is one: the virtual chain is the parent's real path to
            # the limb, and it collapses on the other parent's attach at the other end
            parent = -1 if c.attach < 0 else b2c[d.attach] if chain_b[d.attach] in virtual_b else a2c[c.attach]
            for t_a, t_b, ka, kb in _union(na, nb):
                ja, jb = (int(c.nodes[ka]) if ka >= 0 else -1), (int(d.nodes[kb]) if kb >= 0 else -1)
                parent = add(_at(line_a, ta, t_a), _at(line_b, tb, t_b), parent, 1.0, ja, jb, MEMBER, MEMBER,
                             source(ids_a, ta, t_a), source(ids_b, tb, t_b))
                if ja >= 0:
                    a2c[ja] = parent
                if jb >= 0:
                    b2c[jb] = parent
        elif kind == "va":
            parent = a2c[ca[k].attach]
            other = pos_b[parent]
            for j in ca[k].nodes:
                parent = a2c[int(j)] = add(a.joints[j], other, parent, 1.0, int(j), -1, MEMBER, CARRIER,
                                           (int(j), int(j), 0.0), src_b[parent])
        else:
            parent = b2c[cb[k].attach]
            other = pos_a[parent]
            for j in cb[k].nodes:
                parent = b2c[int(j)] = add(other, b.joints[j], parent, 1.0, -1, int(j), CARRIER, MEMBER,
                                           src_a[parent], (int(j), int(j), 0.0))
    joints = [w * xa + (1 - w) * xb for xa, xb in zip(pos_a, pos_b)]

    def grow(x, parent, p, oa, ob, fa, fb):
        joints.append(x); parents.append(parent); presence.append(p)
        origin_a.append(oa); origin_b.append(ob); from_a.append(fa); from_b.append(fb)
        own, none = (oa if fa else ob, oa if fa else ob, 0.0), (-1, -1, 0.0)
        role_a.append(MEMBER if fa else ABSENT); role_b.append(MEMBER if fb else ABSENT)
        src_a.append(own if fa else none); src_b.append(own if fb else none)
        return len(joints) - 1

    presence_a, presence_b = np.ones(len(a.parents), np.float32), np.ones(len(b.parents), np.float32)
    for skel, chains, own, to_child, weight, side in ((a, ca, set(matched) | virtual_a, a2c, w, "a"),
                                                      (b, cb, set(matched.values()) | virtual_b, b2c, 1 - w, "b")):
        p = float(presence_curve(min(1.0, weight / max(w, 1 - w)) if relative_size else weight))
        children = _children(skel.parents)
        for k, c in enumerate(chains):
            if k in own or c.parent not in own:          # only the top chain of each unmatched subtree
                continue
            anchor = joints[to_child[c.attach]]
            stack = [int(c.nodes[0])]
            while stack:
                j = stack.pop(0)
                x = anchor + p * (skel.joints[j] - skel.joints[c.attach])
                to_child[j] = grow(x, to_child[int(skel.parents[j])], p, j if side == "a" else -1,
                                  j if side == "b" else -1, side == "a", side == "b")
                (presence_a if side == "a" else presence_b)[j] = p
                stack.extend(children[j])
    return Child(np.array(joints), np.array(parents, np.int64), np.array(presence, np.float32),
                 np.array(origin_a, np.int64), np.array(origin_b, np.int64), presence_a, presence_b, matched,
                 np.array(from_a), np.array(from_b), np.array(role_a, np.int8), np.array(role_b, np.int8),
                 np.array([s[:2] for s in src_a], np.int64).reshape(-1, 2),
                 np.array([s[:2] for s in src_b], np.int64).reshape(-1, 2),
                 np.array([s[2] for s in src_a], np.float64), np.array([s[2] for s in src_b], np.float64))

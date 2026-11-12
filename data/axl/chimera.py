"""
Skeleton fusion for chimeras (docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md): two extended rigs of any
topology are cut into chains, the chains are matched hierarchically (Hungarian assignment with an unmatched option and
structural rules), and a child skeleton is built whose topology does not depend on the weight. Pure numpy and scipy, so
it can be ported to the browser.
"""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from data.axl.regions import FRONT, HEAD, HIND, LIMB, TRUNK, UNKNOWN

GROUND_FRAC = 0.1     # a chain whose end is this close (share of the height) to the lowest joint touches the ground
UNMATCHED_COST = 0.6  # cost of leaving a chain unmatched, against start + end + length distances in unit-sphere units
DESC_RATIO = 3        # two chains whose subtrees differ more than this (plus 2 joints) never match
SIDE_EPS = 0.05       # chains farther than this from the mid-plane have a side, and never match the other side
MAX_SKIP = 2          # trunk chains a match may reach through, below a matched pair
BIG = 1e6
# Region-first matching ("reports/État de l'art appariement des squelettes.md", option B): the body paths (root to head)
# are always paired, then the limbs hanging from them, whole, then the chains inside each pair of limbs
LIMB_UNMATCHED = 1.0  # cost of leaving a limb unmatched, against the limb cost below
REGION_BONUS = 1.5    # both rigs name the same region for the two limbs (arms and front legs pair despite their pose)
FRONT_HIND = 0.5      # one rig names a front limb, the other a hind one
PATH_CARRY = 0.5      # pairing a body path chain that carries limbs with one that carries none
UPRIGHT = 0.5         # a body whose axis has less than this share horizontal stands upright: its feet are not ranked
RANK_SPREAD = 0.1     # ground limbs whose feet spread less than this along the body are not ranked (_rank_feet)
PATH_REGION = 0.25    # both body path chains carry limbs of a same named region
GUESS_WEIGHT = 1.5    # the region term of guessed regions, against the one of names
GUESS_CLASH = 1.0     # pairing limbs whose guessed regions clash (a tail with a leg), when the names do not tell


@dataclass
class Skeleton:
    joints: np.ndarray        # (J, 3)
    parents: np.ndarray       # (J,), root -1
    appendage: np.ndarray     # (J,) bool, appendage bones of the annex
    region: Optional[np.ndarray] = None   # (J,) int8 data.axl.regions code of each joint, None when nothing is named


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


def split_chains(parents: np.ndarray, cuts=()) -> list:
    """Chains cut at the joints with 0 or several children, and after the joints in cuts; root chain first, then
    breadth first."""
    children = _children(parents)
    root = int(np.where(parents == -1)[0][0])
    chains, queue = [], [(root, -1)]
    while queue:
        start, parent_chain = queue.pop(0)
        nodes = [start]
        while len(children[nodes[-1]]) == 1 and nodes[-1] not in cuts:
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
    """Geometric description of each chain: start (attach), end, length, side (mean z from the root's plane: rigs are not
    all centred on z = 0), descendants, ground, appendage."""
    children = _children(skel.parents)
    y_min, y_max = skel.joints[:, 1].min(), skel.joints[:, 1].max()
    mid = skel.joints[skel.parents < 0, 2].mean()
    feats = []
    for c in chains:
        line = skel.joints[c.nodes] if c.attach < 0 else np.concatenate([skel.joints[[c.attach]], skel.joints[c.nodes]])
        end = skel.joints[c.nodes[-1]]
        feats.append({"start": line[0], "end": end, "length": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()),
                      "side": float(skel.joints[c.nodes, 2].mean() - mid),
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


def _depths(parents: np.ndarray) -> np.ndarray:
    depth = np.zeros(len(parents), np.int64)
    for j in range(len(parents)):
        k = j
        while parents[k] >= 0:
            k, depth[j] = parents[k], depth[j] + 1
    return depth


def head_chain(skel: Skeleton, chains: list, feats: list = None, learned: bool = True) -> int:
    """
    Chain of the head: the one holding the shallowest joint the rig names like a head, else the best scoring chain of
    the head scorer trained on the named rigs (data.axl.region_model) among those not made only of appendage bones, else, without its weights, the chain whose end,
    off the ground, not an appendage and central if any is (a raised limb has a side), has the largest x + y (creatures
    face +x, y up; learned False skips the scorer); the root chain if there is none.
    """
    if skel.region is not None and (skel.region == HEAD).any():
        named = np.where(skel.region == HEAD)[0]
        joint = int(named[np.argmin(_depths(skel.parents)[named])])
        return next(k for k, c in enumerate(chains) if joint in c.nodes)
    from data.axl.region_model import scores
    picked = scores(skel, chains) if learned else None
    if picked is not None:
        own = np.array([not skel.appendage[c.nodes].all() for c in chains])
        picked = np.where(own, picked, -np.inf) if own.any() else picked     # a head holds bones of the rig's own
        return int(np.argmax(picked))
    feats = chain_features(skel, chains) if feats is None else feats
    candidates = [k for k, f in enumerate(feats) if not f["ground"] and not f["appendage"]]
    candidates = [k for k in candidates if abs(feats[k]["side"]) <= SIDE_EPS] or candidates
    return max(candidates, key=lambda k: feats[k]["end"][0] + feats[k]["end"][1]) if candidates else 0


def reroot(skel: Skeleton, root: int) -> Skeleton:
    """The same bones hung from another root joint: the parent links on the way from the new root to the old one turn."""
    parents = skel.parents.copy()
    prev, k = -1, int(root)
    while k >= 0:
        up = int(skel.parents[k])
        parents[k] = prev
        prev, k = k, up
    return replace(skel, parents=parents)


def body_rooted(skel: Skeleton) -> Skeleton:
    """
    A rig rooted at its named head (some rigs hang everything from the head or the mouth) has a body path of one chain,
    and a fusion pairs roots: the other parent's head would stay apart. Such a rig is rerooted at the body joint farthest
    from its head, along the bones, among the central branching joints (where hind legs or fins hang), else the
    central ones. Other rigs are returned as they are.
    """
    if skel.region is None or not (skel.region == HEAD).any():
        return skel
    chains = split_chains(skel.parents)
    named = np.where(skel.region == HEAD)[0]
    head = int(named[np.argmin(_depths(skel.parents)[named])])
    if len(chains) < 2 or head not in chains[0].nodes:
        return skel
    links = [[] for _ in skel.parents]
    for k, q in enumerate(skel.parents):
        if q >= 0:
            d = float(np.linalg.norm(skel.joints[k] - skel.joints[q]))
            links[k].append((int(q), d)); links[int(q)].append((k, d))
    dist = np.full(len(skel.parents), np.inf)
    dist[head], stack = 0.0, [head]
    while stack:
        k = stack.pop()
        for q, d in links[k]:
            if dist[q] == np.inf:
                dist[q] = dist[k] + d
                stack.append(q)
    central = (np.abs(skel.joints[:, 2] - skel.joints[head, 2]) <= SIDE_EPS) & ~skel.appendage
    branching = central & (np.array([len(x) for x in links]) >= 3)
    pool = np.where(branching)[0] if branching.any() else np.where(central)[0]
    if not len(pool):
        return skel
    root = int(pool[np.argmax(dist[pool])])
    return skel if root == head else reroot(skel, root)


def _head_joint(skel: Skeleton, chains: list, feats: list = None) -> int:
    """The shallowest joint the rig names like a head, else the first joint of the head chain."""
    if skel.region is not None and (skel.region == HEAD).any():
        named = np.where(skel.region == HEAD)[0]
        return int(named[np.argmin(_depths(skel.parents)[named])])
    return int(chains[head_chain(skel, chains, feats)].nodes[0])


def cut_paths(a: Skeleton, ca: list, b: Skeleton, cb: list) -> tuple:
    """
    (ca, cb) with a body path of one chain cut where the other parent's path splits: align_paths pairs chains, and a
    single chain from the rear to the head (a worm, a rig drawn as one line) could only pair with the other's root chain,
    leaving the other's head apart. Each chain end of the other path but the head's is mapped to the nearest joint along
    the body (attach_positions) among the joints above the head joint, and the chain is cut after it (a shock graph's
    merge edit undone, CharacterMixer's 1-n pair). Other paths are returned as they are.
    """
    out = [ca, cb]
    for side, (x, cx, y, cy) in enumerate(((a, ca, b, cb), (b, cb, a, ca))):
        path_x, path_y = body_path(cx, head_chain(x, cx)), body_path(cy, head_chain(y, cy))
        if len(path_x) != 1 or len(path_y) < 2:
            continue
        nodes = [int(j) for j in cx[path_x[0]].nodes]
        head = _head_joint(x, cx)
        candidates = nodes[:nodes.index(head)] if head in nodes else []
        if not candidates:
            continue
        at_x, at_y = attach_positions(x, cx), attach_positions(y, cy)
        at_c = at_x[candidates]
        cuts = {candidates[int(np.argmin(np.abs(at_c - at_y[cy[k].nodes[-1]])))] for k in path_y[:-1]}
        out[side] = split_chains(x.parents, cuts)
    return out[0], out[1]


def fusion_chains(a: Skeleton, b: Skeleton) -> tuple:
    """(a, ca, b, cb): both rigs rooted at their body (body_rooted) and cut into chains as the fusion pairs them
    (split_chains, cut_paths)."""
    a, b = body_rooted(a), body_rooted(b)
    ca, cb = cut_paths(a, split_chains(a.parents), b, split_chains(b.parents))
    return a, ca, b, cb


def body_path(chains: list, head: int) -> list:
    """Chains from the root chain down to the head chain."""
    path, c = [], head
    while c >= 0:
        path.append(c)
        c = chains[c].parent
    return path[::-1]


def align_paths(cost: np.ndarray) -> list:
    """
    (i, j) pairs of two body paths, from the (n, m) cost of pairing chain i of A with chain j of B: roots together,
    heads together, and every chain of the shorter path paired, in order, with a chain of the longer one, at the least
    total cost. The chains of the longer path left out stay as virtual chains: between two pairs only one parent skips
    chains, as the fusion needs (one tree cannot hold both parents' paths).
    """
    swap = cost.shape[0] > cost.shape[1]
    c = cost.T if swap else cost
    n, m = c.shape
    if n == 1:
        pairs = [(0, 0)]
    else:
        total = np.full((n, m), np.inf)
        back = np.zeros((n, m), np.int64)
        total[0, 0] = c[0, 0]
        for i in range(1, n):
            for j in range(i, m - (n - 1 - i)):
                k = int(np.argmin(total[i - 1, :j]))
                total[i, j], back[i, j] = total[i - 1, k] + c[i, j], k
        pairs, j = [], m - 1
        for i in range(n - 1, -1, -1):
            pairs.append((i, j))
            j = int(back[i, j])
        pairs = pairs[::-1]
    return [(j, i) for i, j in pairs] if swap else pairs


def _path_cost(skel_a: Skeleton, ca: list, path_a: list, at_a: np.ndarray, skel_b: Skeleton, cb: list, path_b: list,
               at_b: np.ndarray) -> np.ndarray:
    """
    Cost of pairing two body path chains: how far apart their ends lie along the body (attach_positions), plus
    PATH_CARRY when only one of them carries limbs (non-appendage chains off the path), less PATH_REGION when both
    carry limbs of a same named region: the spines that carry the wings meet, whatever the neck lengths.
    """
    def carried(skel, chains, path):
        on = set(path)
        out = []
        for c in path:
            limbs = [k for k, ch in enumerate(chains) if ch.parent == c and k not in on and not skel.appendage[ch.nodes].all()]
            named = set()
            if skel.region is not None:
                for k in limbs:
                    named |= {int(r) for r in skel.region[chains[k].nodes] if r not in (UNKNOWN, TRUNK)}
            out.append((bool(limbs), named))
        return out
    ends_a = at_a[[ca[c].nodes[-1] for c in path_a]]
    ends_b = at_b[[cb[c].nodes[-1] for c in path_b]]
    ka, kb = carried(skel_a, ca, path_a), carried(skel_b, cb, path_b)
    cost = np.abs(ends_a[:, None] - ends_b[None])
    cost += PATH_CARRY * np.array([[x[0] != y[0] for y in kb] for x in ka], float)
    cost -= PATH_REGION * np.array([[bool(x[1] & y[1]) for y in kb] for x in ka], float)
    return cost


def _subtree(children: list, root: int) -> list:
    out, stack = [], [root]
    while stack:
        j = stack.pop()
        out.append(j)
        stack.extend(children[j])
    return out


def limb_region(skel: Skeleton, chains: list, top: int) -> int:
    """Region a limb's names give: the most frequent among the joints of its top chain, else among all its joints
    (UNKNOWN and TRUNK aside). The top chain first, so a hind leg whose toes the rig names like fingers stays a leg."""
    if skel.region is None:
        return UNKNOWN
    for joints in (chains[top].nodes, _subtree(_children(skel.parents), int(chains[top].nodes[0]))):
        named = [int(r) for r in skel.region[joints] if r not in (UNKNOWN, TRUNK)]
        if named:
            return max(set(named), key=named.count)
    return UNKNOWN


def _limb_features(skel: Skeleton, chains: list, top: int, at: np.ndarray, axis: tuple) -> dict:
    """A limb is a chain hanging from the body with all it carries: where it hangs along the body (at, from
    attach_positions), where its farthest joint (its foot) stands along the body's horizontal direction (axis, from
    body_axis; None for an upright body), the direction of its joints seen from its attach, its reach, whether it
    touches the ground, its side, its named region."""
    c = chains[top]
    joints = _subtree(_children(skel.parents), int(c.nodes[0]))
    rel = skel.joints[joints] - skel.joints[c.attach]
    foot = joints[int(np.argmax(np.linalg.norm(rel, axis=1)))]
    mean = rel.mean(0)
    norm = np.linalg.norm(mean)
    y_min, y_max = skel.joints[:, 1].min(), skel.joints[:, 1].max()
    region = limb_region(skel, chains, top)
    rear, along = axis
    flat = along * np.array([1.0, 0.0, 1.0])
    level = float(flat @ flat) > 1e-12 and float(flat @ flat) >= (UPRIGHT * np.linalg.norm(along)) ** 2
    stand = float((skel.joints[foot] - rear) * np.array([1.0, 0.0, 1.0]) @ flat / (flat @ flat)) if level else None
    return {"s": float(at[c.attach]), "foot": stand, "rank": None, "direction": mean / norm if norm > 1e-9 else np.zeros(3),
            "reach": max(float(np.linalg.norm(rel, axis=1).max()), 1e-3),
            "ground": bool(skel.joints[joints, 1].min() < y_min + GROUND_FRAC * (y_max - y_min)),
            "side": float(skel.joints[joints, 2].mean() - skel.joints[skel.parents < 0, 2].mean()),
            "appendage": bool(skel.appendage[c.nodes].all()),
            "region": region}


def _limb_cost(fa: dict, fb: dict) -> float:
    """CharacterMixer's ingredients on whole limbs (where they hang along the body, their direction from the attach,
    their reach), plus the ground and the named regions; sides and appendages never cross, nor clashing regions, nor,
    when the names do not tell, a central limb (a tail, a jaw) with one clearly on a side (a leg, a wing). When the names
    do not tell and both limbs have guessed regions (_limb_guesses), the region term is its expectation under them."""
    if fa["appendage"] != fb["appendage"] or \
            (abs(fa["side"]) > SIDE_EPS and abs(fb["side"]) > SIDE_EPS and fa["side"] * fb["side"] < 0):
        return BIG
    region = 0.0
    ra, rb = fa["region"], fb["region"]
    if ra == UNKNOWN or rb == UNKNOWN:
        sides = sorted((abs(fa["side"]), abs(fb["side"])))
        if sides[0] <= SIDE_EPS and sides[1] > 2 * SIDE_EPS:
            return BIG
        ga, gb = fa.get("guess"), fb.get("guess")
        if ga is not None and gb is not None:
            region = GUESS_WEIGHT * float(ga @ _region_table() @ gb)
    else:
        if ra == rb:
            region = -REGION_BONUS
        elif {ra, rb} <= {FRONT, HIND, LIMB}:
            region = 0.0 if LIMB in (ra, rb) else FRONT_HIND
        else:
            return BIG
    along = abs(fa["s"] - fb["s"])
    if fa["rank"] is not None and fb["rank"] is not None:
        along = min(along, abs(fa["rank"] - fb["rank"]))
    cost = (2 * along + (1 - float(fa["direction"] @ fb["direction"]))
            + 0.5 * abs(np.log(fa["reach"] / fb["reach"])) + float(fa["ground"] != fb["ground"]) + region)
    return cost


def _region_table() -> np.ndarray:
    """Region term of _limb_cost between the classes of data.axl.limb_model, a clash costing GUESS_CLASH."""
    from data.axl.limb_model import CLASSES
    return np.array([[-REGION_BONUS if r == q else FRONT_HIND if {r, q} <= {FRONT, HIND} else GUESS_CLASH
                      for q in CLASSES] for r in CLASSES])


def _limb_guesses(skel: Skeleton, chains: list, tops: list) -> dict:
    """Top chain -> region probabilities (over data.axl.limb_model.CLASSES) of each limb: the learned guesses for a rig
    that names no bones, one-hot from the names for a named limb (half front, half hind for a LIMB), none otherwise."""
    from data.axl.limb_model import CLASSES, guesses
    if skel.region is None:
        p = guesses(skel, chains, tops)
        return {} if p is None else dict(zip(tops, p))
    eye = np.eye(len(CLASSES))
    out = {}
    for k in tops:
        r = limb_region(skel, chains, k)
        if r in CLASSES:
            out[k] = eye[CLASSES.index(r)]
        elif r == LIMB:
            out[k] = 0.5 * (eye[CLASSES.index(FRONT)] + eye[CLASSES.index(HIND)])
    return out


def _rank_feet(feats: list) -> None:
    """Set the rank of each ground limb's foot along the body among the rig's ground limbs, 0 the rearmost and 1 the
    foremost: legs hung from one point (an insect's thorax) are told apart by where their feet stand, and pair with the
    other's front or hind legs whatever the body proportions. Left None when the feet do not spread (RANK_SPREAD)."""
    legs = [f for f in feats if f["ground"] and not f["appendage"] and f["foot"] is not None]
    if len(legs) < 2:
        return
    lo, hi = min(f["foot"] for f in legs), max(f["foot"] for f in legs)
    if hi - lo < RANK_SPREAD:
        return
    for f in legs:
        f["rank"] = (f["foot"] - lo) / (hi - lo)


def _assign(cost: np.ndarray, unmatched_a: list, unmatched_b: list) -> list:
    """(row, column) pairs of the Hungarian assignment with an unmatched option for each row and each column."""
    n, m = cost.shape
    full = np.full((n + m, n + m), BIG)
    full[:n, :m] = cost
    full[np.arange(n), m + np.arange(n)] = unmatched_a
    full[n + np.arange(m), np.arange(m)] = unmatched_b
    full[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(full)
    return [(r, c) for r, c in zip(rows, cols) if r < n and c < m and full[r, c] < BIG]


def _meet(ca: list, cb: list, matched: dict, hang_a: dict = None, hang_b: dict = None):
    """
    Whether a limb hanging from body chain pa of A and one hanging from body chain pb of B can be paired: the joint the
    fusion hangs the pair from must lead, through joints of the other parent only, to each parent's own attach. So both
    chains are matched together, or one is unmatched (a virtual chain once the pair is made) and the nearest matched
    chain above it is the other's match. A virtual trunk branch hung from the ends of virtual chains of the other parent
    (hang_a: chain of A -> tuple of chains of B, hang_b the other way) stands in the child in its own place and once
    after each of them, so its limbs pair with those chains' too (a thorax's front legs with the other's front legs, its
    back legs with the other's hind legs).
    """
    inverse = {v: k for k, v in matched.items()}
    hang_a, hang_b = hang_a or {}, hang_b or {}

    def anchor(chains, k, own):
        while k not in own:
            k = chains[k].parent
        return k

    def hung(chains, k, own, hang):
        while k not in own:
            if k in hang:
                return hang[k]
            k = chains[k].parent
        return ()

    def meet(pa, pb):
        ha, hb = hung(ca, pa, matched, hang_a), hung(cb, pb, inverse, hang_b)
        if (pb in ha and not hb) or (pa in hb and not ha):
            return True
        if pa in matched and pb in inverse:
            return matched[pa] == pb
        if pa in matched:
            return matched[pa] == anchor(cb, pb, inverse)
        if pb in inverse:
            return matched[anchor(ca, pa, matched)] == pb
        return False
    return meet


def _trunk_branches(skel: Skeleton, chains: list, feats: list, body: set) -> list:
    """
    Chains off the body path that are trunk, not limbs: central, not appendages, carrying chains, and either carrying
    chains on both sides (an insect's thorax, a pelvis hung beside the spine) or named as trunk. Found outwards from the
    path, so a trunk branch of a trunk branch counts too.
    """
    kids = [[k for k, c in enumerate(chains) if c.parent == i] for i in range(len(chains))]
    found, frontier = [], [k for k, c in enumerate(chains) if c.parent in body and k not in body]
    while frontier:
        k = frontier.pop(0)
        f = feats[k]
        sides = [feats[q]["side"] for q in kids[k] if not feats[q]["appendage"]]
        bilateral = any(x > SIDE_EPS for x in sides) and any(x < -SIDE_EPS for x in sides)
        named = skel.region is not None and (skel.region[chains[k].nodes] == TRUNK).mean() > 0.5
        if kids[k] and not f["appendage"] and abs(f["side"]) <= SIDE_EPS and (bilateral or named):
            found.append(k)
            frontier.extend(kids[k])
    return found


def body_axis(skel: Skeleton, chains: list = None, feats: list = None) -> tuple:
    """(rear, axis): the rear is the joint of the body (path and trunk branches) farthest from the end of the head
    chain, the axis runs from it to that end."""
    chains = split_chains(skel.parents) if chains is None else chains
    feats = chain_features(skel, chains) if feats is None else feats
    path = body_path(chains, head_chain(skel, chains, feats))
    body = path + _trunk_branches(skel, chains, feats, set(path))
    head = skel.joints[chains[path[-1]].nodes[-1]]
    joints = np.concatenate([chains[c].nodes for c in body])
    rear = skel.joints[joints[np.argmax(np.linalg.norm(skel.joints[joints] - head, axis=1))]]
    return rear, head - rear


def attach_positions(skel: Skeleton, chains: list = None, feats: list = None) -> np.ndarray:
    """
    (J,) position of each joint along the body, in [0, 1]: its projection on the segment from the rear to the end of
    the head chain (body_axis). Unlike the arc length of the body path it does not depend on where the rig has its root
    (at the hips, the shoulders, mid-spine).
    """
    rear, axis = body_axis(skel, chains, feats)
    length = float(axis @ axis)
    if length < 1e-12:
        return np.zeros(len(skel.parents))
    return np.clip((skel.joints - rear) @ axis / length, 0.0, 1.0)


def match_chains(a: Skeleton, ca: list, b: Skeleton, cb: list, unmatched_cost: float = UNMATCHED_COST) -> dict:
    """Chain index of A -> chain index of B (match_skeletons without the hangs)."""
    return match_skeletons(a, ca, b, cb, unmatched_cost)[0]


def match_skeletons(a: Skeleton, ca: list, b: Skeleton, cb: list, unmatched_cost: float = UNMATCHED_COST) -> tuple:
    """
    (matched, hang_a, hang_b): chain index of A -> chain index of B, region first, and the trunk branches hung from a
    virtual chain of the other parent. 1. The body paths (root chain to head chain) are paired by align_paths on
    _path_cost, so a child has one head. 2. Trunk branches off the paths (_trunk_branches) are paired, then the limbs
    (chains hanging from the body, with their subtrees) are assigned whole by the Hungarian algorithm with an unmatched
    option, on _limb_cost, among the pairs whose attaches meet in the child (_meet). An unpaired trunk branch hanging from
    a matched chain may also hang from the ends of virtual path chains of the other parent below that chain's match (an
    insect's thorax after the other's chest), each kept when it lets cheaper limb pairs meet: the branch then stands once
    more per hang, each limb hanging from the copy it meets its partner at (_meet). 3. Below each pair of limbs, the
    chains of both frontiers are assigned on the chain cost with unmatched_cost. An unmatched chain with no matched
    descendant takes its whole subtree with it; one with a matched descendant stays in the child as a virtual chain.
    """
    fa, fb = chain_features(a, ca), chain_features(b, cb)
    path_a, path_b = body_path(ca, head_chain(a, ca, fa)), body_path(cb, head_chain(b, cb, fb))
    at_a, at_b = attach_positions(a, ca, fa), attach_positions(b, cb, fb)
    axis_a, axis_b = body_axis(a, ca, fa), body_axis(b, cb, fb)
    matched = {path_a[i]: path_b[j] for i, j in align_paths(_path_cost(a, ca, path_a, at_a, b, cb, path_b, at_b))}
    trunk_a, trunk_b = _trunk_branches(a, ca, fa, set(path_a)), _trunk_branches(b, cb, fb, set(path_b))
    body_a, body_b = set(path_a) | set(trunk_a), set(path_b) | set(trunk_b)

    def pair(tops_a, tops_b, hang_a=None, hang_b=None):
        """Hungarian assignment of whole limbs (or trunk branches) whose attaches meet in the child, and its total cost."""
        if not tops_a or not tops_b:
            return [], LIMB_UNMATCHED * (len(tops_a) + len(tops_b))
        la = [dict(_limb_features(a, ca, k, at_a, axis_a), guess=guess_a.get(k)) for k in tops_a]
        lb = [dict(_limb_features(b, cb, k, at_b, axis_b), guess=guess_b.get(k)) for k in tops_b]
        _rank_feet(la), _rank_feet(lb)
        meet = _meet(ca, cb, matched, hang_a, hang_b)
        cost = np.array([[_limb_cost(x, y) if meet(ca[ka].parent, cb[kb].parent) else BIG
                          for y, kb in zip(lb, tops_b)] for x, ka in zip(la, tops_a)])
        found = _assign(cost, [LIMB_UNMATCHED] * len(tops_a), [LIMB_UNMATCHED] * len(tops_b))
        total = sum(cost[r, c] for r, c in found) + LIMB_UNMATCHED * (len(tops_a) + len(tops_b) - 2 * len(found))
        return [(tops_a[r], tops_b[c]) for r, c in found], total

    # Trunk branches first (a pelvis with a pelvis), so that the limbs they carry hang from a matched chain
    guess_a, guess_b = {}, {}
    matched.update(pair(trunk_a, trunk_b)[0])
    tops_a = [k for k, c in enumerate(ca) if k not in body_a and c.parent in body_a]
    tops_b = [k for k, c in enumerate(cb) if k not in body_b and c.parent in body_b]
    guess_a, guess_b = _limb_guesses(a, ca, tops_a), _limb_guesses(b, cb, tops_b)
    hang_a, hang_b = {}, {}
    limbs, best = pair(tops_a, tops_b)
    inverse = {v: k for k, v in matched.items()}
    # Hanging an unpaired trunk branch after virtual path chains of the other parent, greedily, each hang kept when the
    # limbs pair cheaper with it
    for own_trunk, own_chains, other_path, other_chains, own_hang, to_other, other_own in (
            (trunk_a, ca, path_b, cb, hang_a, matched, inverse), (trunk_b, cb, path_a, ca, hang_b, inverse, matched)):
        for t in own_trunk:
            # Only a trunk branch carrying no trunk branch: the limbs a copy carries are its own children
            if t in to_other or own_chains[t].parent not in to_other or any(own_chains[q].parent == t for q in own_trunk):
                continue
            target = to_other[own_chains[t].parent]
            gap = [v for v in other_path if v not in other_own and _nearest_matched(other_chains, v, other_own) == target]
            chosen = ()
            while True:
                trials = []
                for v in gap:
                    if v not in chosen:
                        own_hang[t] = tuple(x for x in gap if x in chosen or x == v)
                        trials.append(pair(tops_a, tops_b, hang_a, hang_b) + (v,))
                own_hang.pop(t, None)
                found, total, v = min(trials, key=lambda x: x[1], default=(None, best, None))
                if total >= best - 1e-9:
                    break
                limbs, best = found, total
                chosen = tuple(x for x in gap if x in chosen or x == v)
            if chosen:
                own_hang[t] = chosen
    matched.update(limbs)
    kids_a = [[k for k, c in enumerate(ca) if c.parent == i] for i in range(len(ca))]
    kids_b = [[k for k, c in enumerate(cb) if c.parent == j] for j in range(len(cb))]
    used_a, used_b = set(matched), set(matched.values())
    queue = list(limbs)
    while queue:
        i, j = queue.pop(0)
        ra, rb = _frontier(kids_a, fa, i, used_a), _frontier(kids_b, fb, j, used_b)
        n, m = len(ra), len(rb)
        if n == 0 or m == 0:
            continue
        # Only one parent may reach a chain through skipped trunk chains: one tree cannot hold both parents' paths
        cost = np.array([[BIG if ca[x].parent != i and cb[y].parent != j else _cost(fa[x], fb[y]) for y in rb]
                         for x in ra])
        # Leaving a chain unmatched costs unmatched_cost, except a deep frontier chain: it will meet the chains below its
        # own parent chain later, so leaving it here is free (otherwise crossed pairs between levels win)
        pairs = _assign(cost, [unmatched_cost if ca[x].parent == i else 0.0 for x in ra],
                        [unmatched_cost if cb[y].parent == j else 0.0 for y in rb])
        # A frontier holds trunk chains with their own descendants: keep, cheapest first, only the pairs whose
        # ancestor relations agree with the pairs already kept, so no limb is matched across levels the wrong way
        kept = []
        for _, x, y in sorted((cost[r, c], ra[r], rb[c]) for r, c in pairs):
            if all(_above(ca, x, x2) == _above(cb, y, y2) and _above(ca, x2, x) == _above(cb, y2, y) for x2, y2 in kept):
                kept.append((x, y))
        for x, y in kept:
            matched[x] = y
            used_a.add(x); used_b.add(y)
            queue.append((x, y))
    return matched, hang_a, hang_b


def _nearest_matched(chains: list, k: int, own: dict) -> int:
    """Nearest chain at or above chain k that is matched in its parent."""
    while k not in own:
        k = chains[k].parent
    return k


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
    region: Optional[np.ndarray] = None   # (K,) int8 region of each joint, None when neither parent names any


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
    depends only on A and B. A rig rooted at its named head is first rerooted at its body (body_rooted): same bones; a
    body path of one chain is cut where the other's splits (cut_paths), so Child.matched refers to fusion_chains.
    """
    a, ca, b, cb = fusion_chains(a, b)
    matched, hang_a, hang_b = match_skeletons(a, ca, b, cb)
    virtual_a, virtual_b = _virtual(ca, set(matched)), _virtual(cb, set(matched.values()))
    # Copies of a virtual trunk branch hung from the ends of virtual chains of the other parent (match_skeletons): each
    # pair under it hangs from the copy its partner's chain asks for (hung_pair: (side, branch, hang chain)), the others
    # from the branch's own place. Only the copies some pair uses are built; the first one (its own place if used) is
    # the primary, which the branch's joints map to and its unpaired limbs hang from
    hang_a = {t: tuple(v for v in vs if v in virtual_b) for t, vs in hang_a.items() if t in virtual_a}
    hang_b = {t: tuple(v for v in vs if v in virtual_a) for t, vs in hang_b.items() if t in virtual_b}

    def copy_of(x, y):
        if ca[x].parent in hang_a and cb[y].parent in hang_a[ca[x].parent]:
            return "a", ca[x].parent, cb[y].parent
        if cb[y].parent in hang_b and ca[x].parent in hang_b[cb[y].parent]:
            return "b", cb[y].parent, ca[x].parent
        return None
    hung_pair = {x: copy_of(x, y) for x, y in matched.items()}

    def copies(t, side):
        used = {hung_pair[x][2] if hung_pair[x] and hung_pair[x][0] == side else None for x, y in matched.items()
                if (ca[x].parent if side == "a" else cb[y].parent) == t}
        return [None] * (None in used) + [v for v in (hang_a if side == "a" else hang_b)[t] if v in used]
    copies_a = {t: copies(t, "a") for t in hang_a}
    copies_b = {t: copies(t, "b") for t in hang_b}
    hang_a = {t: c for t, c in copies_a.items() if any(v is not None for v in c)}
    hang_b = {t: c for t, c in copies_b.items() if any(v is not None for v in c)}
    hung_end = {}                                  # (side, branch, hang chain) -> child joint ending that copy
    chain_a, chain_b = np.zeros(len(a.parents), np.int64), np.zeros(len(b.parents), np.int64)
    for k, c in enumerate(ca):
        chain_a[c.nodes] = k
    for k, c in enumerate(cb):
        chain_b[c.nodes] = k

    def under(chains, k, hang, virtual):
        while k in virtual:
            if k in hang:
                return True
            k = chains[k].parent
        return False
    pos_a, pos_b, parents, presence, origin_a, origin_b, from_a, from_b = [], [], [], [], [], [], [], []
    role_a, role_b, src_a, src_b, region = [], [], [], [], []
    a2c, b2c = {}, {}

    def region_of(oa, ob, ra, rb, sa, sb):
        """A parent's joint standing here (A first), else the member side's source joint nearest along its bone."""
        options = [(a, oa), (b, ob)] + [(skel, s[1] if s[2] >= 0.5 else s[0]) for skel, r, s in ((a, ra, sa), (b, rb, sb))
                                        if r == MEMBER]
        for skel, j in options:
            if skel.region is not None and j >= 0 and skel.region[j] != UNKNOWN:
                return int(skel.region[j])
        return UNKNOWN

    def add(xa, xb, parent, p, oa, ob, ra, rb, sa, sb):
        pos_a.append(np.asarray(xa, np.float64)); pos_b.append(np.asarray(xb, np.float64)); parents.append(parent)
        presence.append(p); origin_a.append(oa); origin_b.append(ob); from_a.append(False); from_b.append(False)
        role_a.append(ra); role_b.append(rb); src_a.append(sa); src_b.append(sb)
        region.append(region_of(oa, ob, ra, rb, sa, sb))
        return len(parents) - 1

    def source(ids, params, t):
        k0, k1, f = _at_index(params, t)
        return int(ids[k0]), int(ids[k1]), f

    def copy_root(side, v):
        """Child joint a copy hangs from: the end of the other parent's hang chain v, None while it is not built."""
        return b2c.get(int(cb[v].nodes[-1])) if side == "a" else a2c.get(int(ca[v].nodes[-1]))

    def ready(kind, k):
        if kind == "m":
            if ca[k].attach < 0:
                return True
            if hung_pair[k] is not None and hung_pair[k] not in hung_end:
                return False
            return ca[k].attach in a2c and cb[matched[k]].attach in b2c
        if kind in ("ha", "hb"):
            return copy_root(k[0], k[2]) is not None
        side = "a" if kind == "va" else "b"
        hang, own = (hang_a, copies_a) if side == "a" else (hang_b, copies_b)
        first = own[k][0] if k in hang else None
        if first is None:
            return ca[k].attach in a2c if side == "a" else cb[k].attach in b2c
        return copy_root(side, first) is not None

    # A chain is built once the joint it hangs from is in the child, in each parent it comes from. A hung branch is
    # built as its primary copy ("va", "vb") and once per other copy ("ha", "hb")
    pending = [("m", i) for i in sorted(matched)] + [("va", k) for k in sorted(virtual_a)] + \
              [("vb", k) for k in sorted(virtual_b)] + \
              [("ha", ("a", t, v)) for t, c in sorted(hang_a.items()) for v in c[1:]] + \
              [("hb", ("b", t, v)) for t, c in sorted(hang_b.items()) for v in c[1:]]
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
            if c.attach < 0:
                parent = -1
            elif hung_pair[k] is not None:
                parent = hung_end[hung_pair[k]]
            elif under(ca, chain_a[c.attach], hang_a, virtual_a):
                parent = a2c[c.attach]
            elif under(cb, chain_b[d.attach], hang_b, virtual_b) or chain_b[d.attach] in virtual_b:
                parent = b2c[d.attach]
            else:
                parent = a2c[c.attach]
            for t_a, t_b, ka, kb in _union(na, nb):
                ja, jb = (int(c.nodes[ka]) if ka >= 0 else -1), (int(d.nodes[kb]) if kb >= 0 else -1)
                parent = add(_at(line_a, ta, t_a), _at(line_b, tb, t_b), parent, 1.0, ja, jb, MEMBER, MEMBER,
                             source(ids_a, ta, t_a), source(ids_b, tb, t_b))
                if ja >= 0:
                    a2c[ja] = parent
                if jb >= 0:
                    b2c[jb] = parent
        else:
            primary = kind in ("va", "vb")
            side = "a" if kind in ("va", "ha") else "b"
            if primary:
                hang, own = (hang_a, copies_a) if side == "a" else (hang_b, copies_b)
                t, v = k, (own[k][0] if k in hang else None)
            else:
                _, t, v = k
            if side == "a":
                parent = copy_root("a", v) if v is not None else a2c[ca[t].attach]
                other = pos_b[parent]
                for j in ca[t].nodes:
                    parent = add(a.joints[j], other, parent, 1.0, int(j), -1, MEMBER, CARRIER, (int(j), int(j), 0.0),
                                 src_b[parent])
                    if primary:
                        a2c[int(j)] = parent
            else:
                parent = copy_root("b", v) if v is not None else b2c[cb[t].attach]
                other = pos_a[parent]
                for j in cb[t].nodes:
                    parent = add(other, b.joints[j], parent, 1.0, -1, int(j), CARRIER, MEMBER, src_a[parent],
                                 (int(j), int(j), 0.0))
                    if primary:
                        b2c[int(j)] = parent
            if v is not None:
                hung_end[(side, t, v)] = parent
    joints = [w * xa + (1 - w) * xb for xa, xb in zip(pos_a, pos_b)]

    def grow(x, parent, p, oa, ob, fa, fb):
        joints.append(x); parents.append(parent); presence.append(p)
        origin_a.append(oa); origin_b.append(ob); from_a.append(fa); from_b.append(fb)
        own, none = (oa if fa else ob, oa if fa else ob, 0.0), (-1, -1, 0.0)
        role_a.append(MEMBER if fa else ABSENT); role_b.append(MEMBER if fb else ABSENT)
        src_a.append(own if fa else none); src_b.append(own if fb else none)
        region.append(region_of(oa, ob, ABSENT, ABSENT, none, none))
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
                 np.array([s[2] for s in src_a], np.float64), np.array([s[2] for s in src_b], np.float64),
                 None if a.region is None and b.region is None else np.array(region, np.int8))

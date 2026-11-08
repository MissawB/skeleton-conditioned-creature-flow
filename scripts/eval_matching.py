"""
Skeleton matching measured against the bone names ("reports/État de l'art appariement limites restantes.md"): random
pairs of test creatures that name their head, matched as the fusion matches them (data.axl.chimera.fusion_chains), with
the names given to the matcher or hidden from it. The names stay the truth in both cases.

- one head: a matched pair holds both named heads (each pair side is the chain of the named head or a chain below it
  on a body path), so the child has a single head. A rig whose named head is its root (it hangs its legs from it, as
  a cephalothorax) is a head-body: its head is its body, and the pairs that hold one are counted apart.
- regions: for each region (head, tail, wing, front, hind), the limbs both parents name in it paired together, out of
  the fewer of the two; and the paired limbs whose names clash (a tail with a leg).
- legs of a shared thorax: front and hind legs paired, apart for the pairs where a parent hangs at least 4 legs from
  one body chain.

Usage: python scripts/eval_matching.py [--pairs 300] [--group animal] [--seed 0]
"""
import argparse
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.axl import chimera as C  # noqa: E402
from data.axl.dataset import AXLDataset  # noqa: E402
from data.axl.regions import FRONT, HEAD, HIND, LIMB, TAIL, TRUNK, UNKNOWN, WING  # noqa: E402
from scripts.chimera_plates import skeleton_of  # noqa: E402

REGIONS = {HEAD: "head", TAIL: "tail", WING: "wing", FRONT: "front", HIND: "hind"}
LEGS = (FRONT, HIND, LIMB)


def named_limbs(skel: C.Skeleton, chains: list) -> dict:
    """Chain -> named region of each limb hanging from the named body (path to the named head and trunk branches), the
    head chain counting as the head; head accessories (ears, jaw) hanging from it are not heads."""
    feats = C.chain_features(skel, chains)
    head = C.head_chain(skel, chains, feats)
    body = set(C.body_path(chains, head))
    body |= set(C._trunk_branches(skel, chains, feats, body))
    kids = C._children(skel.parents)
    out = {head: HEAD}
    for k, c in enumerate(chains):
        if c.parent in body and k not in body:
            named = [int(r) for r in skel.region[C._subtree(kids, int(c.nodes[0]))] if r not in (UNKNOWN, TRUNK)]
            if named:
                r = max(set(named), key=named.count)
                if r in REGIONS and not (r == HEAD and c.parent == head):
                    out[k] = r
    return out


def holds(chains: list, k: int, head: int) -> bool:
    """Whether chain k is the head chain or below it on a body path."""
    return k == head or head in C.body_path(chains, k)


def shared_thorax(chains: list, limbs: dict) -> bool:
    return max(Counter(chains[k].parent for k, r in limbs.items() if r in LEGS).values(), default=0) >= 4


def measure(a: C.Skeleton, b: C.Skeleton, hide: bool) -> dict:
    """Counts for one pair, the names hidden from the matcher or not."""
    shown_a, shown_b = (replace(a, region=None), replace(b, region=None)) if hide else (a, b)
    xa, ca, xb, cb = C.fusion_chains(shown_a, shown_b)
    matched = C.match_skeletons(xa, ca, xb, cb)[0]
    la, lb = replace(xa, region=a.region), replace(xb, region=b.region)     # the truth on the chains the matcher used
    ha, hb = C.head_chain(la, ca), C.head_chain(lb, cb)
    out = Counter()
    head_body = la.parents[C._head_joint(la, ca)] < 0 or lb.parents[C._head_joint(lb, cb)] < 0
    one = any(holds(ca, x, ha) and holds(cb, y, hb) for x, y in matched.items())
    out["head-body pairs" if head_body else "pairs"] += 1
    out["head-body one head" if head_body else "one head"] += one
    limbs_a, limbs_b = named_limbs(la, ca), named_limbs(lb, cb)
    shared = shared_thorax(ca, limbs_a) or shared_thorax(cb, limbs_b)
    for r, name in REGIONS.items():
        mine = [k for k, v in limbs_a.items() if v == r]
        theirs = {k for k, v in limbs_b.items() if v == r}
        got, possible = sum(matched.get(k) in theirs for k in mine), min(len(mine), len(theirs))
        out[name] += got
        out[name + " possible"] += possible
        if r in (FRONT, HIND):
            key = "thorax legs" if shared else "other legs"
            out[key] += got
            out[key + " possible"] += possible
    for k, v in limbs_a.items():
        if matched.get(k) in limbs_b:
            w = limbs_b[matched[k]]
            out["paired limbs"] += 1
            out["clashing"] += not (v == w or {v, w} <= set(LEGS))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--group", default="animal")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    ds = AXLDataset("data/cache/axl", "test", num_points=2048, augment=False)
    group = None if args.group == "all" else args.group
    skeletons = {}
    for i in range(len(ds.uuids)):
        if group is None or str(ds.groups[i]) == group:
            s = skeleton_of(ds, i)
            if (s.region == HEAD).any():
                skeletons[i] = s
    pool = sorted(skeletons)
    rng = np.random.default_rng(args.seed)
    totals = {False: Counter(), True: Counter()}
    for _ in range(args.pairs):
        i, j = rng.choice(pool, 2, replace=False)
        for hide in (False, True):
            totals[hide] += measure(skeletons[int(i)], skeletons[int(j)], hide)
    print(f"{len(pool)} creatures naming their head ({args.group}), {args.pairs} random pairs, seed {args.seed}")
    for hide, t in totals.items():
        ratio = lambda k: f"{t[k]}/{t[k + ' possible']}"
        print(f"  {'names hidden' if hide else 'named       '}: one head {t['one head']}/{t['pairs']} "
              f"(head-body {t['head-body one head']}/{t['head-body pairs']}) | "
              + " ".join(f"{n} {ratio(n)}" for n in REGIONS.values())
              + f" | legs: shared thorax {ratio('thorax legs')}, others {ratio('other legs')}"
              + f" | clashing {t['clashing']}/{t['paired limbs']}")


if __name__ == "__main__":
    main()

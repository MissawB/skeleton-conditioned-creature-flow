"""
Topology of each couple's head and neck (report on sharp heads, §42), after PALUM's three cases for motion retargeting:
the two parents' head-and-neck trees are isomorphic (same tree), homeomorphic (same once chains of one-child joints are
merged: a longer neck, a snout of more bones) or not homeomorphic (a branch more or less: horns, ears, a jaw). The
head-and-neck tree of a parent is its own head (data.axl.chimera_n, as pipeline.head_measure.own_head_top finds it) with
the chain of one-child joints above it, up to the first joint with other children (the shoulders). Annex (appendage)
bones are kept apart: --no-annex drops them, as a rig without them would be. Prints one line per couple and writes JSON
for the crossing with a head_plates.py run.
Usage: head_topology.py --run build/kaggle_e12/out/out/detached [--out build/neck_lumps/topology.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _children(parents: np.ndarray) -> list:
    out = [[] for _ in parents]
    for j, p in enumerate(parents):
        if p >= 0:
            out[int(p)].append(j)
    return out


def head_neck_tree(parents: np.ndarray, top: int, keep: np.ndarray) -> tuple:
    """(root joint, joints) of the head below top (kept joints only) with the one-child chain above it."""
    children = _children(parents)
    keep = np.asarray(keep, bool)
    joints, stack = [], [top]
    while stack:
        j = stack.pop()
        joints.append(j)
        stack.extend(c for c in children[j] if keep[c])
    root, neck = top, 0
    while parents[root] >= 0 and sum(keep[c] for c in children[parents[root]]) == 1:
        root = int(parents[root]); joints.append(root); neck += 1
    return root, sorted(joints), neck


def canon(parents: np.ndarray, root: int, inside: set, contract: bool) -> str:
    """Canonical string of the rooted tree on joints `inside`; with contract, one-child chains count as one edge."""
    children = _children(parents)

    def kids(j):
        return [c for c in children[j] if c in inside]

    def form(j):
        if contract:
            while len(kids(j)) == 1:
                j = kids(j)[0]
                if not kids(j):
                    break
        return "(" + "".join(sorted(form(c) for c in kids(j))) + ")"
    return form(root)


def classify(a: tuple, b: tuple) -> str:
    (pa, ra, ja), (pb, rb, jb) = a, b
    if canon(pa, ra, set(ja), False) == canon(pb, rb, set(jb), False):
        return "isomorphic"
    if canon(pa, ra, set(ja), True) == canon(pb, rb, set(jb), True):
        return "homeomorphic"
    return "not homeomorphic"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="build/kaggle_e12/out/out/detached")
    parser.add_argument("--config", default="configs/fields_trial15.yaml")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--no-annex", action="store_true")
    parser.add_argument("--out", default="build/neck_lumps/topology.json")
    args = parser.parse_args()
    import yaml
    from data.axl.fields_dataset import FieldDataset
    from pipeline.head_measure import own_head_top
    from scripts.chimera_plates import skeleton_of
    d = yaml.safe_load(open(args.config))["data"]
    ds = FieldDataset(d["fields_dir"], d["cache_dir"], "test", num_surface=d["num_surface"]).axl
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    couples = []
    for m in json.load(open(os.path.join(args.run, "heads.json")))["measures"]:
        if m["uuids"] not in couples:
            couples.append(m["uuids"])
    rows = []
    for uu in couples:
        trees, info = [], []
        for u in uu:
            s = skeleton_of(ds, index[u])
            keep = ~s.appendage if args.no_annex else np.ones(len(s.parents), bool)
            top = own_head_top(s)
            root, joints, neck = head_neck_tree(s.parents, top, keep)
            head = len(joints) - neck
            trees.append((s.parents, root, joints))
            info.append(dict(head_joints=head, neck_joints=neck,
                             leaves=sum(1 for j in joints if not any(c in joints for c in _children(s.parents)[j]))))
        case = classify(*trees)
        rows.append(dict(uuids=uu, case=case, parents=info))
        print(uu[0][:8], uu[1][:8], case, info, flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

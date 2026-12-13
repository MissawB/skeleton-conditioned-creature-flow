"""
How much of each parent's own head the face pass on the field (pipeline.face_pass.face_logit with own_head_skeleton)
can read, on the couples of scripts/head_plates.py, from skeletons alone (no decoding): the share of the parent's own
head joints (pipeline.head_measure.own_head_top and its subtree) that the union's head zone holds as members, the
parent's role at the two ends of the head segment, and how far own_head_skeleton moves the joints at the pure weights,
where it should not move them. With --results (a head_plates.py json holding "face field own"), each child's Chamfer
ratio to the direct blend is set beside the coverage of its dominant parent.

Usage: python scripts/face_pass_coverage.py --out build/local_face/coverage [--results build/kaggle_e11/out/out/own/heads.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import yaml

ROLE_NAMES = {0: "absent", 1: "member", 2: "carrier"}


def parent_coverage(u, i: int, skel, head: np.ndarray, segment: tuple) -> dict:
    """Coverage of parent i's own head by the union's head zone, and its roles at the head segment's ends."""
    from data.axl.chimera import MEMBER
    from pipeline.head_measure import own_head_top, subtree
    own = subtree(skel.parents, own_head_top(skel))                     # (K_i,) the parent's own head joints
    held = u.origin[i][head & (u.role[i] == MEMBER)]
    held = set(int(j) for j in held if j >= 0)
    covered = [j for j in np.flatnonzero(own) if int(j) in held]
    zone = int(head.sum())
    attach, tip = segment
    return {
        "own_head_joints": int(own.sum()),
        "covered": round(len(covered) / max(int(own.sum()), 1), 3),
        "zone_joints": zone,
        "zone_held": round(float(((u.role[i] != 0) & head).sum()) / max(zone, 1), 3),
        "attach_role": ROLE_NAMES[int(u.role[i][attach])],
        "tip_role": ROLE_NAMES[int(u.role[i][tip])],
    }


def pure_drift(skeletons: list, u, head: np.ndarray, segment: tuple) -> list:
    """Largest move of a joint by own_head_skeleton at the weights (1, 0) and (0, 1): 0 when the face pass is the blend."""
    from data.axl.chimera_n import fuse_n
    from pipeline.face_pass import own_head_skeleton
    out = []
    for i in range(len(skeletons)):
        w = np.eye(len(skeletons))[i]
        child = fuse_n(skeletons, w, seed=0, union=u)
        moved = own_head_skeleton(child, u, head, i, segment)
        out.append(round(float(np.abs(moved.joints - child.joints).max()), 5))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial15.yaml")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--results", default=None, help="head_plates.py json with the face field own method")
    parser.add_argument("--out", required=True, help="prefix of the .json output")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        d = yaml.safe_load(f)["data"]
    from data.axl.chimera_n import union_skeleton
    from data.axl.fields_dataset import FieldDataset
    from pipeline.head_measure import head_segment, head_zone
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.head_plates import REVIEWED_EXTRA, head_couples
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=d["num_surface"]) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    position = {items.uuid(n) for items in sets for n in range(len(items))}
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    groups = {u: str(ds.groups[index[u]]) for u in position}
    couples = head_couples(sorted(position), groups, COUPLES, extra=REVIEWED_EXTRA, seed=0)
    ratios = {}
    if args.results:
        with open(args.results, encoding="utf-8") as f:
            measures = json.load(f)["measures"]
        direct = {(tuple(m["uuids"]), m["weights"][0]): m for m in measures if m["method"] == "direct" and "chamfer" in m}
        for m in measures:
            key = (tuple(m["uuids"]), m["weights"][0])
            if m["method"] == "face field own" and "chamfer" in m and key in direct:
                i = m["dominant"]
                ratios[key] = (i, m["chamfer"][i] / max(direct[key]["chamfer"][i], 1e-12))
    rows = []
    for uuids in couples:
        skeletons = [skeleton_of(ds, index[u]) for u in uuids]
        u = union_skeleton(skeletons)
        head = head_zone(u, skeletons)
        segment = head_segment(u, head)
        if segment is None:
            continue
        row = {"uuids": list(uuids), "parents": [parent_coverage(u, i, s, head, segment) for i, s in enumerate(skeletons)],
               "pure_drift": pure_drift(skeletons, u, head, segment)}
        row["ratios"] = {f"{w:g}": round(r, 3) for (key, w), (i, r) in ratios.items() if key == tuple(uuids)}
        rows.append(row)
        print(uuids[0][:8], row["parents"], row["pure_drift"], row["ratios"], flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

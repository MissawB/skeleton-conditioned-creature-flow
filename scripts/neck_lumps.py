"""
Where the extra neck pieces of a chimera come from (report on sharp heads, §37): for a few couples and weights, the
lumps of the head with its neck band (scripts/head_plates.neck_pieces), in the direct blend and with the dominant
parent's head alone (pipeline.face_pass.chimera_field), each lump with its share, its gap to the main one, and the
child bones nearest to its points. The neck band is measured on the child's rig and on the rig the surface was
extracted on, to tell a measure moved by the detached bones from a surface that is torn.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml

_device = "cuda" if torch.cuda.is_available() else "cpu"


def lump_bones(points: np.ndarray, joints: np.ndarray, parents: np.ndarray, head: np.ndarray, link: float) -> list:
    """Lumps of the points (scripts/head_islands.lumps grouping), largest first: share, gap in spacings, and the
    nearest child bones (joint index: share of the lump's points), with how many of them are head joints."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from pipeline.field_blend import _nearest_bone
    from pipeline.head_measure import MIN_PIECE
    tree = cKDTree(points)
    spacing = max(float(np.median(tree.query(points, k=2)[0][:, 1])), 1e-9)
    pairs = tree.query_pairs(link * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    labels = connected_components(graph, directed=False)[1]
    sizes = np.bincount(labels)
    order = [int(c) for c in np.argsort(-sizes) if sizes[c] >= MIN_PIECE * len(points)]
    main = cKDTree(points[labels == order[0]])
    bone = _nearest_bone(torch.from_numpy(points).float(), torch.from_numpy(joints).float(),
                         torch.from_numpy(parents).long())[0].numpy()
    out = []
    for k in order:
        mine = labels == k
        gap = 0.0 if k == order[0] else float(main.query(points[mine])[0].min() / spacing)
        b, n = np.unique(bone[mine], return_counts=True)
        top = np.argsort(-n)[:4]
        out.append({"share": round(float(mine.mean()), 3), "gap": round(gap, 1),
                    "bones": {int(b[t]): round(float(n[t] / mine.sum()), 2) for t in top},
                    "on_head": round(float(head[bone[mine]].mean()), 2)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial15.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fields_trial15/model_epoch_080.pt")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--only", required=True, help="comma separated uuid prefixes of first parents")
    parser.add_argument("--weights", default="0.8,0.5,0.2", help="weights of the first parent, comma separated")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--points", type=int, default=32768)
    parser.add_argument("--out", required=True, help=".json output")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    from data.axl.chimera_n import fuse_n, union_skeleton
    from data.axl.fields_dataset import FieldDataset, collate_fields
    from pipeline.face_pass import chimera_field, dominant_parent
    from pipeline.head_measure import LINK, head_mask, head_zone, pieces
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.eval_fields import field_surface
    from scripts.head_plates import NECK_MEASURE, PIECE_POINTS, REVIEWED_EXTRA, _subsample, head_couples
    from scripts.train_fields import build_model
    model = build_model(cfg).to(_device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=d["num_surface"]) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    position = {items.uuid(n): (items, n) for items in sets for n in range(len(items))}
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    groups = {u: str(ds.groups[index[u]]) for u in position}
    couples = [c for c in head_couples(sorted(position), groups, COUPLES, extra=REVIEWED_EXTRA, seed=0)
               if any(c[0].startswith(p) for p in args.only.split(","))]
    chunk = 65536 // max(model.anchors // 4, 1)

    def field_fn(uuid):
        items, n = position[uuid]
        np.random.seed(n)
        batch = collate_fields([items[n]])
        a = [batch[k].to(_device) for k in ("surface", "owners", "joints", "parents", "joint_mask")]
        with torch.no_grad():
            codes = model.encode(*a)
        return lambda q, c=codes, a=a: model.decode(c, a[2], a[3], a[4], q.to(_device)[None])[0]

    report = []
    for uuids in couples:
        skeletons = [skeleton_of(ds, index[u]) for u in uuids]
        union = union_skeleton(skeletons)
        head = head_zone(union, skeletons)
        fns = [field_fn(u) for u in uuids]
        for x in (float(v) for v in args.weights.split(",")):
            child = fuse_n(skeletons, (x, 1 - x), seed=0, union=union)
            for sharp in (False, True):
                blend, kid = chimera_field(fns, child, union, skeletons, sharp_head=sharp)
                with torch.no_grad():
                    cloud = field_surface(lambda q: blend(q.to(_device)), torch.from_numpy(kid.joints.astype(np.float32)),
                                          torch.from_numpy(kid.parents.astype(np.int64)), args.resolution,
                                          num_points=args.points, rng=np.random.default_rng(0), chunk=chunk)
                entry = {"uuids": list(uuids), "weights": [x, 1 - x], "method": "detached" if sharp else "direct",
                         "dominant": dominant_parent(child, head)}
                for rig_name, rig in (("child rig", child), ("surface rig", kid)):
                    pts = _subsample(cloud[head_mask(cloud, rig.joints, rig.parents, head, neck_band=NECK_MEASURE)], PIECE_POINTS)
                    entry[rig_name] = {"neck_pieces": pieces(pts), "lumps": lump_bones(pts, child.joints, child.parents, head, LINK)}
                report.append(entry)
                print(json.dumps(entry), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"measures": report}, f, indent=1)


if __name__ == "__main__":
    main()

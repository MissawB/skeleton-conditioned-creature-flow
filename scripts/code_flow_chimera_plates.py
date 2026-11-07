"""
Chimera plate of the bone code generator: same recipes as the direct blend (scripts/field_blend_plates.py), 4 draws per
recipe, to judge whether the parents can be told and what the generator adds. Runs on Kaggle.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml

DRAWS = 4
ABSENT = 0.05       # a fused joint under this presence is left out of the generator's rig: it was only trained on real rigs

def present_rig(child, threshold: float = ABSENT):
    """The child without its absent joints, each kept joint hanging from its nearest kept ancestor."""
    from types import SimpleNamespace
    presence = np.asarray(child.presence)
    kept = np.flatnonzero(presence >= threshold)
    position = {int(j): n for n, j in enumerate(kept)}
    def ancestor(j: int) -> int:
        j = int(child.parents[j])
        while j >= 0 and j not in position:
            j = int(child.parents[j])
        return position.get(j, -1)
    return SimpleNamespace(joints=np.asarray(child.joints)[kept], parents=np.array([ancestor(j) for j in kept], np.int64), presence=presence[kept])

def child_z(flow, ds, indices: list, child, weights, seed: int, device: str) -> torch.Tensor:
    """Parents' shape codes read on their clouds without the parts fading in this child, blended with the weights."""
    from scripts import chimera_plates
    from scripts.chimera_n_plates import blend_codes_n
    codes = [flow.encode(torch.from_numpy(np.ascontiguousarray(
                 chimera_plates.faded_cloud(ds, i, child.parent_presence[k], 2048, np.random.default_rng(seed)), dtype=np.float32))[None].to(device))
             for k, i in enumerate(indices)]
    return blend_codes_n(codes, weights)

def child_codes(flow, child, z, seed: int, device: str) -> tuple:
    """(sampled codes, rig {joints, parents} (1,J,...)) of a fused child, on its present joints."""
    child = present_rig(child)
    joints = torch.from_numpy(np.asarray(child.joints, np.float32))[None].to(device)
    parents = torch.from_numpy(np.asarray(child.parents, np.int64))[None].to(device)
    presence = torch.from_numpy(np.asarray(child.presence, np.float32))[None].to(device)
    mask = torch.ones(joints.shape[:2], dtype=torch.bool, device=device)
    return flow.sample(joints, parents, presence, mask, z, seed=seed), {"joints": joints.cpu(), "parents": parents.cpu()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fields-config", required=True)
    parser.add_argument("--fields-checkpoint", required=True)
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--out", required=True, help="prefix of the .png and .json outputs")
    args = parser.parse_args()
    from types import SimpleNamespace
    from data.axl.chimera_n import fuse_n, union_skeleton
    from data.axl.fields_dataset import FieldDataset
    from scripts.chimera_n_plates import perceived_shares
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.eval_code_flow import _device, surface_of
    from scripts.field_blend_plates import PLATE_WEIGHTS, TRIO_WEIGHTS, _draw, pick_recipes
    from scripts.train_code_flow import build_flow
    from scripts.train_fields import build_model
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.fields_config, encoding="utf-8") as f:
        fields_cfg = yaml.safe_load(f)
    d = fields_cfg["data"]
    flow = build_flow(cfg).to(_device).eval()
    flow.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    ae = build_model(fields_cfg).to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=256) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    known = sorted({s.uuid(n) for s in sets for n in range(len(s))})
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    couples, trios = pick_recipes(known, {u: str(ds.groups[index[u]]) for u in known}, COUPLES)
    alone = {}

    def parent_cloud(u):
        """The parent generated alone on its own skeleton, for the plate and the perceived shares."""
        if u not in alone:
            s = skeleton_of(ds, index[u])
            z = flow.encode(ds.encoder_cloud(index[u], 2048, np.random.default_rng(0))[None].to(_device))
            one = SimpleNamespace(joints=s.joints, parents=s.parents, presence=np.ones(len(s.parents), np.float32))
            codes, rig = child_codes(flow, one, z, 0, _device)
            alone[u] = surface_of(ae, codes, rig, args.resolution)
        return alone[u]

    rows, measures = [], []
    for uuids, weights in [(c, [(w, 1 - w) for w in PLATE_WEIGHTS]) for c in couples] + [(t, list(TRIO_WEIGHTS)) for t in trios]:
        indices = [index[u] for u in uuids]
        skeletons = [skeleton_of(ds, i) for i in indices]
        union = union_skeleton(skeletons)
        parents = [parent_cloud(u) for u in uuids]
        for draw in range(DRAWS):
            row = [(f"parent {u[:8]}", p) for u, p in zip(uuids, parents)]
            for w in weights:
                child = fuse_n(skeletons, w, seed=draw, union=union)
                z = child_z(flow, ds, indices, child, w, draw, _device)
                codes, rig = child_codes(flow, child, z, draw, _device)
                cloud = surface_of(ae, codes, rig, args.resolution, draw)
                label = " / ".join(str(round(100 * x)) for x in w)
                row.append((f"{label} t{draw}", cloud))
                if cloud is not None and all(p is not None for p in parents):
                    shares = perceived_shares(torch.from_numpy(cloud).to(_device), [torch.from_numpy(p).to(_device) for p in parents])
                    measures.append({"uuids": list(uuids), "weights": list(w), "draw": draw, "shares": shares.round(3).tolist()})
                print(uuids[0][:8], w, draw, "empty" if cloud is None else "ok", flush=True)
            rows.append(row)
            _draw(rows, f"{args.out}.png")
    weights_all, shares = np.array([x for m in measures for x in m["weights"]]), np.array([x for m in measures for x in m["shares"]])
    correlation = float(np.corrcoef(weights_all, shares)[0, 1]) if len(weights_all) > 1 else None
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"correlation": correlation, "measures": measures}, f, indent=1)
    print(f"weight / perceived share correlation {correlation}", flush=True)

if __name__ == "__main__":
    main()

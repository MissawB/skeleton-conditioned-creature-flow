"""
Chimera plate of the direct blend of parent fields (pipeline/field_blend.py), no generator: the reference the code
generator is judged against. Parents keep their refined codes. Runs on Kaggle (scripts/kaggle_job.py run).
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
PLATE_WEIGHTS = (1.0, 0.8, 0.5, 0.2, 0.0)
TRIO_WEIGHTS = ((0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6), (0.34, 0.33, 0.33))

def pick_recipes(known: list, groups: dict, couples: list, num_couples: int = 6, num_trios: int = 3, seed: int = 0) -> tuple:
    """
    (couples [(uuid, uuid)], trios [(uuid, uuid, uuid)]) among the creatures that have fields: the hand-picked couples whose
    two parents are known, completed by mixed animal / humanoid couples drawn at random, then random trios with an animal.
    """
    rng = np.random.default_rng(seed)
    picked = [(a, b) for a, b, *_ in couples if a in known and b in known][:num_couples]
    animals = [u for u in known if groups[u] == "animal"]
    others = [u for u in known if groups[u] != "animal"]
    while len(picked) < num_couples:
        a, b = str(rng.choice(animals)), str(rng.choice(animals if len(picked) % 2 else others))
        if a != b and (a, b) not in picked:
            picked.append((a, b))
    trios = []
    while len(trios) < num_trios:
        trio = tuple(str(u) for u in rng.choice(animals, 2, replace=False)) + (str(rng.choice(others)),)
        trios.append(trio)
    return picked, trios

def _draw(rows: list, path: str) -> None:
    """One row per recipe: its parents, then its children, front view."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    width = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), width, figsize=(2.2 * width, 2.4 * len(rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for line, row in zip(axes, rows):
        for ax, (title, cloud) in zip(line, row):
            ax.set_title(title, fontsize=7)
            if cloud is not None:
                ax.scatter(cloud[:, 0], cloud[:, 1], s=0.1, c="k", linewidths=0)
                ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial14.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fields_trial14/model_epoch_080.pt")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples", help="field cache of the hand-picked parents")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--refine", type=int, default=50)
    parser.add_argument("--refine-prior", type=float, default=1.0)
    parser.add_argument("--reproject", action="store_true", help="adds under each recipe its children read back by the auto-encoder")
    parser.add_argument("--out", required=True, help="prefix of the .png and .json outputs")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    from data.axl.chimera_n import fuse_n, union_skeleton
    from data.axl.fields_dataset import FieldDataset, collate_fields
    from models.bone_fields import refine_codes
    from pipeline.field_blend import blended_logit, reprojected_logit
    from scripts.chimera_n_plates import perceived_shares
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.eval_fields import field_surface
    from scripts.train_fields import build_model
    model = build_model(cfg).to(_device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=d["num_surface"]) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    position = {items.uuid(n): (items, n) for items in sets for n in range(len(items))}
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    groups = {u: str(ds.groups[index[u]]) for u in position}
    couples, trios = pick_recipes(sorted(position), groups, COUPLES)
    chunk = 65536 // max(model.anchors // 4, 1)
    fields = {}

    def field_of(uuid):
        """(logit function of the parent, its surface cloud)."""
        if uuid not in fields:
            items, n = position[uuid]
            np.random.seed(n)
            batch = collate_fields([items[n]])
            a = [batch[k].to(_device) for k in ("surface", "owners", "joints", "parents", "joint_mask")]
            s, k, _ = items.items[n]
            query = torch.from_numpy(items._rows(s, k, "query").astype(np.float32))[None].to(_device)
            occ = torch.from_numpy(items._rows(s, k, "occ").astype(bool))[None].to(_device)
            with torch.no_grad():
                codes = refine_codes(model, model.encode(*a), a[2], a[3], a[4], query, occ, args.refine, prior=args.refine_prior)
            fn = lambda q, c=codes, a=a: model.decode(c, a[2], a[3], a[4], q.to(_device)[None])[0]
            with torch.no_grad():
                cloud = field_surface(fn, a[2][0].cpu(), a[3][0].cpu(), args.resolution, rng=np.random.default_rng(n), chunk=chunk)
            fields[uuid] = (fn, cloud)
        return fields[uuid]

    rows, measures, reread = [], [], []
    for uuids, weights in [(c, [(w, 1 - w) for w in PLATE_WEIGHTS]) for c in couples] + [(t, list(TRIO_WEIGHTS)) for t in trios]:
        skeletons = [skeleton_of(ds, index[u]) for u in uuids]
        union = union_skeleton(skeletons)
        parent_fields = [field_of(u) for u in uuids]
        row = [(f"parent {u[:8]}", f[1]) for u, f in zip(uuids, parent_fields)]
        again = [("", None) for _ in uuids]
        for w in weights:
            child = fuse_n(skeletons, w, seed=0, union=union)
            fn = lambda q, child=child: blended_logit([f[0] for f in parent_fields], q.to(_device), child, union)
            with torch.no_grad():
                cloud = field_surface(fn, torch.from_numpy(child.joints.astype(np.float32)), torch.from_numpy(child.parents.astype(np.int64)),
                                      args.resolution, rng=np.random.default_rng(0), chunk=chunk)
            row.append((" / ".join(f"{round(100 * x)}" for x in w), cloud))
            if cloud is not None and all(f[1] is not None for f in parent_fields):
                shares = perceived_shares(torch.from_numpy(cloud).to(_device), [torch.from_numpy(f[1]).to(_device) for f in parent_fields])
                measures.append({"uuids": list(uuids), "weights": list(w), "shares": shares.round(3).tolist()})
            print(uuids[0][:8], w, "empty" if cloud is None else "ok", flush=True)
            if args.reproject:
                read = None
                if cloud is not None:
                    joints, parents = torch.from_numpy(child.joints.astype(np.float32)), torch.from_numpy(child.parents.astype(np.int64))
                    with torch.no_grad():
                        back = reprojected_logit(model, torch.from_numpy(cloud).to(_device), joints.to(_device), parents.to(_device))
                        read = field_surface(back, joints, parents, args.resolution, rng=np.random.default_rng(0), chunk=chunk)
                again.append((" / ".join(f"{round(100 * x)}" for x in w) + " relu", read))
                if read is not None and all(f[1] is not None for f in parent_fields):
                    shares = perceived_shares(torch.from_numpy(read).to(_device), [torch.from_numpy(f[1]).to(_device) for f in parent_fields])
                    reread.append({"uuids": list(uuids), "weights": list(w), "shares": shares.round(3).tolist()})
                print(uuids[0][:8], w, "reprojected", "empty" if read is None else "ok", flush=True)
        rows.append(row)
        if args.reproject:
            rows.append(again)
        _draw(rows, f"{args.out}.png")
    def correlation_of(found):
        weights, shares = np.array([x for m in found for x in m["weights"]]), np.array([x for m in found for x in m["shares"]])
        return float(np.corrcoef(weights, shares)[0, 1]) if len(weights) > 1 else None
    correlation, again_correlation = correlation_of(measures), correlation_of(reread)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"correlation": correlation, "measures": measures, "reprojected_correlation": again_correlation, "reprojected": reread}, f, indent=1)
    print(f"weight / perceived share correlation {correlation}, read back {again_correlation}", flush=True)

if __name__ == "__main__":
    main()

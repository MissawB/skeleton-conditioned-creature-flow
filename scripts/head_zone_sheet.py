"""
Review sheet of the head zones (pipeline.head_measure) of the couples scripts/head_plates.py measures: each parent's
surface seen from the side, the points of its head in red, its bones on top (the head ones in magenta), with the names
of its own head bones. A couple whose head is cut wrong for a parent goes to scripts/head_plates.EXCLUDED, with why.
No GPU, no fields decoded: the parents' cached surfaces.

Usage: python scripts/head_zone_sheet.py --extra-couples 20 --out build/head_zones/sheet
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import yaml

FLAG_LOW, FLAG_HIGH = 0.01, 0.6      # a head holding fewer or more of its parent's points is surely cut wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial14.yaml")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--extra-couples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-row", type=int, default=2, help="couples on one line of the sheet")
    parser.add_argument("--out", required=True, help="prefix of the .png and .json outputs")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data.axl.chimera_n import union_skeleton
    from data.axl.fields_dataset import FieldDataset
    from pipeline.head_measure import head_points, head_zone, parent_head_joints
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.head_plates import head_couples
    with open(args.config, encoding="utf-8") as f:
        d = yaml.safe_load(f)["data"]
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=d["num_surface"]) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    known = sorted({items.uuid(n) for items in sets for n in range(len(items))})
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    groups = {u: str(ds.groups[index[u]]) for u in known}
    couples = head_couples(known, groups, COUPLES, extra=args.extra_couples, seed=args.seed)
    rows = -(-len(couples) // args.per_row)
    fig, axes = plt.subplots(rows, 2 * args.per_row, figsize=(4.0 * 2 * args.per_row, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    report = []
    for c, uuids in enumerate(couples):
        skeletons = [skeleton_of(ds, index[u]) for u in uuids]
        union = union_skeleton(skeletons)
        head = head_zone(union, skeletons)
        entry = {"couple": c, "uuids": list(uuids), "parents": []}
        for i, (u, s) in enumerate(zip(uuids, skeletons)):
            names = ds.joint_names(index[u])
            mine = parent_head_joints(union, i, head, s.parents)
            pts = ds.deformed(index[u], np.random.default_rng(0), augment=False)["points"]
            hp = head_points(pts, s.joints, s.parents, mine)
            own = [str(names[j]) for j in np.flatnonzero(mine) if j < len(names)]
            entry["parents"].append({"head_share": round(len(hp) / len(pts), 3), "own_head_bones": own,
                                     "appendage_head_bones": int((np.flatnonzero(mine) >= len(names)).sum())})
            ax = axes[c // args.per_row, 2 * (c % args.per_row) + i]
            ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="0.75", linewidths=0)
            if len(hp):
                ax.scatter(hp[:, 0], hp[:, 1], s=0.4, c="r", linewidths=0)
            for j, p in enumerate(s.parents):
                if p >= 0:
                    ax.plot(s.joints[[p, j], 0], s.joints[[p, j], 1], c="m" if mine[j] else "b", lw=0.6)
            label = ", ".join(own[:3]) + ("…" if len(own) > 3 else "")
            share = len(hp) / len(pts)
            flag = not FLAG_LOW <= share <= FLAG_HIGH
            entry["parents"][-1]["flagged"] = bool(flag)
            ax.set_title(f"{'FLAGGED ' if flag else ''}#{c}.{i} {u[:8]} {groups[u]}\nhead {share:.0%}: {label}", fontsize=7,
                         color="r" if flag else "k")
            ax.set_aspect("equal")
        report.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=110)
    plt.close(fig)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

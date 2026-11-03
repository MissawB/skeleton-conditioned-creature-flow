"""
Per-creature scores of a saved field scoring (eval_fields.py --out), without the GPU: lost and lost_far of the model
and of the ceiling, and the same shares among the real points the ceiling recovers ("reachable"). Points the exact
occupancy cannot recover either (surfaces buried inside other parts, sheets past the extraction band) are out of
reach of any occupancy field, so the reachable shares tell the model's own misses from the data's.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from pipeline.creature_eval import distance_to_skeleton

THRESHOLD, FAR = 0.03, 0.25        # same as pipeline.creature_eval.lost_stats

def _lost(cloud, real: torch.Tensor) -> torch.Tensor:
    if cloud is None:
        return torch.ones(len(real), dtype=torch.bool)
    return torch.cdist(real, torch.as_tensor(cloud, dtype=torch.float32)).min(dim=1).values > THRESHOLD

def creature_counts(gen, ceiling, real, joints, parents) -> dict:
    """Point counts of one creature (all / far, lost by the model / the ceiling, model losses among reachable points)."""
    real = torch.as_tensor(real, dtype=torch.float32)
    far = distance_to_skeleton(real, torch.as_tensor(joints, dtype=torch.float32), torch.as_tensor(parents)) > FAR
    lost, unreachable = _lost(gen, real), _lost(ceiling, real)
    reach = ~unreachable
    c = lambda m: int(m.sum())
    return {"points": len(real), "far": c(far), "lost": c(lost), "lost_far": c(lost & far),
            "ceiling_lost": c(unreachable), "ceiling_lost_far": c(unreachable & far),
            "reach": c(reach), "reach_far": c(reach & far), "reach_lost": c(lost & reach), "reach_lost_far": c(lost & reach & far)}

def pooled(rows: list) -> dict:
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    share = lambda a, b: s[a] / max(s[b], 1)
    return {"lost": share("lost", "points"), "lost_far": share("lost_far", "far"),
            "ceiling_lost": share("ceiling_lost", "points"), "ceiling_lost_far": share("ceiling_lost_far", "far"),
            "reach_lost": share("reach_lost", "reach"), "reach_lost_far": share("reach_lost_far", "reach_far")}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saved", help="an eval_fields.py --out file (model and ceiling clouds)")
    parser.add_argument("--set", default="val")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--out", default=None, help="per-creature counts as JSON")
    args = parser.parse_args()
    from scripts.measure_haze import _skeletons
    reference = np.load(f"data/cache/haze/kaggle058_{args.set}_8192.npz")
    saved = np.load(args.saved)
    uuids, kept = reference["uuids"].tolist(), saved["uuids"].tolist()
    skeletons = _skeletons(reference["indices"], "configs/axl_config.yaml")
    get = lambda name, n: saved[f"{name}_{n}"] if f"{name}_{n}" in saved.files else None
    rows = {}
    for n, u in enumerate(kept):
        i = uuids.index(u)
        rows[u] = creature_counts(get("modèle", n), get("plafond", n), reference["real"][i], *skeletons[i])
    total = pooled(list(rows.values()))
    print(" | ".join(f"{k} {v:.4f}" for k, v in total.items()))
    far_lost = sum(r["reach_lost_far"] for r in rows.values())
    worst = sorted(rows, key=lambda u: -rows[u]["reach_lost_far"])[:args.top]
    print(f"top {args.top} creatures hold {sum(rows[u]['reach_lost_far'] for u in worst) / max(far_lost, 1):.3f} of the reachable far losses")
    for u in worst:
        r = rows[u]
        print(f"  {u[:8]} lost {r['lost'] / r['points']:.3f} (ceiling {r['ceiling_lost'] / r['points']:.3f}) | "
              f"reachable far lost {r['reach_lost_far']}/{r['reach_far']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"pooled": total, "creatures": rows}, f, indent=1)

if __name__ == "__main__":
    main()

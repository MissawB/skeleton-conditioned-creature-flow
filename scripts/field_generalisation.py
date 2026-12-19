"""
Does the field auto-encoder read creatures it was not trained on as well as those it was (state of the art of
2026-12-17, step 5)? Trial 15 was trained on 3 682 train creatures (data/cache/axl_fields_shell); the fields of all 40 218
(data/cache/axl_fields_shell_all) now give encoder-only code targets for the 36 500 others. For creatures drawn from
three sets (train creatures seen in training, train creatures never seen, the 120 test creatures), the encoder's codes
(no refinement) are decoded at every stored query of the creature, and scored: accuracy on the near queries (the first
NUM_NEAR, around the surface, where the shape is decided), on the volume queries, and the IoU of the inside. Results per
set and per group (animal, humanoid). On GPU, a few minutes for a few hundred creatures.

Usage: python scripts/field_generalisation.py --out build/local_field_generalisation/t15
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def scores(logits: np.ndarray, occ: np.ndarray, n_near: int) -> dict:
    """near and volume accuracy and inside IoU of logits (Q,) against labels occ (Q,), the first n_near being near."""
    pred, occ = np.asarray(logits) > 0, np.asarray(occ, bool)
    right = pred == occ
    union = (pred | occ).sum()
    return {"near_acc": float(right[:n_near].mean()), "volume_acc": float(right[n_near:].mean()) if len(occ) > n_near else float("nan"),
            "iou": float((pred & occ).sum() / union) if union else 1.0}


def summarise(rows: list) -> dict:
    """median and mean of each score over rows ({near_acc, volume_acc, iou, group}), in all and per group."""
    out = {}
    for group in ["all"] + sorted({r["group"] for r in rows}):
        sub = [r for r in rows if group == "all" or r["group"] == group]
        out[group] = {"creatures": len(sub)} | {f"{k}_{f.__name__}": float(f([r[k] for r in sub]))
                                               for k in ("near_acc", "volume_acc", "iou") for f in (np.median, np.mean)}
    return out


def field_uuids(fields_dir, split: str) -> set:
    out = set()
    for path in (Path(fields_dir) / split).glob("rg*.npz"):
        if not path.name.endswith(".tmp.npz"):
            with np.load(path) as shard:
                out |= set(shard["uuids"].tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial15_all.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fields_trial15/model_epoch_080.pt")
    parser.add_argument("--seen-fields", default="data/cache/axl_fields_shell", help="fields the model was trained on")
    parser.add_argument("--per-set", type=int, default=300)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import torch
    import yaml
    from data.axl.build_fields import NUM_NEAR
    from data.axl.code_targets import ENCODER_ARGS
    from data.axl.fields_dataset import FieldDataset, collate_fields
    from scripts.train_fields import build_model

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    seen = field_uuids(args.seen_fields, "train")
    rng = np.random.default_rng(0)
    result = {"seen_in_training": len(seen)}
    for name, split, keep in (("seen", "train", lambda u: u in seen), ("unseen", "train", lambda u: u not in seen),
                              ("test", "test", lambda u: True)):
        items = FieldDataset(d["fields_dir"], d["cache_dir"], split, num_surface=d["num_surface"], oversample=1.0)
        pool = [n for n in range(len(items)) if keep(items.uuid(n))]
        picks = rng.choice(pool, min(args.per_set, len(pool)), replace=False)
        rows = []
        for count, n in enumerate(picks):
            np.random.seed(int(n))
            batch = collate_fields([items[int(n)]])
            a = [batch[k].to(device) for k in ENCODER_ARGS]
            s, k, _ = items.items[int(n)]
            query = torch.from_numpy(items._rows(s, k, "query").astype(np.float32))[None].to(device)
            occ = items._rows(s, k, "occ").astype(bool)
            with torch.no_grad():
                logits = model.decode(model.encode(*a), a[2], a[3], a[4], query)[0].float().cpu().numpy()
            rows.append(scores(logits, occ, NUM_NEAR) | {"group": str(items.groups[int(n)]), "uuid": items.uuid(int(n))})
            if (count + 1) % 50 == 0:
                print(f"{name}: {count + 1}/{len(picks)}", flush=True)
        result[name] = {"pool": len(pool), "summary": summarise(rows), "rows": rows}
        print(name, json.dumps(result[name]["summary"]), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

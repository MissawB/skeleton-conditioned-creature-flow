"""Targets of the bone code generator (data/axl/code_targets.py): refined codes of a split. Runs on Kaggle; finished shards are kept across sessions."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import yaml
from data.axl.code_targets import balanced_choice, build_split
from data.axl.fields_dataset import FieldDataset
from scripts.train_fields import build_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--prior", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--balanced", type=int, default=None, help="only that many creatures, chosen like the overfit test (animals, big rigs)")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    items = FieldDataset(d["fields_dir"], d["cache_dir"], args.split, num_surface=d["num_surface"], oversample=1.0)
    print(f"{len(items)} creatures, {device}", flush=True)
    done = build_split(model, items, args.out, args.split, args.steps, args.prior, device, args.limit, args.max_minutes,
                       balanced_choice(items, args.balanced) if args.balanced else None)
    print(f"{done} creatures done", flush=True)

if __name__ == "__main__":
    main()

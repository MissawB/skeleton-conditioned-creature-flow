"""
Builds the occupancy cache of the per-joint field test (data/axl/build_fields.py): the first main train shards up to
2000 creatures, and the 120 evaluation and validation creatures of the test split. Existing shards are skipped, so build
into a new folder when the wanted creatures change (a shard built for fewer creatures would be kept as it is).
--all-train takes every creature of the main train cache (about 40 000, 2026-12-18 costing: 4 h with 2 workers, 15 GB).
The closing statistics read the shards one at a time: loading them all at once needs about 16.5 GB at that size.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data.axl.build_fields import _shards, build_fields, select_field_creatures


def all_creatures(cache_dir, split: str) -> set:
    """every uuid of the main cache shards of a split."""
    out = set()
    for i in _shards(cache_dir, split):
        with np.load(Path(cache_dir) / split / f"rg{i:04d}.npz") as shard:
            out |= set(shard["uuids"].tolist())
    return out


def shard_stats(out_dir, split: str) -> tuple:
    """(creatures, inside share of the queries) over the field shards of a split, one shard in memory at a time."""
    creatures, inside, total = 0, 0, 0
    for path in sorted((Path(out_dir) / split).glob("rg*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as shard:
            creatures += len(shard["uuids"])
            occ = shard["occ"]
            inside, total = inside + int(occ.sum()), total + len(occ)
    return creatures, inside / max(total, 1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--out", default="data/cache/axl_fields")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shell", action="store_true", help="tight near queries just beyond the thickened shell")
    parser.add_argument("--train-animals", type=int, default=0, help="add animals from later shards up to this many in the train set")
    parser.add_argument("--all-train", action="store_true", help="every creature of the main train cache")
    args = parser.parse_args()
    began = time.time()
    selection = select_field_creatures(args.cache_dir, args.train_animals)
    if args.all_train:
        selection["train"] = all_creatures(args.cache_dir, "train")
    for split in ("test", "train"):
        build_fields(split, args.cache_dir, args.out, selection[split], workers=args.workers, log=lambda m: print(m, flush=True),
                     shell=args.shell)
        kept, inside = shard_stats(args.out, split)
        print(f"{split}: {kept} of {len(selection[split])} creatures kept, inside share {inside:.3f}, "
              f"{(time.time() - began) / 60:.1f} min", flush=True)

if __name__ == "__main__":
    main()

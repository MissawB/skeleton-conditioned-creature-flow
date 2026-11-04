"""
Builds the occupancy cache of the per-joint field test (data/axl/build_fields.py): the first main train shards up to
2000 creatures, and the 120 evaluation and validation creatures of the test split. Existing shards are skipped.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.axl.build_fields import build_fields, load_fields, select_field_creatures

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--out", default="data/cache/axl_fields")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shell", action="store_true", help="tight near queries just beyond the thickened shell")
    parser.add_argument("--train-animals", type=int, default=0, help="add animals from later shards up to this many in the train set")
    args = parser.parse_args()
    began = time.time()
    selection = select_field_creatures(args.cache_dir, args.train_animals)
    for split in ("test", "train"):
        build_fields(split, args.cache_dir, args.out, selection[split], workers=args.workers, log=lambda m: print(m, flush=True),
                     shell=args.shell)
        entries = load_fields(args.out, split)
        inside = sum(int(e["occ"].sum()) for e in entries.values()) / max(sum(len(e["occ"]) for e in entries.values()), 1)
        print(f"{split}: {len(entries)} of {len(selection[split])} creatures kept, inside share {inside:.3f}, "
              f"{(time.time() - began) / 60:.1f} min", flush=True)

if __name__ == "__main__":
    main()

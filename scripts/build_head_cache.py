"""Builds the dense head cache of the face pass from the Articulation-XL mirror, one shard per main-cache shard (resumable)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.axl.build_heads import build_heads

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--cache", default="data/cache/axl")
    parser.add_argument("--out", default="data/cache/axl_heads")
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    start = time.time()

    def log(message):
        print(f"{message} (total {time.time() - start:.0f} s)", flush=True)

    build_heads(args.split, args.cache, args.out, num_points=args.points, workers=args.workers, log=log)

if __name__ == "__main__":
    main()

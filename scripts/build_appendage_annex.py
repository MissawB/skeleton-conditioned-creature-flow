"""
Writes <cache_dir>/<split>_appendages.npz: for each creature of the split, the joints added along its appendages
(data/axl/appendages.py) and the points now owned by them. The cache itself is not touched; AXLDataset(appendages=True)
applies the annex when it reads a creature.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

_ds = None

def annex_path(cache_dir: str, split: str) -> Path:
    return Path(cache_dir) / f"{split}_appendages.npz"

def _init(cache_dir, split, max_shards):
    global _ds
    from data.axl.dataset import AXLDataset
    _ds = AXLDataset(cache_dir, split, augment=False, max_shards=max_shards)

def _extend(args):
    i, kwargs = args
    from data.axl.appendages import extend_rig
    raw = _ds.deformed(i, np.random.default_rng(0), augment=False)
    out = extend_rig(raw["points"], raw["joints"], raw["parents"], **kwargs)
    n = len(raw["joints"])
    changed = np.where(out["point_joint"] >= 0)[0]
    return (out["joints"][n:].astype(np.float32), out["parents"][n:].astype(np.int64), changed, out["point_joint"][changed],
            len(raw["points"]), n)

def build_annex(cache_dir: str, split: str, workers: int = 1, max_shards=None, **kwargs) -> Path:
    from data.axl.dataset import AXLDataset
    uuids = AXLDataset(cache_dir, split, augment=False, max_shards=max_shards).uuids
    jobs = [(i, kwargs) for i in range(len(uuids))]
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(cache_dir, split, max_shards)) as pool:
            rows = pool.map(_extend, jobs, chunksize=16)
    else:
        _init(cache_dir, split, max_shards)
        rows = [_extend(j) for j in jobs]
    path = annex_path(cache_dir, split)
    # The point and joint counts each row was built on: a cache rebuilt with the same uuids but another layout is caught
    np.savez(path, uuids=uuids,
             base_points=np.array([r[4] for r in rows], np.int64), base_joints=np.array([r[5] for r in rows], np.int64),
             joint_offsets=np.concatenate([[0], np.cumsum([len(r[0]) for r in rows])]).astype(np.int64),
             joints=np.concatenate([r[0] for r in rows]) if rows else np.zeros((0, 3), np.float32),
             parents=np.concatenate([r[1] for r in rows]) if rows else np.zeros(0, np.int64),
             point_offsets=np.concatenate([[0], np.cumsum([len(r[2]) for r in rows])]).astype(np.int64),
             point_index=np.concatenate([r[2] for r in rows]).astype(np.int32) if rows else np.zeros(0, np.int32),
             point_joint=np.concatenate([r[3] for r in rows]).astype(np.int32) if rows else np.zeros(0, np.int32))
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-shards", type=int, default=None)
    args = parser.parse_args()
    began = time.time()
    path = build_annex(args.cache_dir, args.split, workers=args.workers, max_shards=args.max_shards)
    data = np.load(path)
    added = np.diff(data["joint_offsets"])
    print(f"{path}: {len(added)} creatures, {os.path.getsize(path) / 1e6:.1f} MB, {(time.time() - began) / 60:.1f} min | "
          f"joints added: median {np.median(added):.0f}, mean {added.mean():.1f}, max {added.max()}, "
          f"none for {np.mean(added == 0):.0%} of creatures")

if __name__ == "__main__":
    main()

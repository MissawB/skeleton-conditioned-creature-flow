"""
Real dense clouds of creatures of a split, in the layout of the data/cache/haze/kaggle058_<set>_8192.npz references
(real, indices, groups, uuids; no appendage_v1 "gen"), for scripts/eval_head_flow.py and scripts/head_code_flow.py to
measure heads on creatures other than the validation ones: §18 of reports/État de l'art têtes nettes.md measures the
head generator on training creatures, to tell whether it can draw sharp heads at all. Only creatures with code targets and
a head are drawn (seeded), each real cloud drawn as scripts/measure_haze.py draws them (appendage rig, oversample 4).
CPU, a few minutes.

Usage: python scripts/head_reference.py --split train --count 60 --targets-dir data/cache/axl_code_targets --out build/train_heads_8192.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

DENSE = 8192


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--targets-dir", default="data/cache/axl_code_targets")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.code_targets import load_targets
    from data.axl.dataset import AXLDataset
    ds = AXLDataset(args.cache_dir, args.split, num_points=DENSE, augment=False, appendages=True, oversample=4.0)
    targets = set(load_targets(args.targets_dir, args.split))
    pool = [i for i, u in enumerate(ds.uuids) if str(u) in targets]
    order = np.random.default_rng(args.seed).permutation(pool)
    chosen = []
    for i in order:
        if head_joint_mask(ds, int(i)).any():
            chosen.append(int(i))
            if len(chosen) == args.count:
                break
    reals = []
    for n, i in enumerate(chosen):
        np.random.seed(n)
        reals.append(ds[i]["points"].half().numpy())
    indices = np.array(chosen)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, real=np.stack(reals), indices=indices, groups=ds.groups[indices], uuids=ds.uuids[indices])
    print(f"{len(chosen)} {args.split} creatures with a head -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""
Plausibility of heads drawn from the skeleton alone (reports/Chiffrage têtes nettes squelette seul.md, option 0): a head
the skeleton does not fix cannot be asked to be the creature's own, only to look like some real head. For each creature
of saved clouds (scripts/eval_code_flow.py, scripts/eval_head_flow.py, scripts/head_retrieval.py), its head (as
scripts/head_code_flow.py cuts it) is compared with every real head of a library split, the creature itself left out:
the Chamfer to the nearest one, against the same for the creature's real head. A source is plausible when it is no
farther from the library than the real heads are. CPU, a few minutes per source once the library is built.

Usage: python scripts/head_plausibility.py --clouds build/local_head_retrieval/val.npz --sources retrouvé,cible
       --out build/local_head_retrieval/plausibility
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

POINTS = 512          # head points the Chamfers are taken on
MIN_HEAD, MAX_SHARE = 100, 0.6   # as scripts/head_code_flow.py


def _draw(points: np.ndarray, n: int = POINTS, seed: int = 0) -> np.ndarray:
    """n points of points, with repeats when it has fewer."""
    return points[np.random.default_rng(seed).choice(len(points), n, replace=len(points) < n)]


def chamfer_to(head: np.ndarray, library: np.ndarray, chunk: int = 256) -> np.ndarray:
    """(M,) symmetric Chamfer (sum of the two mean ways) of head (n,3) to each library head (M,n,3)."""
    g = torch.as_tensor(head, dtype=torch.float32)
    out = []
    for k in range(0, len(library), chunk):
        lib = torch.as_tensor(library[k:k + chunk], dtype=torch.float32)
        d = torch.cdist(g[None].expand(len(lib), -1, -1), lib)
        out.append(d.min(2).values.mean(1) + d.min(1).values.mean(1))
    return torch.cat(out).numpy()


def build_library(ds) -> dict:
    """{uuids, heads (M,POINTS,3) centred on their head top, groups} of the creatures of ds with a head."""
    from pipeline.head_measure import head_points, own_head_top, subtree
    from scripts.chimera_plates import skeleton_of
    uuids, heads, groups = [], [], []
    for i in range(len(ds)):
        try:
            np.random.seed(i)
            real = ds[i]["points"].numpy().astype(np.float32)
            skel = skeleton_of(ds, i)
            top = own_head_top(skel)
            head = head_points(real, skel.joints, skel.parents, subtree(skel.parents, top))
        except Exception:                # an odd rig: left out of the library
            continue
        if MIN_HEAD <= len(head) <= MAX_SHARE * len(real):
            uuids.append(str(ds.uuids[i]))
            heads.append(_draw(head - skel.joints[top].astype(np.float32), seed=1))
            groups.append(str(ds.groups[i]))
    return {"uuids": np.array(uuids), "heads": np.stack(heads).astype(np.float32), "groups": np.array(groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", required=True)
    parser.add_argument("--sources", required=True, help="sources of the clouds, by name")
    parser.add_argument("--reference", default="data/cache/haze/kaggle058_val_8192.npz", help="real clouds (and appendage_v1)")
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--library", default="build/head_library_test.npz", help="built on the split when missing")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from data.axl.dataset import AXLDataset
    from pipeline.head_measure import head_points, own_head_top, subtree
    from scripts.chimera_plates import skeleton_of

    ds = AXLDataset(args.cache_dir, args.split, num_points=8192, augment=False, appendages=True, oversample=4.0)
    if not os.path.exists(args.library):
        os.makedirs(os.path.dirname(args.library) or ".", exist_ok=True)
        np.savez(args.library, **build_library(ds))
    lib = np.load(args.library)
    lib_uuids, lib_heads = [str(u) for u in lib["uuids"]], lib["heads"]
    print(f"library: {len(lib_uuids)} real heads of {args.split}", flush=True)

    saved, reference = np.load(args.clouds), np.load(args.reference)
    uuids = [str(u) for u in saved["uuids"]]
    assert uuids == [str(u) for u in reference["uuids"]][:len(uuids)], "clouds and reference list different creatures"
    sources = [s for s in args.sources.split(",") if s]
    index_of = {str(u): k for k, u in enumerate(ds.uuids)}
    nearest = {s: {} for s in ["réel"] + sources}
    for n, u in enumerate(uuids):
        skel = skeleton_of(ds, index_of[u])
        top = own_head_top(skel)
        zone = subtree(skel.parents, top)
        real_cloud = reference["real"][n].astype(np.float32)
        real = head_points(real_cloud, skel.joints, skel.parents, zone)
        if len(real) < MIN_HEAD or len(real) > MAX_SHARE * len(real_cloud):
            continue
        centre = skel.joints[top].astype(np.float32)
        self_rows = [k for k, v in enumerate(lib_uuids) if v == u]
        for s in ["réel"] + sources:
            if s == "réel":
                pts = real
            elif s == "appendage_v1" and f"{s}_{n}" not in saved.files:
                pts = head_points(reference["gen"][n].astype(np.float32), skel.joints, skel.parents, zone)
            else:
                pts = head_points(saved[f"{s}_{n}"].astype(np.float32), skel.joints, skel.parents, zone)
            if len(pts) < 10:                        # no head at all
                nearest[s][u] = float("inf")
                continue
            d = chamfer_to(_draw(pts - centre, seed=0 if s != "réel" else 1), lib_heads)
            d[self_rows] = np.inf
            nearest[s][u] = float(d.min())
        print(f"{n + 1}/{len(uuids)} {u[:8]} " + " ".join(f"{s} {nearest[s][u]:.4f}" for s in nearest), flush=True)

    kept = list(nearest["réel"])
    real = np.array([nearest["réel"][u] for u in kept])
    threshold = float(np.quantile(real, 0.9))
    summary = {"creatures": len(kept), "library": len(lib_uuids), "threshold_real_q90": threshold}
    for s in nearest:
        v = np.array([nearest[s][u] for u in kept])
        row = {"nearest_median": float(np.median(v)), "nearest_q75": float(np.quantile(v, 0.75)),
               "within_real_q90": float((v <= threshold).mean()), "no_head": int(np.isinf(v).sum())}
        if s != "réel":
            gap = v - real
            row.update(gap_median=float(np.median(gap[np.isfinite(gap)])), worse_than_real=float((gap > 0).mean()))
        summary[s] = row
        print(f"{s:16s} plus proche {row['nearest_median']:.4f} | q75 {row['nearest_q75']:.4f} | "
              f"sous le q90 réel {row['within_real_q90']:.2f}" + (f" | écart {row['gap_median']:+.4f} | pire que réel "
              f"{row['worse_than_real']:.2f}" if s != "réel" else ""), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_creature": nearest}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

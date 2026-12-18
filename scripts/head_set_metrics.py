"""
Plausibility of heads drawn from the skeleton alone, measured against a library that shares no creature with the measured
ones (state of the art of 2026-12-17, step 2). scripts/head_plausibility.py compares each head with the test library,
where 52 of the 60 validation creatures sit (only the creature itself is left out), and the coverage and 1-NNA of
reports/plausibilite/plaus.py paired each generated head with the real head of its own creature, which flattered them.
Here, for each source of saved clouds:
- nearest: Chamfer of each head to the nearest real head of the train library (no validation creature in it), against
  the same for the creature's real head (median, q75, share under the real heads' q90, gap, share worse than real);
- set measures of PointFlow and LION against reference sets drawn from the train library, as many heads as measured, in
  the same animal / humanoid proportions, over several draws: COV (share of reference heads that are some generated
  head's nearest), MMD (mean over reference heads of the distance to the nearest generated head) and 1-NNA (accuracy of
  the leave-one-out nearest-neighbour classifier on both sets, 0.5 when they cannot be told apart). The validation
  creatures' real heads, measured the same way, give the level a perfect generator would reach.
Heads are cut as scripts/head_code_flow.py and scripts/head_plausibility.py cut them. Runs on CPU (GPU if present for
the Chamfers), the nearest-library part taking most of the time.

Usage: python scripts/head_set_metrics.py --run build/local_head_retrieval/v2/val.npz:cible=cible,retrouvé=retrouvé
       --run build/local_t15_full/val.npz:généré=code_flow --out build/local_head_sets/all
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

POINTS = 512
MIN_HEAD, MAX_SHARE = 100, 0.6       # as scripts/head_code_flow.py
REAL, APPENDAGE = "réel", "appendage_v1"


def draw(points: np.ndarray, n: int = POINTS, seed: int = 0) -> np.ndarray:
    """n points of points, with repeats when it has fewer (head_plausibility._draw)."""
    return points[np.random.default_rng(seed).choice(len(points), n, replace=len(points) < n)]


def chamfer_matrix(a: np.ndarray, b: np.ndarray, device: str = "cpu", chunk: int = 128) -> np.ndarray:
    """(len(a), len(b)) symmetric Chamfer (sum of the two mean ways) between point sets a (N,n,3) and b (M,n,3)."""
    import torch
    out = np.empty((len(a), len(b)), np.float32)
    bt = torch.as_tensor(np.asarray(b, np.float32), device=device)
    for i, x in enumerate(np.asarray(a, np.float32)):
        g = torch.as_tensor(x, device=device)
        for k in range(0, len(bt), chunk):
            lib = bt[k:k + chunk]
            d = torch.cdist(g[None].expand(len(lib), -1, -1), lib)
            out[i, k:k + chunk] = (d.min(2).values.mean(1) + d.min(1).values.mean(1)).cpu().numpy()
    return out


def set_metrics(d_gr: np.ndarray, d_gg: np.ndarray, d_rr: np.ndarray) -> dict:
    """COV, MMD and 1-NNA from the generated-to-reference (G,R), generated (G,G) and reference (R,R) distance matrices."""
    d_gg, d_rr = d_gg.astype(np.float64).copy(), d_rr.astype(np.float64).copy()
    np.fill_diagonal(d_gg, np.inf)
    np.fill_diagonal(d_rr, np.inf)
    cov = len(set(d_gr.argmin(1).tolist())) / d_gr.shape[1]
    mmd = float(d_gr.min(0).mean())
    right_g = (d_gg.min(1) < d_gr.min(1)).sum()          # a generated head whose nearest is generated
    right_r = (d_rr.min(1) < d_gr.min(0)).sum()          # a reference head whose nearest is a reference one
    return {"cov": float(cov), "mmd": mmd, "nna": float((right_g + right_r) / (d_gr.shape[0] + d_gr.shape[1]))}


def stratified_draws(groups: np.ndarray, want: dict, draws: int, seed: int = 0) -> list:
    """draws index arrays into groups, each with want[g] rows of every group g, without repeats inside a draw."""
    rng = np.random.default_rng(seed)
    pools = {g: np.flatnonzero(groups == g) for g in want}
    return [np.concatenate([rng.choice(pools[g], n, replace=False) for g, n in want.items() if n]) for _ in range(draws)]


def nearest_summary(nearest: np.ndarray, real: np.ndarray) -> dict:
    """nearest-library statistics of a source (inf = no head), against the real heads' nearest distances."""
    threshold = float(np.quantile(real, 0.9))
    gap = nearest - real
    finite = np.isfinite(gap)
    return {"nearest_median": float(np.median(nearest)), "nearest_q75": float(np.quantile(nearest, 0.75)),
            "within_real_q90": float((nearest <= threshold).mean()), "no_head": int((~np.isfinite(nearest)).sum()),
            "gap_median": float(np.median(gap[finite])) if finite.any() else float("nan"),
            "worse_than_real": float((gap > 0).mean())}


def parse_run(spec: str) -> tuple:
    """'path:source=label,source=label' -> (path, {source: label}); a source without '=' is its own label."""
    path, _, names = spec.rpartition(":")
    if not path or len(path) == 1:                       # a Windows drive letter only: no source list
        raise ValueError(f"--run {spec!r}: expected path:source=label,...")
    pairs = [n.split("=", 1) if "=" in n else (n, n) for n in names.split(",") if n]
    return path, {s: l for s, l in pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="path:source=label,... (repeat for several files)")
    parser.add_argument("--reference", default="data/cache/haze/kaggle058_val_8192.npz", help="real clouds (and appendage_v1)")
    parser.add_argument("--library", default="build/local_head_retrieval/head_library_train.npz")
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--split", default="test", help="split of the measured creatures")
    parser.add_argument("--target", default="", help="label whose head zone must hold --min-target-head points (e.g. cible)")
    parser.add_argument("--min-target-head", type=int, default=MIN_HEAD)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import torch
    from data.axl.dataset import AXLDataset
    from pipeline.head_measure import head_points, own_head_top, subtree
    from scripts.chimera_plates import skeleton_of
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lib = np.load(args.library)
    lib_uuids, lib_heads, lib_groups = [str(u) for u in lib["uuids"]], lib["heads"], np.array([str(g) for g in lib["groups"]])
    reference = np.load(args.reference)
    ref_index = {str(u): n for n, u in enumerate(reference["uuids"])}
    ds = AXLDataset(args.cache_dir, args.split, num_points=8192, augment=False, appendages=True, oversample=4.0)
    index_of = {str(u): k for k, u in enumerate(ds.uuids)}
    overlap = set(lib_uuids) & set(ref_index)
    print(f"library: {len(lib_uuids)} heads, {len(overlap)} of them among the measured creatures; device {device}", flush=True)

    runs = [parse_run(s) for s in args.run]
    files = {path: np.load(path) for path, _ in runs}
    labels = [REAL] + [l for _, names in runs for l in names.values()]
    assert len(set(labels)) == len(labels), f"labels must differ: {labels}"
    common = set(ref_index)
    for path, _ in runs:
        common &= {str(u) for u in files[path]["uuids"]}
    heads = {l: {} for l in labels}
    groups, excluded = {}, {}
    for u in sorted(common, key=lambda v: ref_index[v]):
        skel = skeleton_of(ds, index_of[u])
        top = own_head_top(skel)
        zone = subtree(skel.parents, top)
        centre = skel.joints[top].astype(np.float32)
        cut = lambda cloud: head_points(np.asarray(cloud, np.float32), skel.joints, skel.parents, zone)
        real_cloud = reference["real"][ref_index[u]]
        real = cut(real_cloud)
        if len(real) < MIN_HEAD or len(real) > MAX_SHARE * len(real_cloud):
            continue
        row = {REAL: draw(real - centre, seed=1)}
        for path, names in runs:
            saved = files[path]
            n = [str(v) for v in saved["uuids"]].index(u)
            for source, label in names.items():
                cloud = reference["gen"][ref_index[u]] if source == APPENDAGE and f"{source}_{n}" not in saved.files \
                    else saved[f"{source}_{n}"]
                pts = cut(cloud)
                if label == args.target and len(pts) < args.min_target_head:
                    excluded[u] = int(len(pts))
                row[label] = draw(pts - centre) if len(pts) >= 10 else None
        if u in excluded:
            continue
        for label, h in row.items():
            heads[label][u] = h
        groups[u] = str(ds.groups[index_of[u]])
    kept = list(groups)
    print(f"{len(kept)} creatures measured, {len(excluded)} left out for an empty {args.target} head", flush=True)

    nearest = {}
    for label in labels:
        values = []
        for u in kept:
            h = heads[label][u]
            if h is None:
                values.append(np.inf)
                continue
            d = chamfer_matrix(h[None], lib_heads, device)[0]
            d[[k for k, v in enumerate(lib_uuids) if v == u]] = np.inf
            values.append(float(d.min()))
        nearest[label] = np.array(values)
        print(f"{label}: nearest median {np.median(nearest[label]):.4f}", flush=True)

    want = {g: sum(1 for u in kept if groups[u] == g) for g in sorted(set(groups.values()))}
    draws = stratified_draws(lib_groups, want, args.draws)
    summary = {"creatures": len(kept), "excluded_empty_target": excluded, "library": len(lib_uuids),
               "library_overlap": len(overlap), "groups": want, "draws": args.draws}
    for label in labels:
        present = [u for u in kept if heads[label][u] is not None]
        g = np.stack([heads[label][u] for u in present])
        d_gg = chamfer_matrix(g, g, device)
        per_draw = []
        for idx in draws:
            r = lib_heads[idx]
            per_draw.append(set_metrics(chamfer_matrix(g, r, device), d_gg, chamfer_matrix(r, r, device)))
        row = nearest_summary(nearest[label], nearest[REAL]) if label != REAL else \
            {"nearest_median": float(np.median(nearest[REAL])), "nearest_q75": float(np.quantile(nearest[REAL], 0.75))}
        for key in ("cov", "mmd", "nna"):
            v = np.array([p[key] for p in per_draw])
            row[key], row[f"{key}_std"] = float(v.mean()), float(v.std())
        row["heads"] = len(present)
        summary[label] = row
        print(label, json.dumps(row, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "nearest": {l: dict(zip(kept, map(float, v))) for l, v in nearest.items()}},
                  f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

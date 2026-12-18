"""
Is the bone code generator's ceiling a property of the latent space it is asked to draw (reports/État de l'art têtes
nettes.md, §46; state of the art of 2026-12-17)? Measured on the code targets alone, in the flow's normalised space, with
no generator and no decoding, so on CPU:

- spectrum: the velocity irreducible variance of a Gaussian fitted to the targets (Diffusing in the Right Space,
  arXiv 2606.03578): with x1 ~ N(mu, Sigma) and t uniform, I = pi/2 sum_i sqrt(lambda_i). In the normalised space
  every dimension has variance 1, so it is reported as mean_i sqrt(lambda_i), 1 for independent dimensions and lower
  the more the targets lie on few directions; with the participation ratio (sum lambda)^2 / sum lambda^2, the number
  of directions the targets really use.
- anchor order: each joint's anchors are taken by farthest point sampling (models.bone_fields.farthest_points), and
  the generator gives anchor k the k-th token with independent noise. Two joints with nearly the same anchors in
  another order are then far apart as targets, though the decoder, which reads anchors as a set, sees the same shape:
  for each sampled joint, among its nearest joints by anchor positions, the distance in rank order against the
  distance after the best matching of anchors (Hungarian, on positions), and how often that matching is not the
  identity. A big gap is a crossing of trajectories that no conditioning can remove; a canonical order or an
  optimal-transport coupling of the anchors within each joint would.
Each measure is given for all joints and for the head joints alone (data.axl.code_dataset.head_joint_mask).

--surface (§46, second test): neighbours chosen on each joint's own surface points (the points it owns, in its frame,
as the auto-encoder reads them: data.axl.head_code_dataset.local_clouds), by Chamfer distance, instead of on its 8 anchor
positions. For each sampled joint, its k nearest joints by surface and k joints drawn at random: their Chamfer, and their
anchor latents' distance in rank order and after matching. If the latents of surface neighbours are hardly nearer than
those of random joints, the latent space is not smooth in the shape it encodes.

Usage: python scripts/latent_probe.py --out build/local_latent_probe/t15_train [--surface]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import linear_sum_assignment

PARTS = ("codes", "positions", "latents")
MISSING = 100.0      # an anchor this far from its joint is a missing one (models.bone_fields.FAR_ANCHOR)


def standardise(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """values (..., D) in the flow's normalised space, per dimension."""
    return (np.asarray(values, np.float64) - mean) / std


def spectrum(x: np.ndarray) -> dict:
    """
    x (N,D) normalised samples. viv: mean_i sqrt(lambda_i) of their covariance (the Gaussian VIV over pi/2 D);
    participation: (sum lambda)^2 / sum lambda^2; dims: D.
    """
    x = np.asarray(x, np.float64)
    lam = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0, None)
    return {"viv": float(np.sqrt(lam).mean()), "participation": float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-12)),
            "dims": int(x.shape[1]), "samples": int(x.shape[0])}


def match_anchors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """perm (A,): b[perm] is b's anchors in the order that best fits a's, by squared distance of positions (A,3)."""
    cost = ((a[:, None] - b[None]) ** 2).sum(-1)
    rows, cols = linear_sum_assignment(cost)
    return cols[np.argsort(rows)]


def set_key(positions: np.ndarray) -> np.ndarray:
    """an order-free summary of a joint's anchor positions (A,3): their mean and sorted distances to it, to preselect."""
    c = positions.mean(0)
    return np.concatenate([c, np.sort(np.linalg.norm(positions - c, axis=1))])


def order_gap(positions: np.ndarray, latents: np.ndarray, picks: np.ndarray, k: int = 5, candidates: int = 30) -> dict:
    """
    positions (N,A,3), latents (N,A,D), both normalised; for each row in picks, its k nearest other rows by matched anchor
    positions among the candidates nearest by set_key. Returns the means over all (row, neighbour) pairs of the root
    mean square distance in rank order and after matching, for positions and latents, and the share of pairs whose
    matching is not the identity.
    """
    keys = np.stack([set_key(p) for p in positions])
    out = {f"{part}_{how}": [] for part in ("positions", "latents") for how in ("rank", "matched")}
    out["swapped"] = []
    for i in picks:
        d = ((keys - keys[i]) ** 2).sum(1)
        d[i] = np.inf
        near = np.argsort(d)[:candidates]
        pairs = []
        for j in near:
            perm = match_anchors(positions[i], positions[j])
            pairs.append((np.sqrt(((positions[i] - positions[j][perm]) ** 2).sum(-1).mean()), j, perm))
        for _, j, perm in sorted(pairs, key=lambda p: p[0])[:k]:
            rms = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(-1).mean()))
            out["positions_rank"].append(rms(positions[i], positions[j]))
            out["positions_matched"].append(rms(positions[i], positions[j][perm]))
            out["latents_rank"].append(rms(latents[i], latents[j]))
            out["latents_matched"].append(rms(latents[i], latents[j][perm]))
            out["swapped"].append(float((perm != np.arange(len(perm))).any()))
    return {key: float(np.mean(v)) for key, v in out.items()} | {"pairs": len(out["swapped"])}


def aligned_to_template(positions: np.ndarray, latents: np.ndarray, rounds: int = 5) -> tuple:
    """
    (positions, latents) with each joint's anchors reordered to best fit a common template, itself the mean of the
    reordered joints, refined over rounds (a generalised assignment, like generalised Procrustes for orders).
    """
    pos, lat = positions.copy(), latents.copy()
    for _ in range(rounds):
        template = pos.mean(0)
        for n in range(len(pos)):
            perm = match_anchors(template, pos[n])
            pos[n], lat[n] = pos[n][perm], lat[n][perm]
    return pos, lat


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """symmetric mean nearest-point distance between point sets a (n,3) and b (m,3)."""
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return float(0.5 * (d.min(1).mean() + d.min(0).mean()))


def surface_key(points: np.ndarray) -> np.ndarray:
    """an order-free summary of a point set (n,3) to preselect neighbours: mean, std per axis, radial quantiles."""
    c = points.mean(0)
    r = np.linalg.norm(points - c, axis=1)
    return np.concatenate([c, points.std(0), np.quantile(r, [0.1, 0.3, 0.5, 0.7, 0.9])])


def surface_gap(clouds: list, positions: np.ndarray, latents: np.ndarray, picks: np.ndarray, rng: np.random.Generator,
                k: int = 5, candidates: int = 40) -> dict:
    """
    clouds: N point sets (n_i,3) in their joint's frame; positions (N,A,3), latents (N,A,D) normalised. For each row of
    picks, its k nearest rows by Chamfer of clouds among the candidates nearest by surface_key, and k random rows. Means
    of the Chamfer and of the latent distance (rank order and matched anchors) for both, their ratios, and the Spearman
    correlation of Chamfer and matched latent distance over all those pairs.
    """
    keys = np.stack([surface_key(c) for c in clouds])
    keys = (keys - keys.mean(0)) / np.maximum(keys.std(0), 1e-9)
    rms = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(-1).mean()))
    rows = {"near": [], "random": []}
    for i in picks:
        d = ((keys - keys[i]) ** 2).sum(1)
        d[i] = np.inf
        cand = np.argsort(d)[:candidates]
        cham = np.array([chamfer(clouds[i], clouds[j]) for j in cand])
        others = rng.choice(np.delete(np.arange(len(clouds)), i), k, replace=False)
        for kind, js in (("near", cand[np.argsort(cham)[:k]]), ("random", others)):
            for j in js:
                perm = match_anchors(positions[i], positions[j])
                rows[kind].append((chamfer(clouds[i], clouds[j]), rms(latents[i], latents[j]),
                                   rms(latents[i], latents[j][perm]), rms(positions[i], positions[j][perm])))
    out = {}
    for kind, v in rows.items():
        v = np.array(v)
        out[kind] = {"chamfer": float(v[:, 0].mean()), "latents_rank": float(v[:, 1].mean()),
                     "latents_matched": float(v[:, 2].mean()), "positions_matched": float(v[:, 3].mean()), "pairs": len(v)}
    for key in ("chamfer", "latents_rank", "latents_matched", "positions_matched"):
        out[f"ratio_{key}"] = out["near"][key] / max(out["random"][key], 1e-12)
    both = np.array(rows["near"] + rows["random"])
    rank = lambda x: np.argsort(np.argsort(x))
    out["spearman_chamfer_latents"] = float(np.corrcoef(rank(both[:, 0]), rank(both[:, 2]))[0, 1])
    return out


def joint_rows(targets: dict, uuids: list, heads: dict) -> dict:
    """{part: (N, ...) rows of all joints with all their anchors present}, and "head" (N,) bool, over uuids."""
    rows = {p: [] for p in PARTS}
    head = []
    for u in uuids:
        t = targets[u]
        ok = np.abs(np.asarray(t["positions"], np.float32)).max(axis=(1, 2)) < MISSING
        for p in PARTS:
            rows[p].append(np.asarray(t[p], np.float32)[ok])
        head.append(heads.get(u, np.zeros(len(ok), bool))[ok])
    return {p: np.concatenate(v) for p, v in rows.items()} | {"head": np.concatenate(head)}


def probe(rows: dict, stats: dict, picks: int, seed: int = 0) -> dict:
    """every measure, for all joints and head joints, on rows from joint_rows and the flow's stats (normalize_stats)."""
    rng = np.random.default_rng(seed)
    norm = {p: standardise(rows[p], stats[f"{p}_mean"], stats[f"{p}_std"]) for p in PARTS}
    out = {}
    for name, mask in (("all", np.ones(len(rows["head"]), bool)), ("head", rows["head"])):
        if mask.sum() < 10:
            continue
        idx = np.flatnonzero(mask)
        N, A = len(idx), norm["positions"].shape[1]
        flat_anchors = lambda pos, lat: np.concatenate([pos.reshape(N, -1), lat.reshape(N, -1)], 1)
        pos, lat = norm["positions"][idx], norm["latents"][idx]
        res = {"joints": int(N), "codes": spectrum(norm["codes"][idx]), "anchors_rank": spectrum(flat_anchors(pos, lat))}
        sub = idx if N <= 4000 else rng.choice(idx, 4000, replace=False)   # the template rounds are N x rounds assignments
        pos_s, lat_s = norm["positions"][sub], norm["latents"][sub]
        a_pos, a_lat = aligned_to_template(pos_s, lat_s)
        n = len(sub)
        res["anchors_rank_subset"] = spectrum(np.concatenate([pos_s.reshape(n, -1), lat_s.reshape(n, -1)], 1))
        res["anchors_aligned_subset"] = spectrum(np.concatenate([a_pos.reshape(n, -1), a_lat.reshape(n, -1)], 1))
        res["per_anchor"] = spectrum(np.concatenate([pos, lat], -1).reshape(N * A, -1))
        res["order_gap"] = order_gap(pos, lat, rng.choice(N, min(picks, N), replace=False))
        out[name] = res
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--targets-dir", default="data/cache/axl_code_targets_t15_full")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0, help="first creatures only (a dry run)")
    parser.add_argument("--picks", type=int, default=500, help="joints whose nearest neighbours are matched")
    parser.add_argument("--surface", action="store_true", help="neighbours by each joint's own surface points (surface_gap)")
    parser.add_argument("--max-joints", type=int, default=30000, help="--surface: joints kept besides the head joints")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.code_targets import load_targets
    from data.axl.dataset import AXLDataset
    from models.bone_code_flow import normalize_stats

    targets = load_targets(args.targets_dir, args.split)
    stats = normalize_stats(targets)       # the stats the generator is trained with
    ds = AXLDataset(args.cache_dir, args.split, augment=False, appendages=True)
    index_of = {str(u): k for k, u in enumerate(ds.uuids)}
    uuids = [u for u in sorted(targets) if u in index_of][:args.limit or None]
    heads = {}
    for u in uuids:
        mask = head_joint_mask(ds, index_of[u])
        if len(mask) == len(targets[u]["codes"]):
            heads[u] = mask
    if args.surface:
        return surface_main(args, targets, stats, ds, index_of, uuids, heads)
    rows = joint_rows(targets, uuids, heads)
    print(f"{len(uuids)} creatures, {len(rows['head'])} joints with all anchors, {int(rows['head'].sum())} head joints",
          flush=True)
    result = {"creatures": len(uuids), "targets_dir": args.targets_dir, "split": args.split} | probe(rows, stats, args.picks)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


def surface_main(args, targets, stats, ds, index_of, uuids, heads):
    """--surface: every head joint and up to --max-joints others, with their own points, then surface_gap on each set."""
    from data.axl.head_code_dataset import local_clouds
    rng = np.random.default_rng(0)
    total = sum(int((np.abs(np.asarray(targets[u]["positions"], np.float32)).max(axis=(1, 2)) < MISSING).sum()) for u in uuids)
    keep_other = min(1.0, args.max_joints / max(total, 1))
    clouds, pos, lat, head = [], [], [], []
    for n, u in enumerate(uuids):
        t, i = targets[u], index_of[u]
        raw = ds.deformed(i, np.random.default_rng(n), augment=False)
        if len(raw["joints"]) != len(t["codes"]):
            continue
        ok = np.abs(np.asarray(t["positions"], np.float32)).max(axis=(1, 2)) < MISSING
        h = heads.get(u, np.zeros(len(ok), bool))
        index = np.flatnonzero(ok & (h | (rng.random(len(ok)) < keep_other)))
        if not len(index):
            continue
        local, count = local_clouds(raw["points"], ds.owners(i), raw["joints"], raw["parents"], index, rng)
        for m, j in enumerate(index):
            if count[m] >= 16:
                clouds.append(local[m, :count[m]])
                pos.append(t["positions"][j])
                lat.append(t["latents"][j])
                head.append(bool(h[j]))
        if (n + 1) % 500 == 0:
            print(f"{n + 1}/{len(uuids)} creatures, {len(clouds)} joints", flush=True)
    pos = standardise(np.stack(pos), stats["positions_mean"], stats["positions_std"])
    lat = standardise(np.stack(lat), stats["latents_mean"], stats["latents_std"])
    head = np.array(head)
    result = {"creatures": len(uuids), "targets_dir": args.targets_dir, "split": args.split, "mode": "surface"}
    for name, mask in (("all", np.ones(len(head), bool)), ("head", head)):
        idx = np.flatnonzero(mask)
        if len(idx) < 10:
            continue
        sub = [clouds[j] for j in idx]
        picks = rng.choice(len(idx), min(args.picks, len(idx)), replace=False)
        result[name] = {"joints": int(len(idx))} | surface_gap(sub, pos[idx], lat[idx], picks, rng)
        print(name, json.dumps(result[name]), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

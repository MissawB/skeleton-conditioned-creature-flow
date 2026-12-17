"""
Heads of the bone code generator (reports/État de l'art têtes nettes.md, experiment E1), read from clouds already saved by
scripts/eval_code_flow.py: for each validation creature, the points nearest to its head bones (pipeline.head_measure) in the
generated cloud, the cloud of its targets, the control without shape code and appendage_v1, each against the real head.
Writes Chamfer and one-way distances, haze and lost shares, lumps, head recognition among the real heads, and a zoomed plate.
CPU only, no model is run.

Usage: python scripts/head_code_flow.py --clouds build/local_t15_full/val.npz --reference data/cache/haze/kaggle058_val_8192.npz
       --out build/local_heads_code_flow/val
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.spatial import cKDTree
from pipeline.head_measure import subtree  # noqa: F401  (re-exported for the tests)

SOURCES = ("généré", "cible", "sans_z", "appendage_v1")
SCORE_POINTS = 4096      # head points kept for the distances, as in scripts/head_plates.py
PIECE_POINTS = 1024      # head points the lumps are counted on (scripts/head_plates.py)
RECOGNITION_POINTS = 1024
HAZE, LOST = 0.02, 0.03  # a generated point beyond HAZE of the real head is haze; a real point beyond LOST is lost


def source_keys(keys, source: str) -> list:
    """Keys of the clouds of a source, numbered exactly source_N: "retrouvé" must not count the keys of "retrouvé_auto"."""
    pattern = re.compile(rf"{re.escape(source)}_\d+")
    return [k for k in keys if pattern.fullmatch(k)]


def _subsample(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    return points if len(points) <= n else points[np.random.default_rng(seed).choice(len(points), n, replace=False)]


def head_scores(gen: np.ndarray, real: np.ndarray) -> dict:
    """Distances between a generated head and the real one: symmetric Chamfer (sum of the two mean ways, as
    scripts/parts_plates.chamfer), median of each way, share of generated points beyond HAZE and of real points beyond LOST."""
    g, r = _subsample(gen, SCORE_POINTS), _subsample(real, SCORE_POINTS, 1)
    to_real = cKDTree(r).query(g)[0]
    to_gen = cKDTree(g).query(r)[0]
    return {"chamfer": float(to_real.mean() + to_gen.mean()), "gen_to_real": float(np.median(to_real)),
            "real_to_gen": float(np.median(to_gen)), "out>0.02": float((to_real > HAZE).mean()),
            "lost>0.03": float((to_gen > LOST).mean())}


def thickness(points: np.ndarray, k: int = 16) -> float:
    """Median over the points of the spread of their k nearest neighbours along its thinnest axis (square root of the
    smallest eigenvalue of their covariance): near 0 on a thin surface, the depth of the layer on a haze, right or wrong
    shape alike. Compare clouds of equal density only."""
    pts = _subsample(points, SCORE_POINTS)
    if len(pts) <= k:
        return float("nan")
    near = pts[cKDTree(pts).query(pts, k=k)[1]]
    near = near - near.mean(axis=1, keepdims=True)
    smallest = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", near, near) / k)[:, 0]
    return float(np.median(np.sqrt(np.clip(smallest, 0, None))))


def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def head_recognition(gens: list, reals: list) -> float:
    """Share of generated heads whose nearest real head (Chamfer) is their own; heads are given already centred."""
    reals = [_subsample(r, RECOGNITION_POINTS, 1) for r in reals]
    hits = [int(np.argmin([_chamfer(_subsample(g, RECOGNITION_POINTS), r) for r in reals]) == k) for k, g in enumerate(gens)]
    return float(np.mean(hits))


def _summary(rows: list) -> dict:
    keys = rows[0].keys()
    return {k: float(np.nanmedian([r[k] for r in rows])) if k != "pieces" else float(np.mean([r[k] for r in rows])) for k in keys}


def _plate(rows: list, path: str, names: tuple):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    views = ((2, 1, "profil"), (0, 1, "face"))
    fig, axes = plt.subplots(len(rows), 2 * len(names), figsize=(2 * 2 * len(names), 2.1 * len(rows)), squeeze=False)
    for r, (title, center, heads) in enumerate(rows):
        span = max(float(np.abs(heads["réel"] - center).max()), 1e-3) * 1.1
        for c, name in enumerate(names):
            pts = heads.get(name)
            for v, (a, b, view) in enumerate(views):
                ax = axes[r, 2 * c + v]
                if pts is not None and len(pts):
                    ax.scatter(pts[:, a], pts[:, b], s=0.4, c="k", linewidths=0)
                ax.set_xlim(center[a] - span, center[a] + span); ax.set_ylim(center[b] - span, center[b] + span)
                ax.set_aspect("equal"); ax.axis("off")
                ax.set_title(f"{title} · {name} · {view}" if c == 0 and v == 0 else f"{name} · {view}", fontsize=6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", default="build/local_t15_full/val.npz", help="saved clouds of scripts/eval_code_flow.py")
    parser.add_argument("--reference", default="data/cache/haze/kaggle058_val_8192.npz", help="real clouds and appendage_v1")
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--split", default="test", help="split of the creatures (train: scripts/head_reference.py, §18)")
    parser.add_argument("--min-head", type=int, default=100, help="fewest real head points for a creature to count")
    parser.add_argument("--max-head-share", type=float, default=0.6, help="a head holding more of the creature is its body")
    parser.add_argument("--sources", default=",".join(SOURCES), help="sources to measure, by name in the clouds (scripts/head_code_noise.py)")
    parser.add_argument("--plate-rows", type=int, default=12)
    parser.add_argument("--out", default="build/local_heads_code_flow/val")
    args = parser.parse_args()
    from data.axl.dataset import AXLDataset
    from pipeline.head_measure import head_points, own_head_top, pieces
    from scripts.chimera_plates import skeleton_of

    saved = np.load(args.clouds)
    reference = np.load(args.reference)
    uuids = [str(u) for u in saved["uuids"]]
    assert uuids == [str(u) for u in reference["uuids"]], "saved clouds and reference list different creatures"
    # a source counts only when every creature has its cloud (eval_code_flow numbers each source's clouds on its own)
    # appendage_v1 counts only when the reference holds its clouds (the kaggle058 sets, not scripts/head_reference.py)
    sources = tuple(s for s in args.sources.split(",") if (s == "appendage_v1" and "gen" in reference.files) or len(source_keys(saved.keys(), s)) == len(uuids))
    ds = AXLDataset(args.cache_dir, args.split, augment=False, appendages=True)
    index = {str(u): k for k, u in enumerate(ds.uuids)}

    scores = {s: [] for s in sources}
    centred = {s: [] for s in ("réel",) + sources}
    kept, skipped, plate = [], {}, []
    for n, u in enumerate(uuids):
        skel = skeleton_of(ds, index[u])
        top = own_head_top(skel)
        zone = subtree(skel.parents, top)
        real_cloud = reference["real"][n].astype(np.float32)
        real = head_points(real_cloud, skel.joints, skel.parents, zone)
        if len(real) < args.min_head or len(real) > args.max_head_share * len(real_cloud):
            skipped[u] = f"{len(real)} real head points of {len(real_cloud)}"
            continue
        clouds = {s: saved.get(f"{s}_{n}") for s in sources}
        clouds["appendage_v1"] = reference["gen"][n].astype(np.float32) if "gen" in reference.files else None
        heads = {"réel": real}
        for s in sources:
            cloud = clouds[s]
            pts = head_points(cloud, skel.joints, skel.parents, zone) if cloud is not None else np.zeros((0, 3), np.float32)
            heads[s] = pts
            if len(pts) < 10:            # no head at all: as far as the haze can be
                scores[s].append({"chamfer": np.inf, "gen_to_real": np.inf, "real_to_gen": np.inf, "out>0.02": 1.0,
                                  "lost>0.03": 1.0, "pieces": 0, "thickness": np.nan})
                continue
            scores[s].append(dict(head_scores(pts, real), pieces=pieces(_subsample(pts, PIECE_POINTS)), thickness=thickness(pts)))
        center = skel.joints[top].astype(np.float32)
        for s, pts in heads.items():
            centred[s].append(pts - center if len(pts) else np.zeros((1, 3), np.float32))
        kept.append({"uuid": u, "group": str(reference["groups"][n]), "head_points": int(len(real)),
                     "pieces_real": pieces(_subsample(real, PIECE_POINTS)), "thickness_real": thickness(real),
                     **{s: {k: (None if not np.isfinite(v) else round(float(v), 4)) for k, v in scores[s][-1].items()} for s in sources}})
        if len(plate) < args.plate_rows:
            plate.append((f"{reference['groups'][n]} {u[:8]}", center, heads))
        print(f"{n + 1}/{len(uuids)} {u[:8]} {len(real)} head points", flush=True)

    results = {"creatures": len(kept), "skipped": skipped,
               "pieces_real": float(np.mean([k["pieces_real"] for k in kept])),
               "thickness_real": float(np.nanmedian([k["thickness_real"] for k in kept])),
               "summary": {s: dict(_summary(scores[s]), recognition=head_recognition(centred[s], centred["réel"])) for s in sources},
               "per_creature": kept}
    for s, v in results["summary"].items():
        print(f"{s:12s} chamfer {v['chamfer']:.4f} | gen->réel {v['gen_to_real']:.4f} | >0.02 {v['out>0.02']:.3f} | "
              f"réel->gen {v['real_to_gen']:.4f} | perdu>0.03 {v['lost>0.03']:.3f} | morceaux {v['pieces']:.2f} | "
              f"épaisseur {v['thickness']:.4f} | reconnaissance {v['recognition']:.3f}", flush=True)
    print(f"{len(kept)} créatures, {len(skipped)} écartées, morceaux des vraies têtes {results['pieces_real']:.2f}, épaisseur {results['thickness_real']:.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    _plate(plate, f"{args.out}.png", ("réel",) + sources)
    print(f"Planche : {args.out}.png", flush=True)


if __name__ == "__main__":
    main()

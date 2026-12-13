"""
What the lumps of the head measure (pipeline.head_measure.pieces) are made of, on the head clouds a head_plates.py run
saved (<out>_heads.npz), without decoding anything: for each cloud, the lumps counted as the report counts them (on
PIECE_POINTS points), the lumps on all its points, and for every lump but the largest, its share of the points and its
gap to the largest one in median spacings of the whole cloud. A lump standing a few spacings away is a part the
subsample or the link threshold cut off; one standing far away is an island of the extraction.

Usage: python scripts/head_islands.py build/kaggle_e11/out/out/own/heads_heads.npz --out build/local_face/islands
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pipeline.head_measure import LINK, MIN_PIECE, pieces

NEAR = 10.0          # a lump within this many median spacings of the largest one is a cut-off part, not an island


def lumps(points: np.ndarray, link: float = LINK, min_share: float = MIN_PIECE) -> list:
    """(share, gap) of every lump of at least min_share of the points, largest first; gap in median spacings to the
    largest lump (0 for it), points closer than link median spacings joined, as pieces() joins them."""
    if len(points) < 2:
        return [(1.0, 0.0)] if len(points) else []
    tree = cKDTree(points)
    spacing = max(float(np.median(tree.query(points, k=2)[0][:, 1])), 1e-9)
    pairs = tree.query_pairs(link * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    kept = [int(c) for c in np.argsort(-sizes) if sizes[c] >= min_share * len(points)]
    if not kept:
        return []
    main = cKDTree(points[labels == kept[0]])
    out = []
    for c in kept:
        gap = 0.0 if c == kept[0] else float(main.query(points[labels == c])[0].min()) / spacing
        out.append((round(float(sizes[c]) / len(points), 4), round(gap, 2)))
    return out


def kind_of(key: str) -> str:
    """parent, direct or the method named after the weights in a key of the npz (e.g. 0d5858a8_80-20_face_field_own)."""
    rest = key.split("_", 1)[1]
    if rest.startswith("parent"):
        return "parent"
    return rest.split("_", 1)[1] if "_" in rest else rest


def main():
    from scripts.head_plates import PIECE_POINTS, _subsample
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heads", help="a head_plates.py <out>_heads.npz")
    parser.add_argument("--out", required=True, help="prefix of the .json output")
    args = parser.parse_args()
    clouds = np.load(args.heads)
    rows = []
    for key in clouds.files:
        pts = clouds[key]
        if len(pts) < 10:
            continue
        found = lumps(pts)
        rows.append({"key": key, "kind": kind_of(key), "points": int(len(pts)),
                     "pieces_subsampled": pieces(_subsample(pts, PIECE_POINTS)), "pieces_full": len(found),
                     "lumps": found})
    summary = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        others = [g for r in rs for _, g in r["lumps"][1:]]
        shares = [s for r in rs for s, _ in r["lumps"][1:]]
        summary[kind] = {
            "clouds": len(rs),
            "mean_pieces_subsampled": round(float(np.mean([r["pieces_subsampled"] for r in rs])), 2),
            "mean_pieces_full": round(float(np.mean([r["pieces_full"] for r in rs])), 2),
            "one_piece_full": f"{sum(r['pieces_full'] == 1 for r in rs)}/{len(rs)}",
            "secondary_lumps": len(others),
            "near_share": round(float(np.mean([g <= NEAR for g in others])), 3) if others else None,
            "median_gap": round(float(np.median(others)), 2) if others else None,
            "median_secondary_share": round(float(np.median(shares)), 4) if shares else None,
            "mean_main_share": round(float(np.mean([r["lumps"][0][0] for r in rs if r["lumps"]])), 3),
        }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "clouds": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

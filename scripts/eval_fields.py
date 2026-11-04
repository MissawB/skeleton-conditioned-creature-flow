"""
Evaluates the per-joint field auto-encoder: a mesh is extracted from the field by marching cubes, 8192 points are drawn
on it and scored like the point clouds of scripts/measure_haze.py, against the same real clouds as appendage_v1. The
exact occupancy of the mesh, extracted on the same grid, gives the ceiling of the representation (hidden surfaces of
the real clouds are lost whatever the model). Writes the scores, the robot corners, a verdict and a plate.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from pipeline.creature_eval import distance_to_skeleton, lost_stats
from scripts.measure_haze import _device, _skeletons, haze_stats, median_stats, pooled_lost

MARGIN, BAND = 0.35, 0.4        # grid margin around the joints; voxels farther than BAND from the skeleton are outside
INSECT, ROBOT = "4d4e06ae", "6dfebcc9"
GOALS = {"out>0.02": 0.25, "lost": 0.18, "lost_far": 0.2606, "appendage_v1_lost": 0.29}

def field_surface(logit_fn, joints, parents, resolution: int, num_points: int = 8192, rng=None, chunk: int = 262144):
    """(num_points,3) points drawn on the zero level of logit_fn over a grid around the skeleton, or None without surface."""
    from skimage.measure import marching_cubes
    from data.axl.sampling import sample_surface
    rng = rng or np.random.default_rng(0)
    joints = torch.as_tensor(joints, dtype=torch.float32)
    lo, hi = joints.min(0).values - MARGIN, joints.max(0).values + MARGIN
    step = float((hi - lo).max()) / (resolution - 1)
    axes = [torch.arange(int(np.ceil(float(hi[a] - lo[a]) / step)) + 1) * step + lo[a] for a in range(3)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    flat = grid.reshape(-1, 3)
    values = torch.full((len(flat),), -1.0)
    near = distance_to_skeleton(flat, joints, torch.as_tensor(parents)) < BAND
    idx = torch.where(near)[0]
    for s in range(0, len(idx), chunk):
        values[idx[s:s + chunk]] = logit_fn(flat[idx[s:s + chunk]]).float().cpu()
    computed = values[idx]
    # A field inside everywhere it was computed would only show the edge of the band: no surface either
    if len(computed) == 0 or computed.max() <= 0 or computed.min() >= 0:
        return None
    volume = values.reshape(grid.shape[:3]).numpy()
    verts, faces, _, _ = marching_cubes(volume, level=0.0, spacing=(step, step, step))
    verts = verts + lo.numpy()
    return sample_surface(verts.astype(np.float64), faces.astype(np.int64), num_points, rng)[0].astype(np.float32)

def score_creature(gen, real, joints, parents) -> dict:
    """haze_stats and lost_stats of one creature; a missing surface counts as everything lost and everything off."""
    real = torch.as_tensor(real, dtype=torch.float32)
    if gen is None:
        row = lost_stats(torch.full((1, 3), 1e3, device=_device), real, joints, parents)
        row.update({"prec_med": float("inf"), "prec_p90": float("inf"), "out>0.02": 1.0, "out>0.05": 1.0,
                    "cov_med": float("inf"), "cov_p90": float("inf")})
        return row
    gen = torch.as_tensor(gen, dtype=torch.float32)
    return {**haze_stats(gen, real), **lost_stats(gen.to(_device), real, joints, parents)}

def summarize(rows: list) -> dict:
    """Median haze and lost stats, pooled lost shares and the number of creatures without a surface (JSON-ready)."""
    return {**median_stats(rows), **{f"pooled_{k}": v for k, v in pooled_lost(rows).items()},
            "missing": int(sum(np.isinf(r["prec_med"]) for r in rows))}

def _head_corners(real, head_min_y: float) -> np.ndarray:
    """(8,3) corners of the box around the real points above head_min_y."""
    head = np.asarray(real)[np.asarray(real)[:, 1] > head_min_y]
    lo, hi = head.min(0), head.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

def corner_distances(gen, real, head_min_y: float = 0.42) -> np.ndarray:
    """(8,) distance from the nearest generated point to each corner of the box around the real points above head_min_y."""
    from scipy.spatial import cKDTree
    return cKDTree(np.asarray(gen)).query(_head_corners(real, head_min_y))[0]

def field_corner_distances(logit_fn, real, head_min_y: float = 0.42, half: float = 0.06, step: float = 0.003) -> np.ndarray:
    """(8,) distance from each head corner to the nearest point the field puts inside, read on a fine local grid
    (no mesh extraction involved); inf when nothing is inside within half of the corner."""
    axis = torch.arange(-half, half + step / 2, step)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    out = []
    for corner in torch.as_tensor(_head_corners(real, head_min_y), dtype=torch.float32):
        inside = logit_fn(corner + offsets).float().cpu() > 0
        out.append(float(offsets[inside].norm(dim=-1).min()) if inside.any() else float("inf"))
    return np.array(out)

def load_ceiling(path: str, uuids: list) -> dict:
    """{position: ceiling cloud or None} from an earlier --out file over the same creatures in the same order."""
    with np.load(path) as data:
        if data["uuids"].tolist() != list(uuids):
            raise ValueError(f"{path} was written for other creatures")
        return {n: data[f"plafond_{n}"] if f"plafond_{n}" in data.files else None for n in range(len(uuids))}

def test_meshes(cache_dir: str, out_dir: str, uuids: set) -> dict:
    """
    {uuid: (vertices, faces)} of test creatures in the main cache frame, read from the mirror once and kept in out_dir;
    creatures missing from the kept file (another set) are read and added to it.
    """
    path = Path(out_dir) / "test_meshes.npz"
    kept = {}
    if path.exists():
        with np.load(path) as data:
            kept = {f[:-2]: (data[f], data[f[:-2] + "_f"]) for f in data.files if f.endswith("_v")}
    missing = set(uuids) - set(kept)
    if missing:
        kept.update(_read_meshes(cache_dir, missing))
        np.savez(path, **{f"{u}_{k}": a for u, (v, f) in kept.items() for k, a in (("v", v), ("f", f))})
    return {u: kept[u] for u in uuids if u in kept}

def _read_meshes(cache_dir: str, uuids: set) -> dict:
    from data.axl.build import _read_row_group
    from data.axl.build_fields import _shards, mesh_in_cache_frame
    from data.axl.build_heads import _cached_entries
    from data.axl.remote_parquet import open_parquet
    meshes = {}
    for i in _shards(cache_dir, "test"):
        cached = _cached_entries(Path(cache_dir) / "test" / f"rg{i:04d}.npz")
        if not set(cached) & uuids:
            continue
        for row in _read_row_group("test", i, open_parquet):
            if row["uuid"] in uuids and row["uuid"] in cached:
                meshes[row["uuid"]] = mesh_in_cache_frame(row, cached[row["uuid"]])
    return meshes

def _plate(rows: list, path: str, names: tuple = ("réel", "appendage_v1", "modèle", "plafond")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(rows), 2 * len(names), figsize=(4 * len(names), 2.2 * len(rows)), squeeze=False)
    for r, (title, clouds) in enumerate(rows):
        for v, (x, y, view) in enumerate([(0, 1, "face"), (2, 1, "profil")]):
            for c, name in enumerate(names):
                ax = axes[r, v * len(names) + c]
                P = clouds.get(name)
                if P is not None:
                    ax.scatter(P[:, x], P[:, y], s=0.15, c="k", linewidths=0)
                ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{title} · {name} {view}" if c == 0 and v == 0 else f"{name} {view}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--ceiling-only", action="store_true")
    parser.add_argument("--set", choices=("eval", "val"), default="val")
    parser.add_argument("--ceiling", default=None, help="reuse the ceiling clouds of an earlier --out file on the same set")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--out", default=None)
    parser.add_argument("--plate", default=None)
    parser.add_argument("--only", nargs="+", default=None, help="keep only the creatures whose uuid starts with these prefixes")
    parser.add_argument("--refine", type=int, default=0, help="optimise the encoder's codes this many steps on the creature's stored queries")
    parser.add_argument("--refine-prior", type=float, default=0.0, help="weight pulling refined codes back to the encoder's")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    reference = np.load(f"data/cache/haze/kaggle058_{args.set}_8192.npz")
    uuids, indices = reference["uuids"].tolist(), reference["indices"]
    keep = [n for n, u in enumerate(uuids) if args.only is None or u.startswith(tuple(args.only))]
    skeletons = _skeletons(indices, "configs/axl_config.yaml")
    saved = load_ceiling(args.ceiling, uuids) if args.ceiling else None
    meshes = {} if saved is not None else test_meshes(d["cache_dir"], d["fields_dir"], set(uuids))
    from data.axl.occupancy import occupancy
    from data.axl.dataset import AXLDataset
    extended = AXLDataset(d["cache_dir"], "test", augment=False, appendages=True)
    model = items = None
    if not args.ceiling_only:
        from data.axl.fields_dataset import FieldDataset, collate_fields
        from scripts.train_fields import build_model
        from models.bone_fields import refine_codes
        model = build_model(cfg).to(_device).eval()
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
        items = FieldDataset(d["fields_dir"], d["cache_dir"], "test", uuids=set(uuids), num_surface=d["num_surface"])
        position = {items.uuid(n): n for n in range(len(items))}
    rows = {"modèle": [], "plafond": [], "appendage_v1": []}
    clouds, corners, field_corners = {}, {}, {}
    for n, u in enumerate(uuids):
        if n not in keep:
            continue
        real, (joints, parents) = reference["real"][n].astype(np.float32), skeletons[n]
        out = {"réel": real, "appendage_v1": reference["gen"][n].astype(np.float32)}
        rows["appendage_v1"].append(score_creature(out["appendage_v1"], real, joints, parents))
        rng = np.random.default_rng(n)
        if saved is not None:
            ceiling = saved[n]
        elif u in meshes:
            v, f = meshes[u]
            rig = extended.deformed(int(indices[n]), rng, augment=False)
            exact = lambda q: torch.from_numpy(occupancy(q.numpy(), v, f, d["thickness"]).astype(np.float32) * 2 - 1)
            ceiling = field_surface(exact, torch.from_numpy(rig["joints"]), torch.from_numpy(rig["parents"]), args.resolution, rng=rng)
            if u.startswith(ROBOT):
                field_corners["plafond"] = field_corner_distances(exact, real).round(3).tolist()
        else:
            ceiling = None
        out["plafond"] = ceiling
        rows["plafond"].append(score_creature(ceiling, real, joints, parents))
        if model is not None:
            if u in position:
                np.random.seed(n)
                batch = collate_fields([items[position[u]]])
                with torch.no_grad():
                    a = [batch[k].to(_device) for k in ("surface", "owners", "joints", "parents", "joint_mask")]
                    codes = model.encode(*a)
                    if args.refine:
                        s, k, _ = items.items[position[u]]
                        query = torch.from_numpy(items._rows(s, k, "query").astype(np.float32))[None].to(_device)
                        occ = torch.from_numpy(items._rows(s, k, "occ").astype(bool))[None].to(_device)
                        codes = refine_codes(model, codes, a[2], a[3], a[4], query, occ, args.refine, prior=args.refine_prior)
                    fn = lambda q: model.decode(codes, a[2], a[3], a[4], q.to(_device)[None])[0]
                    # 65536 queries keep the decoder under ~1 GB of GPU memory: past the card, Windows spills it into
                    # shared system memory and the run dies of a MemoryError (creatures with many joints, trial 8)
                    gen = field_surface(fn, batch["joints"][0][batch["joint_mask"][0]], batch["parents"][0][batch["joint_mask"][0]],
                                        args.resolution, rng=rng, chunk=65536 // max(model.tokens, 1, getattr(model, "anchors", 0) // 4))
                    if u.startswith(ROBOT):
                        field_corners["modèle"] = field_corner_distances(fn, real).round(3).tolist()
            else:
                gen = None
            out["modèle"] = gen
            rows["modèle"].append(score_creature(gen, real, joints, parents))
        clouds[u] = out
        if u.startswith(ROBOT):
            corners = {name: corner_distances(c, real).round(3).tolist() for name, c in out.items() if c is not None}
        print(f"{n + 1}/{len(uuids)} {u[:8]}", flush=True)
    uuids = [u for u in uuids if u in clouds]
    results = {}
    for name, part in rows.items():
        if part:
            results[name] = summarize(part)
            print(f"{name:12s} out>0.02 {results[name]['out>0.02']:.4f} | out>0.05 {results[name]['out>0.05']:.4f} | "
                  f"lost {results[name]['pooled_lost']:.4f} | lost_far {results[name]['pooled_lost_far']:.4f} | "
                  f"missing {results[name]['missing']}", flush=True)
    if corners:
        print("robot corners:", json.dumps(corners), flush=True)
        # Same corners read on the field itself: a gap with the line above comes from the mesh extraction
        print("robot corners (field, no mesh):", json.dumps(field_corners), flush=True)
    if "modèle" in results:
        m, c = results["modèle"], results["plafond"]
        lost_goal = GOALS["lost"] if c["pooled_lost"] <= 0.13 else min(c["pooled_lost"] + 0.05, GOALS["appendage_v1_lost"])
        print(f"verdict out>0.02 < 0.25: {m['out>0.02'] < GOALS['out>0.02']} | lost < {lost_goal:.3f}: {m['pooled_lost'] < lost_goal}"
              f" | lost_far <= 0.2606: {m['pooled_lost_far'] <= GOALS['lost_far']}", flush=True)
    if args.out:
        np.savez(args.out, uuids=np.array(uuids), results=json.dumps(results), corners=json.dumps(corners),
                 field_corners=json.dumps(field_corners),
                 **{f"{name}_{n}": c for n, u in enumerate(uuids) for name, c in clouds[u].items()
                    if c is not None and name in ("modèle", "plafond")})
    if args.plate:
        picked = [u for u in uuids if u.startswith((INSECT, ROBOT))]
        picked += [u for u in uuids if u not in picked][:8 - len(picked)]
        _plate([(f"{u[:8]}", clouds[u]) for u in picked], args.plate)
        print(f"Planche : {args.plate}", flush=True)
    print(json.dumps(results))

if __name__ == "__main__":
    main()

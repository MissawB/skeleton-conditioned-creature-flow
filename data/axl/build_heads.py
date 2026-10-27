"""
Dense head clouds for the face pass: points sampled from the mesh within HEAD_RADIUS of the named head joint, in the
frame of the main cache, with their skin weights so that the skeleton augmentation can deform them like the body.
The 8192 points of a whole creature leave only ~200-300 on a humanoid head; this cache gives each head its own.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable
import numpy as np
from data.axl.build import SKIN_K, TABLE_COLUMNS, _read_row_group
from data.axl.head import HEAD_RADIUS, named_head
from data.axl.normalize import canonical_rotation
from data.axl.remote_parquet import open_parquet
from data.axl.sampling import point_skin, sample_surface, vertex_skin
from data.axl.skeleton import parents_from_bones

CANDIDATE_REACH = 1.5     # faces with a corner or centroid this many radii from the head may cross the head ball

def head_frame(raw_joints: np.ndarray, cached_joints: np.ndarray, cached_scale: float, R: np.ndarray) -> np.ndarray:
    """Centre of the main cache's normalisation, from cached = (raw @ R - centre) * scale."""
    return (np.asarray(raw_joints, np.float64) @ R - np.asarray(cached_joints, np.float64) / cached_scale).mean(axis=0)

def process_head(row: dict, cached: dict, num_points: int, rng: np.random.Generator, radius: float = HEAD_RADIUS) -> dict:
    """One mirror row and its main-cache entry -> dense head cloud. Raises ValueError(reason) to skip it."""
    head = named_head(cached["names"], cached["parents"])
    if head is None:
        raise ValueError("no named head")
    joints = np.asarray(row["joints"], dtype=np.float64).reshape(-1, 3)
    parents = parents_from_bones(np.asarray(row["bones"]), int(row["root_index"]), len(joints))
    vertices = np.asarray(row["vertices"], dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(row["faces"], dtype=np.int64).reshape(-1, 3)
    R, _ = canonical_rotation(vertices, joints, parents, list(row["joint_names"]))
    centre, scale = head_frame(joints, cached["joints"], cached["scale"], R), cached["scale"]
    local = (vertices @ R - centre) * scale
    target = np.asarray(cached["joints"][head], np.float64)

    tri = local[faces]
    near = (np.linalg.norm(tri - target, axis=2).min(axis=1) < CANDIDATE_REACH * radius) | \
           (np.linalg.norm(tri.mean(axis=1) - target, axis=1) < CANDIDATE_REACH * radius)
    if not near.any():
        raise ValueError("no surface near the head")
    candidate_faces = faces[near]
    points, face_idx, bary = [], [], []
    count = 0
    for _ in range(50):
        p, f, b = sample_surface(local, candidate_faces, max(num_points, 1024), rng)
        inside = np.linalg.norm(p - target, axis=1) < radius
        points.append(p[inside]); face_idx.append(f[inside]); bary.append(b[inside])
        count += int(inside.sum())
        if count >= num_points:
            break
    if count < num_points:
        raise ValueError("too little surface inside the head radius")
    points = np.concatenate(points)[:num_points]
    face_idx, bary = np.concatenate(face_idx)[:num_points], np.concatenate(bary)[:num_points]
    skin = vertex_skin(row["row"], row["col"], row["value"], row["n_rows"], row["n_cols"], vertices, joints, parents)
    skin_idx, skin_w = point_skin(skin, candidate_faces, face_idx, bary, top_k=SKIN_K)
    return {"uuid": row["uuid"], "points": points.astype(np.float16), "skin_idx": skin_idx,
            "skin_w": np.round(skin_w * 255).astype(np.uint8)}

def _cached_entries(shard_path: Path) -> dict:
    with np.load(shard_path) as shard:
        names = json.loads(str(shard["names"]))
        jo = shard["joint_offsets"]
        return {u: {"joints": shard["joints"][jo[k]:jo[k + 1]], "parents": shard["parents"][jo[k]:jo[k + 1]].astype(np.int64),
                    "names": names[k], "scale": float(shard["scale"][k])}
                for k, u in enumerate(shard["uuids"].tolist())}

def build_head_row_group(split: str, index: int, cache_dir, out_dir, num_points: int = 8192,
                         open_fn: Callable = open_parquet, seed: int = 0) -> tuple:
    """Dense heads of one row group (the creatures of main shard rgNNNN with a named head); returns (kept, rejected)."""
    shard = Path(out_dir) / split / f"rg{index:04d}.npz"
    shard.parent.mkdir(parents=True, exist_ok=True)
    cached = _cached_entries(Path(cache_dir) / split / f"rg{index:04d}.npz")
    wanted = {u: c for u, c in cached.items() if named_head(c["names"], c["parents"]) is not None}
    rng = np.random.default_rng([seed, index])
    kept, rejects = [], {}
    if wanted:
        for row in _read_row_group(split, index, open_fn):
            if row["uuid"] not in wanted:
                continue
            try:
                kept.append(process_head(row, wanted[row["uuid"]], num_points, rng))
            except ValueError as error:
                rejects[row["uuid"]] = str(error)
            except Exception as error:  # a malformed record must not stop the build
                rejects[row["uuid"]] = f"{type(error).__name__}: {error}"
    shard.with_name(shard.stem + ".rejects.json").write_text(json.dumps(rejects, indent=0))
    tmp = shard.with_name(shard.stem + ".tmp.npz")
    np.savez(tmp,
             points=np.concatenate([m["points"] for m in kept]) if kept else np.zeros((0, 3), np.float16),
             skin_idx=np.concatenate([m["skin_idx"] for m in kept]) if kept else np.zeros((0, SKIN_K), np.uint8),
             skin_w=np.concatenate([m["skin_w"] for m in kept]) if kept else np.zeros((0, SKIN_K), np.uint8),
             point_offsets=np.concatenate([[0], np.cumsum([len(m["points"]) for m in kept])]).astype(np.int64),
             uuids=np.array([m["uuid"] for m in kept], dtype=str))
    os.replace(tmp, shard)
    return len(kept), len(rejects)

def build_heads(split: str, cache_dir, out_dir, num_points: int = 8192, open_fn: Callable = open_parquet,
                workers: int = 1, log: Callable = lambda message: None) -> None:
    """One head shard per main shard; existing ones are skipped, so an interrupted build resumes."""
    indices = sorted(int(p.stem[2:]) for p in (Path(cache_dir) / split).glob("rg*.npz") if not p.name.endswith(".tmp.npz"))
    todo = [i for i in indices if not (Path(out_dir) / split / f"rg{i:04d}.npz").exists()]
    if workers <= 1:
        for i in todo:
            log(f"rg{i:04d}: kept {{}} rejected {{}}".format(*build_head_row_group(split, i, cache_dir, out_dir, num_points, open_fn)))
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(build_head_row_group, split, i, cache_dir, out_dir, num_points, open_fn) for i in todo}
        for i, future in futures.items():
            log(f"rg{i:04d}: kept {{}} rejected {{}}".format(*future.result()))

"""
Occupancy cache for the per-joint field test: for a subset of creatures, the mesh is read again from the mirror and
stored in the frame of the main cache as surface points (uniform and along sharp edges) and query points labelled
inside/outside (data/axl/occupancy.py). One .npz per main shard; existing ones are skipped, so a build resumes.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable
import numpy as np
from data.axl.build import _read_row_group
from data.axl.build_heads import _cached_entries, head_frame
from data.axl.normalize import canonical_rotation
from data.axl.occupancy import occupancy, sharp_edge_points
from data.axl.remote_parquet import open_parquet
from data.axl.sampling import sample_surface
from data.axl.skeleton import parents_from_bones

TRAIN_CREATURES = 2000
NUM_NEAR, NUM_VOLUME = 32768, 8192   # query layout of an entry: near queries first, then volume ones
KEYS = ("surface", "edge", "query")

def mesh_in_cache_frame(row: dict, cached: dict) -> tuple:
    """(vertices, faces) of a mirror row, moved into the frame of its main-cache entry."""
    joints = np.asarray(row["joints"], dtype=np.float64).reshape(-1, 3)
    parents = parents_from_bones(np.asarray(row["bones"]), int(row["root_index"]), len(joints))
    vertices = np.asarray(row["vertices"], dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(row["faces"], dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0 or not np.isfinite(vertices).all():
        raise ValueError("empty or non-finite mesh")
    R, _ = canonical_rotation(vertices, joints, parents, list(row["joint_names"]))
    centre = head_frame(joints, cached["joints"], cached["scale"], R)
    return (vertices @ R - centre) * cached["scale"], faces

def process_fields(row: dict, cached: dict, rng: np.random.Generator, num_surface: int = 16384, num_edge: int = 4096,
                   num_near: int = NUM_NEAR, num_volume: int = NUM_VOLUME, thickness: float = 0.008, shell: bool = False) -> dict:
    """One mirror row and its main-cache entry -> surface, sharp-edge and labelled query points. Raises ValueError(reason).
    shell: the tight queries sit just beyond the thickened shell (thickness + |N(0, 0.005)| from the surface, on either side),
    so the outer side of thin sheets is shown instead of being labelled inside almost everywhere."""
    vertices, faces = mesh_in_cache_frame(row, cached)
    surface, face_idx, _ = sample_surface(vertices, faces, num_surface, rng)
    edge = sharp_edge_points(vertices, faces, num_edge, rng)
    # Near queries: half around uniform surface points, half around sharp edges (or the surface if it has none),
    # each half split between a tight (0.005) and a wider (0.02) offset
    pool = edge if len(edge) else surface
    from_surface = rng.integers(len(surface), size=num_near // 2)
    base = np.concatenate([surface[from_surface], pool[rng.integers(len(pool), size=num_near - num_near // 2)]])
    tight = np.arange(num_near) % 2 == 0
    sigma = np.where(tight, 0.005, 0.02)[:, None]
    near = base + rng.normal(size=base.shape) * sigma
    if shell:
        # Along the face normal for surface points; in a random direction for edge points, whose normal is ambiguous
        tri = vertices[faces[face_idx[from_surface]]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        direction = np.concatenate([normal, rng.normal(size=(num_near - num_near // 2, 3))])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
        distance = (thickness + np.abs(rng.normal(size=num_near)) * 0.005) * rng.choice([-1.0, 1.0], size=num_near)
        near[tight] = (base + direction * distance[:, None])[tight]
    extent = np.concatenate([surface, np.asarray(cached["joints"], np.float64)])
    lo, hi = extent.min(0) - 0.1, extent.max(0) + 0.1
    volume = lo + rng.random((num_volume, 3)) * (hi - lo)
    query = np.concatenate([near, volume])
    occ = occupancy(query, vertices, faces, thickness)
    return {"uuid": row["uuid"], "surface": surface.astype(np.float16), "edge": edge.astype(np.float16),
            "query": query.astype(np.float16), "occ": occ}

def build_field_row_group(split: str, index: int, cache_dir, out_dir, uuids: set, open_fn: Callable = open_parquet,
                          seed: int = 0, shell: bool = False) -> tuple:
    """Field entries of the wanted creatures of main shard rgNNNN; returns (kept, rejected)."""
    shard = Path(out_dir) / split / f"rg{index:04d}.npz"
    shard.parent.mkdir(parents=True, exist_ok=True)
    cached = _cached_entries(Path(cache_dir) / split / f"rg{index:04d}.npz")
    wanted = {u: c for u, c in cached.items() if u in uuids}
    rng = np.random.default_rng([seed, index])
    kept, rejects = [], {}
    for row in _read_row_group(split, index, open_fn) if wanted else []:
        if row["uuid"] not in wanted:
            continue
        try:
            kept.append(process_fields(row, wanted[row["uuid"]], rng, shell=shell))
        except ValueError as error:
            rejects[row["uuid"]] = str(error)
        except Exception as error:  # a malformed record must not stop the build
            rejects[row["uuid"]] = f"{type(error).__name__}: {error}"
    shard.with_name(shard.stem + ".rejects.json").write_text(json.dumps(rejects, indent=0))
    arrays = {"uuids": np.array([m["uuid"] for m in kept], dtype=str),
              "occ": np.concatenate([m["occ"] for m in kept]) if kept else np.zeros(0, bool)}
    for key in KEYS:
        arrays[key] = np.concatenate([m[key] for m in kept]) if kept else np.zeros((0, 3), np.float16)
        arrays[f"{key}_offsets"] = np.concatenate([[0], np.cumsum([len(m[key]) for m in kept])]).astype(np.int64)
    tmp = shard.with_name(shard.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, shard)
    return len(kept), len(rejects)

def _shards(cache_dir, split) -> list:
    return sorted(int(p.stem[2:]) for p in (Path(cache_dir) / split).glob("rg*.npz") if not p.name.endswith(".tmp.npz"))

def build_fields(split: str, cache_dir, out_dir, uuids: set, open_fn: Callable = open_parquet, workers: int = 1,
                 log: Callable = lambda message: None, shell: bool = False) -> None:
    """One field shard per main shard holding wanted creatures; existing field shards are skipped."""
    todo = []
    for i in _shards(cache_dir, split):
        if (Path(out_dir) / split / f"rg{i:04d}.npz").exists():
            continue
        with np.load(Path(cache_dir) / split / f"rg{i:04d}.npz") as shard:
            if set(shard["uuids"].tolist()) & uuids:
                todo.append(i)
    if workers <= 1:
        for i in todo:
            log(f"{split} rg{i:04d}: kept {{}} rejected {{}}".format(*build_field_row_group(split, i, cache_dir, out_dir, uuids, open_fn, shell=shell)))
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(build_field_row_group, split, i, cache_dir, out_dir, uuids, open_fn, shell=shell) for i in todo}
        for i, future in futures.items():
            log(f"{split} rg{i:04d}: kept {{}} rejected {{}}".format(*future.result()))

def spread_animals(shards: list, have: int, target: int) -> list:
    """
    uuids of the animals to add to reach target, from shards spread evenly over the list given ([animal uuids of one
    shard, ...], in order): the catalogue is not shuffled, so its first shards alone would not show the variety of animals.
    """
    needed = target - have
    total = sum(len(s) for s in shards)
    if needed <= 0 or not total:
        return []
    step = max(1, total // needed)
    picked = []
    for start in range(step):                 # further passes only if the first one fell short
        for shard in shards[start::step]:
            picked += shard
            if len(picked) >= needed:
                return picked[:needed]
    return picked

def select_field_creatures(cache_dir, train_animals: int = 0) -> dict:
    """
    train: every creature of the first main shards, in order, until TRAIN_CREATURES, then animals from later shards up to
    train_animals in all (the first shards are 16% animals, training draws 70%); test: the 60 evaluation and the 60
    validation creatures of scripts/measure_haze.py.
    """
    train, shards = set(), _shards(cache_dir, "train")
    used = 0
    for i in shards:
        with np.load(Path(cache_dir) / "train" / f"rg{i:04d}.npz") as shard:
            train |= set(shard["uuids"].tolist())
        used += 1
        if len(train) >= TRAIN_CREATURES:
            break
    if train_animals:
        from data.axl.dataset import AXLDataset
        ds = AXLDataset(str(cache_dir), "train", augment=False)
        group = dict(zip(ds.uuids.tolist(), np.asarray(ds.groups).tolist()))
        later = []
        for i in shards[used:]:
            with np.load(Path(cache_dir) / "train" / f"rg{i:04d}.npz") as shard:
                later.append([u for u in shard["uuids"].tolist() if group.get(u) == "animal"])
        train |= set(spread_animals(later, sum(group.get(u) == "animal" for u in train), train_animals))
    test = set()
    if _shards(cache_dir, "test"):
        from data.axl.dataset import AXLDataset
        from scripts.measure_haze import NUM_CREATURES, select_creatures
        ds = AXLDataset(str(cache_dir), "test", augment=False)
        evaluation = select_creatures(ds, NUM_CREATURES, 0)
        validation = select_creatures(ds, NUM_CREATURES, 1, exclude=evaluation)
        test = set(ds.uuids[np.concatenate([evaluation, validation])].tolist())
    return {"train": train, "test": test}

def load_fields(out_dir, split) -> dict:
    """{uuid: {surface, edge, query, occ}} for every creature of the field shards of a split (read into memory)."""
    entries = {}
    for path in sorted((Path(out_dir) / split).glob("rg*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as shard:
            data = {k: shard[k] for k in shard.files}
        for k, u in enumerate(data["uuids"].tolist()):
            entry = {key: data[key][data[f"{key}_offsets"][k]:data[f"{key}_offsets"][k + 1]] for key in KEYS}
            q0, q1 = data["query_offsets"][k], data["query_offsets"][k + 1]
            entry["occ"] = data["occ"][q0:q1]
            entries[u] = entry
    return entries

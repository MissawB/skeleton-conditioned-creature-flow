"""Head crops of Articulation-XL creatures for the face pass: the head and its skeleton neighbourhood in a local unit frame."""
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from data.axl.augment import deform, keep_mask, resample
from data.axl.dataset import GROUP_IDS, AXLDataset, _npz_memmap, collate_skeletons
from data.axl.normalize import HEAD_WORDS

HEAD_RADIUS = 0.25        # creatures fit the unit sphere; the stage 2a plate shows heads within this radius
SKELETON_REACH = 1.5      # joints kept around the head, in radii
MIN_HEAD_POINTS = 300     # base-cloud points (of 8192) within the radius; p10 of the test split is ~500

def named_head(names: list, parents: np.ndarray) -> Optional[int]:
    """The shallowest joint named like a head ('forehead' excluded), or None: no fallback guess here."""
    named = [i for i, n in enumerate(names) if any(w in n.lower() for w in HEAD_WORDS) and "forehead" not in n.lower()]
    if not named:
        return None
    def depth(i):
        d = 0
        while parents[i] >= 0:
            i, d = parents[i], d + 1
        return d
    return min(named, key=depth)

def local_skeleton(joints: np.ndarray, parents: np.ndarray, presence: np.ndarray, head: int, radius: float,
                   reach: float = SKELETON_REACH):
    """Joints within reach * radius of the head, renumbered, in (j - head) / radius; a parent left out becomes a root."""
    near = np.linalg.norm(joints - joints[head], axis=1) < reach * radius
    near[head] = True
    kept = np.where(near)[0]
    new_index = np.full(len(joints), -1)
    new_index[kept] = np.arange(len(kept))
    local_parents = np.array([new_index[parents[i]] if parents[i] >= 0 else -1 for i in kept], dtype=np.int64)
    return ((joints[kept] - joints[head]) / radius).astype(np.float32), local_parents, presence[kept].astype(np.float32)

def collate_heads(batch: list) -> dict:
    out = collate_skeletons(batch)
    out["body_points"] = torch.stack([item["body_points"] for item in batch])
    out["center"] = torch.stack([item["center"] for item in batch])
    return out

class HeadDataset(Dataset):
    """Creatures of the AXL cache that have a named head joint, cropped around it after the skeleton augmentation."""

    def __init__(self, cache_dir: str, split: str, head_points: int = 2048, body_points: int = 2048, augment: bool = True,
                 radius: float = HEAD_RADIUS, max_shards: Optional[int] = None, min_head_points: int = MIN_HEAD_POINTS,
                 dense_dir: Optional[str] = None):
        super().__init__()
        self.body = AXLDataset(cache_dir, split, num_points=body_points, augment=augment, max_shards=max_shards)
        self.head_points, self.body_points, self.radius, self.augment = head_points, body_points, radius, augment
        heads, counts = self._head_index(Path(cache_dir) / f"{split}_heads.npz", save=max_shards is None)
        self._dense_shards, self._dense_index, self._dense_arrays = [], {}, {}
        if dense_dir is not None:
            # Dense heads (build_heads.py) replace the few points the main cache has on a head
            self._dense_shards = sorted(p for p in (Path(dense_dir) / split).glob("rg*.npz") if not p.name.endswith(".tmp.npz"))
            for d, path in enumerate(self._dense_shards):
                with np.load(path) as shard:
                    offsets = shard["point_offsets"]
                    for k, u in enumerate(shard["uuids"].tolist()):
                        self._dense_index[u] = (d, int(offsets[k]), int(offsets[k + 1]))
            keep = (heads >= 0) & np.array([u in self._dense_index for u in self.body.uuids.tolist()], bool)
        else:
            keep = (heads >= 0) & (counts >= min_head_points)
        self._kept = np.where(keep)[0]
        self._heads = heads
        self.excluded_heads = int((~keep).sum())
        self.uuids, self.groups = self.body.uuids[self._kept], self.body.groups[self._kept]

    def _head_index(self, path: Path, save: bool):
        """Per creature: named head joint (-1 if none) and base-cloud points within the radius, cached by uuid."""
        if path.exists():
            with np.load(path) as cached:
                lookup = dict(zip(cached["uuids"].tolist(), zip(cached["heads"].tolist(), cached["counts"].tolist())))
            if all(u in lookup for u in self.body.uuids.tolist()):
                pairs = [lookup[u] for u in self.body.uuids.tolist()]
                return np.array([p[0] for p in pairs], np.int64), np.array([p[1] for p in pairs], np.int64)
        heads, counts = np.full(len(self.body), -1, np.int64), np.zeros(len(self.body), np.int64)
        for i in range(len(self.body)):
            s, k = self.body._index[i]
            raw = self.body.deformed(i, np.random.default_rng(0), augment=False)
            h = named_head(self.body.shard_names(s)[k], raw["parents"])
            if h is not None:
                heads[i] = h
                counts[i] = int((np.linalg.norm(raw["points"] - raw["joints"][h], axis=1) < self.radius).sum())
        if save:
            np.savez(path, uuids=self.body.uuids, heads=heads, counts=counts)
        return heads, counts

    def __len__(self) -> int:
        return len(self._kept)

    def __getstate__(self):
        # Memory maps of the dense heads are reopened in each DataLoader worker, like the body shards
        state = self.__dict__.copy()
        state["_dense_arrays"] = {}
        return state

    def _dense(self, i: int, raw: dict):
        """(points, area, keep) of the dense head of creature i, deformed like the body in raw; None without one."""
        entry = self._dense_index.get(str(self.body.uuids[i]))
        if entry is None:
            return None
        d, p0, p1 = entry
        if d not in self._dense_arrays:
            self._dense_arrays[d] = {key: _npz_memmap(self._dense_shards[d], key) for key in ("points", "skin_idx", "skin_w")}
        arrays = self._dense_arrays[d]
        points = np.asarray(arrays["points"][p0:p1], dtype=np.float32)
        area, keep = np.ones(len(points)), np.ones(len(points), bool)
        params = raw["params"]
        if params is not None:
            skin_idx = np.asarray(arrays["skin_idx"][p0:p1])
            skin_w = np.asarray(arrays["skin_w"][p0:p1], dtype=np.float32)
            skin_w /= np.maximum(skin_w.sum(1, keepdims=True), 1e-6)
            keep = keep_mask(points, skin_idx, skin_w, raw["rest_joints"], raw["parents"], params.presence)
            points, _, area = deform(points, skin_idx, skin_w, raw["rest_joints"], raw["parents"], params)
        return points, area, keep

    def __getitem__(self, n: int) -> dict:
        i = self._kept[n]
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        raw = self.body.deformed(i, rng)
        body = resample(raw["points"], raw["area"], raw["keep"], self.body_points, rng)
        dense = self._dense(i, raw)
        points, area, keep = dense if dense is not None else (raw["points"], raw["area"], raw["keep"])
        h = int(self._heads[i])
        center = raw["joints"][h]
        dist = np.linalg.norm(points - center, axis=1)
        in_head = keep & (dist < self.radius)
        scale = self.radius
        if in_head.sum() < 10:
            # The augmentation removed the head's subtree: fall back to the kept points closest to where it was
            nearest = np.argsort(np.where(keep, dist, np.inf))[:64]
            in_head = np.zeros(len(points), bool)
            in_head[nearest] = True
            scale = max(self.radius, float(dist[nearest].max()) + 1e-6)
        head = (resample(points, area, in_head, self.head_points, rng) - center) / scale
        joints, parents, presence = local_skeleton(raw["joints"], raw["parents"], raw["presence"], h, self.radius)
        return {
            "points": torch.from_numpy(np.ascontiguousarray(head, dtype=np.float32)),
            "joints": torch.from_numpy(joints), "parents": torch.from_numpy(parents), "presence": torch.from_numpy(presence),
            "body_points": torch.from_numpy(np.ascontiguousarray(body, dtype=np.float32)),
            "center": torch.from_numpy(center.astype(np.float32)),
            "group": torch.tensor(GROUP_IDS[self.groups[n]]),
            "uuid": str(self.uuids[n]),
        }

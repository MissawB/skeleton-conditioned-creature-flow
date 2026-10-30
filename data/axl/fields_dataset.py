"""
Training items of the per-joint field test: surface points (uniform and sharp edges) with the joint owning each one,
and labelled queries, joined with the extended rig of the main cache. Field shards are memory-mapped, so DataLoader
workers do not carry them.
"""
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset
from data.axl.build_fields import KEYS, NUM_NEAR
from data.axl.dataset import AXLDataset, _npz_memmap, collate_skeletons

class FieldDataset(Dataset):
    def __init__(self, fields_dir: str, cache_dir: str, split: str, num_surface: int = 4096, edge_share: float = 0.25,
                 num_query: int = 8192, near_share: float = 0.8, uuids: Optional[set] = None):
        super().__init__()
        self.num_surface, self.edge_share, self.num_query, self.near_share = num_surface, edge_share, num_query, near_share
        self.axl = AXLDataset(cache_dir, split, augment=False, appendages=True)
        position = {u: i for i, u in enumerate(self.axl.uuids.tolist())}
        self.shards, self.items = [], []          # items: (shard, row in shard, index in the main cache)
        for path in sorted((Path(fields_dir) / split).glob("rg*.npz")):
            if path.name.endswith(".tmp.npz"):
                continue
            with np.load(path) as shard:
                names = shard["uuids"].tolist()
                offsets = {f"{k}_offsets": shard[f"{k}_offsets"] for k in KEYS}
            self.shards.append({"path": path, **offsets})
            for k, u in enumerate(names):
                if u in position and (uuids is None or u in uuids):
                    self.items.append((len(self.shards) - 1, k, position[u]))
        self.groups = np.array([self.axl.groups[i] for _, _, i in self.items])
        self._arrays = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state

    def _array(self, s: int, key: str) -> np.ndarray:
        if (s, key) not in self._arrays:
            self._arrays[(s, key)] = _npz_memmap(self.shards[s]["path"], key)
        return self._arrays[(s, key)]

    def _rows(self, s: int, k: int, key: str) -> np.ndarray:
        offsets = self.shards[s][f"{'query' if key == 'occ' else key}_offsets"]
        return np.asarray(self._array(s, key)[offsets[k]:offsets[k + 1]])

    def uuid(self, n: int) -> str:
        return self.axl.uuids[self.items[n][2]]

    def __getitem__(self, n: int) -> dict:
        s, k, i = self.items[n]
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        surface, edge = self._rows(s, k, "surface").astype(np.float32), self._rows(s, k, "edge").astype(np.float32)
        n_edge = int(round(self.num_surface * self.edge_share)) if len(edge) else 0
        points = np.concatenate([surface[rng.integers(len(surface), size=self.num_surface - n_edge)],
                                 edge[rng.integers(max(len(edge), 1), size=n_edge)] if n_edge else np.zeros((0, 3), np.float32)])
        raw = self.axl.deformed(i, rng, augment=False)
        owners = self.axl.owners(i)[cKDTree(raw["points"]).query(points)[1]]
        query, occ = self._rows(s, k, "query").astype(np.float32), self._rows(s, k, "occ")
        n_near = int(round(self.num_query * self.near_share))
        pick = np.concatenate([rng.integers(NUM_NEAR, size=n_near), rng.integers(NUM_NEAR, len(query), size=self.num_query - n_near)])
        joints = torch.from_numpy(raw["joints"].astype(np.float32))
        return {"points": torch.from_numpy(points), "surface": torch.from_numpy(points), "owners": torch.from_numpy(owners),
                "query": torch.from_numpy(query[pick]), "occ": torch.from_numpy(occ[pick].astype(bool)),
                "joints": joints, "parents": torch.from_numpy(raw["parents"].astype(np.int64)),
                "presence": torch.ones(len(joints)), "group": torch.tensor(int(self.axl.groups[i] == "animal")),
                "uuid": self.axl.uuids[i]}

def collate_fields(batch: list) -> dict:
    """collate_skeletons (padded rigs) plus the owners, queries and labels."""
    out = collate_skeletons(batch)
    out["surface"] = out.pop("points")
    for key in ("owners", "query", "occ"):
        out[key] = torch.stack([item[key] for item in batch])
    return out

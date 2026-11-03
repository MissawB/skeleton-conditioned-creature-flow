"""
Training items of the per-joint field test: surface points (uniform and sharp edges) with the joint owning each one,
and labelled queries, joined with the extended rig of the main cache. Field shards are memory-mapped, so DataLoader
workers do not carry them. With oversample > 1, surface points and near queries whose nearest dense point lies on an
appendage are drawn that much more often, as the appendage points of the body model's training clouds. With
query_pool > 1, items carry that many times more candidate queries (near ones first) for the training to mine.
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
                 num_query: int = 8192, near_share: float = 0.8, uuids: Optional[set] = None, oversample: float = 1.0,
                 query_pool: float = 1.0):
        super().__init__()
        self.num_surface, self.edge_share, self.num_query, self.near_share = num_surface, edge_share, num_query, near_share
        self.oversample, self.query_pool = oversample, query_pool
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

    def _draw(self, rows: np.ndarray, size: int, tree: cKDTree, appendage: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """size indices into rows, those nearest an appendage point weighted by self.oversample."""
        if self.oversample == 1.0 or not appendage.any():
            return rng.integers(len(rows), size=size)
        w = np.where(appendage[tree.query(rows)[1]], self.oversample, 1.0)
        return rng.choice(len(rows), size=size, p=w / w.sum())

    def __getitem__(self, n: int) -> dict:
        s, k, i = self.items[n]
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        surface, edge = self._rows(s, k, "surface").astype(np.float32), self._rows(s, k, "edge").astype(np.float32)
        raw = self.axl.deformed(i, rng, augment=False)
        tree, appendage = cKDTree(raw["points"]), raw["appendage"]
        n_edge = int(round(self.num_surface * self.edge_share)) if len(edge) else 0
        points = np.concatenate([surface[self._draw(surface, self.num_surface - n_edge, tree, appendage, rng)],
                                 edge[self._draw(edge, n_edge, tree, appendage, rng)] if n_edge else np.zeros((0, 3), np.float32)])
        owners = self.axl.owners(i)[tree.query(points)[1]]
        query, occ = self._rows(s, k, "query").astype(np.float32), self._rows(s, k, "occ")
        num_query = int(round(self.num_query * self.query_pool))
        n_near = int(round(num_query * self.near_share))
        pick = np.concatenate([self._draw(query[:NUM_NEAR], n_near, tree, appendage, rng),
                               rng.integers(NUM_NEAR, len(query), size=num_query - n_near)])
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

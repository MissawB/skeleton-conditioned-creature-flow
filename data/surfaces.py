"""Real surfaces for the surface cleaner: points only (full cache or reduced export), plus the haze perturbation model."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from data.axl.dataset import _npz_memmap

class SurfaceDataset(Dataset):
    """Dense surface points of each creature, augmented by a turn about the vertical axis, per-axis scale and mirror."""

    def __init__(self, cache_dir: str, split: str, num_points: int = 8192, augment: bool = True, max_shards: Optional[int] = None):
        super().__init__()
        self.num_points = num_points
        self.augment = augment
        self.shards = sorted(p for p in (Path(cache_dir) / split).glob("rg*.npz") if not p.name.endswith(".tmp.npz"))[:max_shards]
        self._arrays = {}
        index, uuids, groups, self._offsets = [], [], [], []
        for s, path in enumerate(self.shards):
            with np.load(path) as shard:
                self._offsets.append(shard["point_offsets"])
                uuids += shard["uuids"].tolist()
                groups += shard["groups"].tolist()
            index += [(s, k) for k in range(len(self._offsets[-1]) - 1)]
        self._index = np.array(index, dtype=np.int64).reshape(-1, 2)
        self.uuids = np.array(uuids)
        self.groups = np.array(groups)

    def __len__(self) -> int:
        return len(self._index)

    def __getstate__(self):
        # Memory maps are reopened in each DataLoader worker instead of being pickled with the dataset
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        s, k = self._index[i]
        if s not in self._arrays:
            self._arrays[s] = _npz_memmap(self.shards[s], "points")
        p0, p1 = self._offsets[s][k], self._offsets[s][k + 1]
        pick = rng.choice(p1 - p0, self.num_points, replace=self.num_points > p1 - p0)
        points = np.asarray(self._arrays[s][p0:p1], dtype=np.float32)[np.sort(pick)]
        if self.augment:
            a = rng.uniform(-np.pi, np.pi)
            turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
            scale = rng.uniform(0.9, 1.1, 3).astype(np.float32)
            if rng.random() < 0.5:
                scale[0] = -scale[0]
            points = (points @ turn.T) * scale
            points /= max(1.0, float(np.linalg.norm(points, axis=1).max()))
        return {"points": torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32))}

@dataclass
class PerturbConfig:
    sigma_min: float = 0.005
    sigma_max: float = 0.08
    tail_fraction: float = 0.2      # share of points pushed tail_scale times further
    tail_scale: float = 2.5

def perturb(clean: torch.Tensor, num_points: int, cfg: PerturbConfig, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    num_points of each clean cloud (without replacement) moved by isotropic Gaussian noise; the noise level is drawn per
    creature, log-uniform between sigma_min and sigma_max, and a tail_fraction of the points get tail_scale times more.
    """
    B, P, _ = clean.shape
    dev = generator.device if generator is not None else clean.device
    idx = torch.rand(B, P, generator=generator, device=dev).argsort(dim=1)[:, :num_points].to(clean.device)
    picked = torch.gather(clean, 1, idx[..., None].expand(-1, -1, 3))
    u = torch.rand(B, 1, 1, generator=generator, device=dev)
    if cfg.sigma_min > 0:
        sigma = cfg.sigma_min * (cfg.sigma_max / cfg.sigma_min) ** u
    else:
        sigma = cfg.sigma_max * u
    tail = torch.rand(B, num_points, 1, generator=generator, device=dev) < cfg.tail_fraction
    scale = sigma * torch.where(tail, cfg.tail_scale, 1.0)
    noise = torch.randn(B, num_points, 3, generator=generator, device=dev) * scale
    return picked + noise.to(clean.device, clean.dtype)

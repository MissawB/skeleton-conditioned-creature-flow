"""
Learned surface cleaner: each point reads its k nearest neighbours in the (hazy) cloud and predicts a move onto the surface.
Nothing is pooled over the whole cloud, so it can only follow the cloud it is given, never pull it towards an average shape.
"""
from typing import Optional, Sequence
import torch
import torch.nn as nn
from data.surfaces import PerturbConfig, perturb

def _neighbours(queries: torch.Tensor, points: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (B, Q, k) of the k nearest points of each query (squared distances by matmul, exportable to ONNX)."""
    with torch.autocast(queries.device.type, enabled=False):
        q, p = queries.float(), points.float()
        d = (q * q).sum(-1, keepdim=True) - 2 * q @ p.transpose(1, 2) + (p * p).sum(-1)[:, None, :]
        return d.topk(k, dim=-1, largest=False).indices

def _gather(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B, N, 3) indexed by idx (B, ...) -> (B, ..., 3)."""
    B, N, _ = points.shape
    offset = (torch.arange(B, device=idx.device) * N).view(B, *([1] * (idx.dim() - 1)))
    return points.reshape(B * N, 3)[idx + offset]

class SurfaceCleaner(nn.Module):
    def __init__(self, k: int = 64, hidden: int = 128, offset_scale: float = 10.0, chunk: int = 4096):
        super().__init__()
        self.k, self.offset_scale, self.chunk = k, offset_scale, chunk
        self.edge = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, hidden))
        self.mix = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 3))
        # No move at first: an untrained cleaner leaves the cloud as it is
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def displace(self, queries: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Move (B, Q, 3) of each query point given the whole cloud (one block, no chunking: the ONNX graph)."""
        idx = _neighbours(queries, points, min(self.k, points.shape[1]))
        rel = (_gather(points, idx) - queries[:, :, None]) * self.offset_scale
        h = self.edge(torch.cat([rel, (rel * rel).sum(-1, keepdim=True).add(1e-12).sqrt()], -1))
        g = h.max(dim=2, keepdim=True).values
        h = self.mix(torch.cat([h, g.expand_as(h)], -1)).max(dim=2).values
        return self.head(h) / self.offset_scale

    def forward(self, points: torch.Tensor, query_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        queries = points if query_idx is None else _gather(points, query_idx)
        return torch.cat([self.displace(queries[:, s:s + self.chunk], points)
                          for s in range(0, queries.shape[1], self.chunk)], 1)

    @torch.no_grad()
    def clean(self, points: torch.Tensor, passes: int = 2) -> torch.Tensor:
        """Each pass moves every point once, the neighbours being found again in the moved cloud."""
        self.eval()
        for _ in range(passes):
            points = points + self(points)
        return points

class CleanerTraining(nn.Module):
    """Loss for the Trainer: real surfaces, subsampled at a random density, hazed, then pulled back to the nearest real point."""

    def __init__(self, cleaner: SurfaceCleaner, perturb_cfg: PerturbConfig, densities: Sequence[int] = (2048, 4096, 8192),
                 queries: int = 1024):
        super().__init__()
        self.model = cleaner
        self.perturb_cfg, self.densities, self.queries = perturb_cfg, tuple(densities), queries

    def loss_from_batch(self, batch: dict) -> torch.Tensor:
        device = next(self.model.parameters()).device
        clean = batch["points"].to(device).float()
        B = clean.shape[0]
        n = self.densities[int(torch.randint(len(self.densities), ()))]
        noisy = perturb(clean, n, self.perturb_cfg)
        q = torch.rand(B, n, device=device).argsort(dim=1)[:, :min(self.queries, n)]
        pred = self.model(noisy, query_idx=q)
        at = _gather(noisy, q)
        # Index of the nearest clean point, then the exact vector to it (cdist's matmul mode is off by ~1e-3 near zero)
        nearest = torch.cdist(at, clean).argmin(dim=-1)
        target = _gather(clean, nearest) - at
        return torch.mean((pred.float() - target) ** 2) * self.model.offset_scale ** 2

import numpy as np
import torch
from scripts.measure_haze import haze_stats, perfect_stats, select_creatures


def plane(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 2 - 1
    return torch.cat([xy, torch.zeros(n, 1)], 1)


class FakeDataset:
    def __init__(self):
        self.groups = np.array(["animal"] * 30 + ["humanoid"] * 20)

    def __len__(self):
        return len(self.groups)


def test_haze_stats_on_offset_plane():
    real = plane(4096)
    gen = real + torch.tensor([0, 0, 0.1])
    s = haze_stats(gen, real)
    assert s["out>0.05"] == 1.0 and abs(s["prec_med"] - 0.1) < 1e-3


def test_perfect_stats_is_small_on_dense_plane():
    assert perfect_stats(plane(8192))["out>0.05"] < 0.005   # Poisson draw: ~3e-4 isolated points


def test_select_creatures_is_deterministic():
    ds = FakeDataset()
    assert (select_creatures(ds, 10, 0) == select_creatures(ds, 10, 0)).all()


def test_validation_set_excludes_evaluation_set():
    ds = FakeDataset()
    ev = select_creatures(ds, 10, 0)
    val = select_creatures(ds, 10, 1, exclude=ev)
    assert len(val) == 10 and not set(val.tolist()) & set(ev.tolist())

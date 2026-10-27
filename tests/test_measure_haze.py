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


def test_score_reports_lost_parts(tmp_path, monkeypatch):
    import argparse
    from scripts import measure_haze
    real = plane(400)
    np.savez(tmp_path / "set.npz", real=real[None].numpy().astype(np.float16),
             gen=(real[None, :200] + 0.01).numpy().astype(np.float16), indices=np.array([0]), groups=np.array(["animal"]))
    bone = (torch.tensor([[0., 0, 0], [0.5, 0, 0]]), torch.tensor([-1, 0]))
    monkeypatch.setattr(measure_haze, "_skeletons", lambda indices, axl_config: [bone for _ in indices])
    args = argparse.Namespace(generated=str(tmp_path / "set.npz"), plate=None, cleaner=None, axl_config="unused")
    results = measure_haze.score(args)
    assert {"lost", "lost_far", "far_share"} <= set(results["lost"])


def test_median_stats_skips_creatures_without_far_points():
    from scripts.measure_haze import median_stats
    assert median_stats([{"lost_far": float("nan")}, {"lost_far": 0.4}, {"lost_far": 0.6}])["lost_far"] == 0.5


def test_pooled_lost_weights_creatures_by_far_points():
    from scripts.measure_haze import pooled_lost
    rows = [{"lost": 0.2, "lost_far": 1.0, "far_share": 0.1}, {"lost": 0.4, "lost_far": 0.0, "far_share": 0.3},
            {"lost": 0.0, "lost_far": float("nan"), "far_share": 0.0}]
    p = pooled_lost(rows)
    assert abs(p["lost"] - 0.2) < 1e-9 and abs(p["lost_far"] - 0.25) < 1e-9

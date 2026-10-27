import numpy as np
import torch
from data.surfaces import PerturbConfig, SurfaceDataset, perturb


def plane(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 2 - 1
    return torch.cat([xy, torch.zeros(n, 1)], 1)


def exact_cdist(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def write_points_shard(root, counts=(500, 700, 300)):
    """A shard holding only what the reduced export keeps: points, point_offsets, uuids, groups."""
    split = root / "train"
    split.mkdir(parents=True)
    rng = np.random.default_rng(0)
    points = (rng.random((sum(counts), 3)) * 1.2 - 0.6).astype(np.float16)
    np.savez(split / "rg0000.npz", points=points, point_offsets=np.concatenate([[0], np.cumsum(counts)]),
             uuids=np.array([f"u{k}" for k in range(len(counts))]), groups=np.array(["animal", "humanoid", "animal"]))
    return str(root)


def test_reads_points_only_shard(tmp_path):
    ds = SurfaceDataset(write_points_shard(tmp_path), "train", num_points=256, augment=False)
    assert len(ds) == 3 and ds[0]["points"].shape == (256, 3) and len(ds.groups) == len(ds)


def test_samples_with_replacement_when_points_are_missing(tmp_path):
    ds = SurfaceDataset(write_points_shard(tmp_path), "train", num_points=1000, augment=False)
    assert ds[2]["points"].shape == (1000, 3)


def test_augmented_cloud_fits_unit_sphere(tmp_path):
    ds = SurfaceDataset(write_points_shard(tmp_path), "train", num_points=256)
    for i in range(len(ds)):
        assert ds[i]["points"].norm(dim=1).max() <= 1.0 + 1e-5


def test_zero_noise_returns_clean_points():
    clean = torch.rand(2, 500, 3)
    noisy = perturb(clean, 200, PerturbConfig(sigma_min=0, sigma_max=0, tail_fraction=0))
    assert noisy.shape == (2, 200, 3)
    assert exact_cdist(noisy, clean).min(dim=2).values.max() < 1e-6


def test_noise_grows_with_sigma():
    clean = plane(4096)[None]
    d = [perturb(clean, 1024, PerturbConfig(s, s, 0, 1))[..., 2].abs().median() for s in (0.01, 0.05)]   # distance to the plane
    assert d[1] > 3 * d[0]


def test_perturb_is_deterministic_with_generator():
    clean = torch.rand(1, 300, 3)
    a, b = (perturb(clean, 100, PerturbConfig(), torch.Generator().manual_seed(0)) for _ in range(2))
    assert torch.equal(a, b)

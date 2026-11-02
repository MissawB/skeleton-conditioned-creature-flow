import numpy as np
import torch
from scripts.chimera_plates import blend_codes, continuity, faded_cloud, perceived_share
from tests.test_axl_dataset import _cache


def test_blend_codes_keeps_the_weighted_norm():
    z_a, z_b = torch.tensor([[3.0, 0.0]]), torch.tensor([[0.0, 4.0]])
    assert torch.isclose(blend_codes(z_a, z_b, 0.5).norm(), torch.tensor(3.5))
    assert torch.equal(blend_codes(z_a, z_b, 1.0), z_a)


def test_perceived_share():
    a = torch.rand(300, 3)
    b = a + torch.tensor([1.0, 0, 0])
    assert abs(perceived_share(a, a, b) - 1) < 1e-3 and abs(perceived_share(b, a, b)) < 1e-3   # cdist noise on equal clouds
    assert abs(perceived_share(a + torch.tensor([0.5, 0, 0]), a, b) - 0.5) < 0.05


def test_continuity_flags_a_jump():
    base = torch.rand(200, 3)
    shifts = [0.0, 0.01, 0.02, 0.03, 0.13, 0.14, 0.15]
    clouds = [base + torch.tensor([s, 0, 0]) for s in shifts]
    out = continuity(clouds)
    assert len(out["steps"]) == 6 and out["max_over_median"] > 5


def test_faded_cloud_falls_back_when_everything_fades(tmp_path):
    from data.axl.dataset import AXLDataset
    ds = AXLDataset(str(_cache(tmp_path)), "train", num_points=256, augment=False)
    quad = list(ds.uuids).index("quad")
    presence = np.zeros(35, np.float32)
    presence[0] = 1
    cloud = faded_cloud(ds, quad, presence, 128, np.random.default_rng(0))
    assert cloud.shape == (128, 3) and np.isfinite(cloud).all()

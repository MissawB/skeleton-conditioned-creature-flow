import numpy as np
import torch
from scripts.chimera_n_plates import blend_codes_n, perceived_shares, random_recipe
from scripts.chimera_plates import blend_codes


def test_blend_codes_n_matches_two_parent_blend():
    z_a, z_b = torch.randn(1, 8), torch.randn(1, 8)
    assert torch.allclose(blend_codes_n([z_a, z_b], [0.3, 0.7]), blend_codes(z_a, z_b, 0.3), atol=1e-6)


def test_perceived_shares():
    gens = [torch.rand(200, 3) + torch.tensor([k, 0.0, 0.0]) for k in range(3)]
    shares = perceived_shares(gens[1], gens)
    assert abs(shares.sum() - 1) < 1e-6 and shares[1] > 0.99


class _FakeDataset:
    def __init__(self):
        self.groups = np.array(["animal"] * 70 + ["humanoid"] * 30)
        self.uuids = np.array([f"u{k}" for k in range(100)])

    def __len__(self):
        return 100


def test_random_recipe_rules():
    ds = _FakeDataset()
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = random_recipe(ds, rng)
        assert 2 <= len(r.uuids) <= 4 and len(set(r.uuids)) == len(r.uuids)
        assert sum(ds.groups[int(u[1:])] == "humanoid" for u in r.uuids) <= 1
        assert min(r.weights) > 0 and abs(sum(r.weights) - 1) < 1e-9
    assert str(random_recipe(ds, np.random.default_rng(7))) == str(random_recipe(ds, np.random.default_rng(7)))

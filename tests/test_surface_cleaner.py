import torch
from data.surfaces import PerturbConfig, perturb
from models.surface_cleaner import CleanerTraining, SurfaceCleaner


def plane(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 2 - 1
    return torch.cat([xy, torch.zeros(n, 1)], 1)


def randomized(cleaner, seed=0):
    """The final layer starts at zero (no displacement); give it random weights so the tests see a real output."""
    torch.manual_seed(seed)
    for p in cleaner.head[-1].parameters():
        torch.nn.init.normal_(p, std=0.1)
    return cleaner.eval()


def train(training, batch_fn, steps):
    opt = torch.optim.Adam(training.model.parameters(), lr=2e-3)
    for _ in range(steps):
        opt.zero_grad()
        training.loss_from_batch(batch_fn()).backward()
        opt.step()


def test_initial_displacement_is_zero():
    assert SurfaceCleaner()(torch.rand(2, 300, 3)).abs().max() == 0


def test_fewer_points_than_k():
    assert SurfaceCleaner(k=64)(torch.rand(1, 20, 3)).shape == (1, 20, 3)


def test_prediction_is_local():
    c = randomized(SurfaceCleaner(k=16))
    x = torch.rand(1, 200, 3) * 0.2
    far = torch.cat([x, torch.rand(1, 50, 3) + 5], 1)
    moved = far.clone()
    moved[:, 200:] += 3
    with torch.no_grad():
        assert torch.allclose(c(far)[:, :200], c(moved)[:, :200], atol=1e-6)


def test_translation_invariant():
    c = randomized(SurfaceCleaner(k=16))
    x = torch.rand(1, 200, 3)
    with torch.no_grad():
        assert torch.allclose(c(x), c(x + 0.7), atol=1e-5)


def test_query_idx_matches_full_forward():
    c = randomized(SurfaceCleaner(k=16))
    x = torch.rand(2, 300, 3)
    q = torch.randint(0, 300, (2, 40))
    with torch.no_grad():
        assert torch.allclose(c(x, query_idx=q), torch.gather(c(x), 1, q[..., None].expand(-1, -1, 3)), atol=1e-6)


def test_clean_applies_each_pass():
    c = randomized(SurfaceCleaner(k=8))
    x = torch.rand(1, 100, 3)
    with torch.no_grad():
        once = x + c(x)
        assert torch.allclose(c.clean(x, passes=1), once, atol=1e-6)
        assert torch.allclose(c.clean(x, passes=2), once + c(once), atol=1e-6)


def test_learns_to_flatten_a_noisy_plane():
    torch.manual_seed(0)
    cfg = PerturbConfig(0.02, 0.02, 0, 1)
    tr = CleanerTraining(SurfaceCleaner(k=16, hidden=32), cfg, densities=(512,), queries=256)
    train(tr, lambda: {"points": plane(2048, seed=int(torch.randint(0, 10 ** 6, ())))[None].repeat(4, 1, 1)}, steps=300)
    noisy = perturb(plane(2048, seed=123)[None], 512, cfg, torch.Generator().manual_seed(1))
    assert tr.model.clean(noisy, passes=1)[..., 2].abs().median() < 0.5 * noisy[..., 2].abs().median()

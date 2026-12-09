import pickle
import numpy as np
import pyarrow.parquet as pq
import torch
from data.axl.build import build_split
from data.axl.dataset import AXLDataset, collate_skeletons
from data.smal_quadrupeds import PARENT_INDICES, SMALQuadrupedGenerator
from models.creature_dit import CreatureDiT
from models.creature_flow import CreatureFlowMatching
from models.shape_encoder import ShapeEncoder
from tests.axl_fixtures import prism_model, write_mirror


def _cache(tmp_path):
    joints = SMALQuadrupedGenerator(seed=0).generate_instance("felidae")["joints"]
    models = [prism_model(joints, np.array(PARENT_INDICES), "quad"),
              prism_model(np.array([[0, 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick")]
    write_mirror(tmp_path / "mirror", "train", models, {"quad": ["animal"], "stick": ["character"]})
    build_split("train", tmp_path / "cache", num_points=512, open_fn=lambda p: pq.ParquetFile(tmp_path / "mirror" / p))
    return str(tmp_path / "cache")


def _flow(hidden=32, layers=2):
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=hidden, num_layers=layers, num_heads=4, z_dim=8, data_scale=2.0)
    return CreatureFlowMatching(dit, ShapeEncoder(z_dim=8, hidden_dim=32, num_points=128), z_drop_prob=0.3)


def test_dataset_pickles_without_open_memmaps(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=64, augment=False)
    ds[0]
    assert ds._arrays
    assert pickle.loads(pickle.dumps(ds))._arrays == {}


def test_loss_from_batch_reports_fm_and_kl(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=128, augment=True)
    batch = collate_skeletons([ds[0], ds[1], ds[0]])
    fm = _flow()
    loss = fm.loss_from_batch(batch)
    assert torch.isfinite(loss) and {"fm", "kl"} <= set(fm.last_stats)


def test_creature_flow_overfits_two_creatures(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=256, augment=False)
    batch = collate_skeletons([ds[0], ds[1]])
    fm = _flow(hidden=64, layers=2)
    opt = torch.optim.Adam(fm.model.parameters(), lr=1e-3)
    first = None
    for step in range(300):
        opt.zero_grad()
        loss = fm.loss_from_batch(batch)
        loss.backward()
        opt.step()
        if first is None:
            first = fm.last_stats["fm"]
    assert fm.last_stats["fm"] < 0.5 * first
    _, points = fm.sample(batch["joints"], batch["parents"], batch["presence"], batch["joint_mask"], num_points=256)
    assert points.shape == (2, 256, 3) and torch.isfinite(points).all()


def test_deterministic_shape_code_is_the_encoder_mean(tmp_path):
    # A noisy z (VAE) was ignored by the model: from scratch, a deterministic code buys 4x more (6.8 % vs 1.6 %)
    ds = AXLDataset(_cache(tmp_path), "train", num_points=128, augment=False)
    batch = collate_skeletons([ds[0], ds[1]])
    fm = _flow()
    fm.z_drop_prob, fm.stochastic_z = 0.0, False
    seen = []
    fm.model.dit.z_proj.register_forward_hook(lambda m, inputs, out: seen.append(inputs[0].detach()))
    fm.loss_from_batch(batch)
    mu = fm.model.shape_encoder(batch["points"] * fm.model.data_scale)[0]
    assert torch.allclose(seen[0], mu, atol=1e-6)
    assert fm.last_stats["kl"] == 0.0


def _bone_batch(points):
    B = points.shape[0]
    return {"points": points, "joints": torch.tensor([[[0., -0.5, 0], [0., 0.5, 0], [0., 0, 0]]]).expand(B, -1, -1).clone(),
            "parents": torch.tensor([[-1, 0, -2]]).expand(B, -1).clone(), "presence": torch.ones(B, 3),
            "joint_mask": torch.tensor([[True, True, False]]).expand(B, -1).clone()}


def test_point_weights_grow_away_from_bones():
    from models.creature_flow import point_weights
    b = _bone_batch(torch.tensor([[[0., 0, 0], [0.5, 0, 0]]]))
    w = point_weights(b["points"], b["joints"], b["parents"], b["joint_mask"], far_weight=2.0, normalize=False)
    assert torch.allclose(w, torch.tensor([[1.0, 3.0]]))
    wn = point_weights(b["points"], b["joints"], b["parents"], b["joint_mask"], far_weight=2.0)
    assert torch.allclose(wn.mean(dim=1), torch.ones(1))


def _weighted_flow(far_weight=None):
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, data_scale=3.5)
    kwargs = {} if far_weight is None else {"far_weight": far_weight}
    return CreatureFlowMatching(dit, ShapeEncoder(z_dim=8), z_drop_prob=0.0, ot_iters=5, stochastic_z=False, **kwargs)


def _loss(fm, batch):
    torch.manual_seed(1)
    return fm.loss_from_batch(batch)


def test_far_weight_zero_keeps_loss():
    b = _bone_batch(torch.rand(2, 64, 3) - 0.5)
    assert torch.equal(_loss(_weighted_flow(), b), _loss(_weighted_flow(0.0), b))


def test_far_weight_changes_nothing_when_every_point_is_on_the_bones():
    pts = torch.zeros(2, 64, 3)
    pts[..., 1] = torch.linspace(-0.5, 0.5, 64)
    b = _bone_batch(pts)
    assert torch.allclose(_loss(_weighted_flow(0.0), b), _loss(_weighted_flow(3.0), b), atol=1e-6)


def test_far_weight_raises_the_loss_share_of_far_points():
    pts = torch.rand(2, 64, 3) - 0.5
    b = _bone_batch(pts)
    assert not torch.allclose(_loss(_weighted_flow(0.0), b), _loss(_weighted_flow(3.0), b))


def test_sample_from_a_start_cloud_runs_only_the_steps_after_t0():
    fm = _flow()
    calls = []
    fm.model.dit.forward = lambda x, t, *a, **k: (calls.append(float(t[0])), torch.zeros_like(x))[1]
    joints, parents = torch.tensor([[[0., 0, 0], [0., 0.5, 0]]]), torch.tensor([[-1, 0]])
    presence, mask = torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool)
    start = torch.rand(1, 64, 3)
    g = torch.Generator().manual_seed(0)
    _, out = fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.7, generator=g)
    s = fm.model.data_scale
    noise = torch.randn(1, 64, 3, generator=torch.Generator().manual_seed(0))[0]
    assert np.allclose(calls, [0.7, 0.8, 0.9])
    # Zero velocity keeps x_t0, whose noise is the drawn noise reordered (paired with the start by OT, as in training)
    used = ((out - 0.7 * start) * s / 0.3)[0]
    rows = lambda x: sorted(map(tuple, x.round(decimals=4).tolist()))
    assert rows(used) == rows(noise) and not torch.allclose(used, noise, atol=1e-4)
    again = fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.7, generator=torch.Generator().manual_seed(0))[1]
    assert torch.equal(out, again)                                  # a fixed draw gives the same creature


def _two_joint_rig():
    return (torch.tensor([[[0., 0, 0], [0., 0.5, 0]]]), torch.tensor([[-1, 0]]), torch.ones(1, 2),
            torch.ones(1, 2, dtype=torch.bool))


def test_masked_sample_keeps_unmasked_points_exactly_at_the_start():
    fm = _flow()
    fm.model.dit.forward = lambda x, t, *a, **k: torch.ones_like(x)
    joints, parents, presence, mask = _two_joint_rig()
    start = torch.rand(1, 64, 3)
    keep = torch.zeros(1, 64, dtype=torch.bool)
    keep[0, :5] = True
    out = fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.3, regenerate=keep,
                    generator=torch.Generator().manual_seed(0))[1]
    assert torch.equal(out[~keep], start[~keep])
    assert not torch.allclose(out[keep], start[keep])


def test_masked_sample_feeds_unmasked_points_on_their_path_at_each_step():
    fm = _flow()
    seen = {}
    fm.model.dit.forward = lambda x, t, *a, **k: (seen.__setitem__(round(float(t[0]), 3), x.clone()), torch.ones_like(x))[1]
    joints, parents, presence, mask = _two_joint_rig()
    start = torch.rand(1, 64, 3)
    keep = torch.zeros(1, 64, dtype=torch.bool)
    keep[0, :5] = True
    fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.3, regenerate=keep,
              generator=torch.Generator().manual_seed(0))
    s = fm.model.data_scale
    x1 = start * s
    noise = (seen[0.3] - 0.3 * x1) / 0.7                       # the OT-paired noise of the start
    for t in (0.5, 0.9):
        expected = (1 - t) * noise + t * x1
        assert torch.allclose(seen[t][~keep], expected[~keep], atol=1e-5)
        assert not torch.allclose(seen[t][keep], expected[keep], atol=1e-3)


def test_empty_mask_returns_the_start_and_full_mask_equals_plain_sdedit():
    fm = _flow()
    joints, parents, presence, mask = _two_joint_rig()
    start = torch.rand(1, 64, 3)
    run = lambda keep: fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.3, regenerate=keep,
                                 generator=torch.Generator().manual_seed(0))[1]
    assert torch.equal(run(torch.zeros(1, 64, dtype=torch.bool)), start)
    assert torch.equal(run(torch.ones(1, 64, dtype=torch.bool)), run(None))


def test_single_point_mask_runs_and_is_reproducible():
    fm = _flow()
    joints, parents, presence, mask = _two_joint_rig()
    start = torch.rand(1, 64, 3)
    keep = torch.zeros(1, 64, dtype=torch.bool)
    keep[0, 7] = True
    run = lambda: fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.3, regenerate=keep,
                            generator=torch.Generator().manual_seed(0))[1]
    a = run()
    assert torch.equal(a, run()) and torch.equal(a[~keep], start[~keep])


def test_mask_without_start_is_refused():
    fm = _flow()
    joints, parents, presence, mask = _two_joint_rig()
    import pytest
    with pytest.raises(ValueError):
        fm.sample(joints, parents, presence, mask, num_points=8, regenerate=torch.ones(1, 8, dtype=torch.bool))

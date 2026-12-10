import numpy as np
import torch
from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow, normalize_stats
from models.bone_fields import BoneFieldAE
from models.shape_encoder import ShapeEncoder

A, C, D = 4, 8, 6


def _flow(z_dropout=0.0, hidden=32, layers=2):
    torch.manual_seed(0)
    denoiser = BoneCodeDenoiser(hidden=hidden, layers=layers, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8)
    return BoneCodeFlow(denoiser, ShapeEncoder(z_dim=8, hidden_dim=16, num_points=64), z_dropout=z_dropout)


def _awake():
    """A flow whose velocities are not zero: its outputs start at zero, so an untrained one just returns its noise."""
    flow = _flow().eval()
    for layer in (flow.denoiser.code_out, flow.denoiser.anchor_out):
        torch.nn.init.normal_(layer.weight, std=0.5)
    for block in flow.denoiser.blocks:
        torch.nn.init.normal_(block.modulation.weight, std=0.1)
    return flow


def _rig(J=3):
    joints = torch.zeros(1, J, 3)
    joints[0, :, 1] = torch.linspace(0, 1, J)
    parents = (torch.arange(J) - 1)[None]
    return joints, parents, torch.ones(1, J), torch.ones(1, J, dtype=torch.bool)


def _batch(padded=False):
    g = torch.Generator().manual_seed(0)
    joints, parents, presence, mask = _rig()
    codes, positions, latents = torch.randn(1, 3, C, generator=g), torch.randn(1, 3, A, 3, generator=g), torch.randn(1, 3, A, D, generator=g)
    batch = dict(codes=codes, positions=positions, latents=latents, joints=joints, parents=parents, presence=presence,
                 joint_mask=mask, points=torch.rand(1, 64, 3, generator=g))
    if padded:
        pad = lambda x, v=0: torch.cat([x, torch.full((1, 2, *x.shape[2:]), float(v), dtype=x.dtype)], 1)
        for k in ("codes", "positions", "latents", "joints", "presence"):
            batch[k] = pad(batch[k])
        batch["parents"], batch["joint_mask"] = pad(parents, -2), pad(mask, 0)
    return batch


def test_loss_is_finite_and_padded_joints_do_not_count():
    flow = _flow()
    torch.manual_seed(1)
    a = flow.loss(_batch())
    torch.manual_seed(1)
    b = flow.loss(_batch(padded=True))
    assert torch.isfinite(a) and a > 0
    assert (flow.loss({**_batch(padded=True), "codes": _batch(padded=True)["codes"].clone()})).item() > 0
    garbage = _batch(padded=True)
    garbage["codes"][0, 3:] = 1e6
    garbage["positions"][0, 3:] = 1e6
    garbage["latents"][0, 3:] = 1e6
    torch.manual_seed(1)
    assert torch.isclose(flow.loss(garbage), b, atol=1e-4)


def test_normalize_stats_and_targets_round_trip():
    targets = {"a": {"codes": np.ones((2, C)), "positions": np.zeros((2, A, 3)), "latents": np.ones((2, A, D)) * 2},
               "b": {"codes": np.ones((3, C)) * 3, "positions": np.ones((3, A, 3)), "latents": np.ones((3, A, D)) * 4}}
    stats = normalize_stats(targets)
    assert stats["codes_mean"].shape == (C,) and stats["positions_mean"].shape == (3,) and stats["latents_std"].shape == (D,)
    assert np.isclose(stats["codes_mean"][0], (2 + 9) / 5)
    assert (stats["positions_std"] > 0).all()
    flow = _flow()
    flow.set_stats(stats)
    assert torch.allclose(flow.code_mean, torch.as_tensor(stats["codes_mean"], dtype=torch.float32))


def test_sample_is_decodable():
    flow = _flow().eval()
    joints, parents, presence, mask = _rig()
    codes, (positions, latents) = flow.sample(joints, parents, presence, mask, torch.zeros(1, 8), seed=0, steps=3)
    assert codes.shape == (1, 3, C) and positions.shape == (1, 3, A, 3) and latents.shape == (1, 3, A, D)
    ae = BoneFieldAE(code_dim=C, hidden=16, encoder="resnet", anchors=A, anchor_dim=D, k_nearest=2).eval()
    logits = ae.decode((codes, (positions, latents)), joints, parents, mask, torch.rand(1, 32, 3))
    assert torch.isfinite(logits).all()


def test_same_seed_same_creature_across_padding_and_batch():
    flow = _awake()
    joints, parents, presence, mask = _rig()
    alone = flow.sample(joints, parents, presence, mask, torch.zeros(1, 8), seed=7, steps=3)
    b = _batch(padded=True)
    other = torch.zeros(1, 5, 3)
    other[0, :, 0] = torch.linspace(0, 1, 5)
    joints2 = torch.cat([b["joints"], other])
    parents2 = torch.cat([b["parents"], (torch.arange(5) - 1)[None]])
    presence2 = torch.ones(2, 5) * torch.cat([b["presence"], torch.ones(1, 5)])
    mask2 = torch.cat([b["joint_mask"], torch.ones(1, 5, dtype=torch.bool)])
    batched = flow.sample(joints2, parents2, presence2, mask2, torch.zeros(2, 8), seed=7, steps=3)
    assert torch.allclose(alone[0][0], batched[0][0, :3], atol=1e-4)
    assert torch.allclose(alone[1][0][0], batched[1][0][0, :3], atol=1e-4)
    assert torch.allclose(alone[1][1][0], batched[1][1][0, :3], atol=1e-4)


def test_different_seed_differs():
    flow = _flow().eval()
    rig = _rig()
    a = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3)
    b = flow.sample(*rig, torch.zeros(1, 8), seed=1, steps=3)
    assert not torch.allclose(a[0], b[0], atol=1e-3)


def test_runs_past_the_largest_training_rig():
    flow = _flow().eval()
    out = flow.sample(*_rig(282), torch.zeros(1, 8), seed=0, steps=2)
    assert out[0].shape == (1, 282, C) and torch.isfinite(out[1][1]).all()


def test_null_z_when_none():
    flow = _awake()
    rig = _rig()
    a = flow.sample(*rig, None, seed=0, steps=2)
    b = flow.sample(*rig, flow.null_z[None], seed=0, steps=2)
    assert torch.allclose(a[0], b[0])


def test_presence_reaches_the_model():
    flow = _awake()
    joints, parents, presence, mask = _rig()
    a = flow.sample(joints, parents, presence, mask, torch.zeros(1, 8), seed=0, steps=2)
    b = flow.sample(joints, parents, presence * 0.2, mask, torch.zeros(1, 8), seed=0, steps=2)
    assert not torch.allclose(a[0], b[0], atol=1e-5)


def test_overfits_one_creature():
    flow = _flow(hidden=64, layers=2)
    batch = _batch()
    opt = torch.optim.Adam(flow.parameters(), lr=2e-3)
    first = flow.loss(batch).item()
    for _ in range(300):
        loss = flow.loss(batch)
        opt.zero_grad(); loss.backward(); opt.step()
    last = np.mean([flow.loss(batch).item() for _ in range(20)])
    assert last < first / 5


def _targets(tmp_path):
    from data.axl.code_targets import build_split
    from data.axl.fields_dataset import FieldDataset
    from tests.test_train_fields import _fields
    cache, fields = _fields(tmp_path)
    torch.manual_seed(0)
    ae = BoneFieldAE(code_dim=C, hidden=16, enc_layers=2, dec_layers=2, fourier=2, k_nearest=4, encoder="resnet", anchors=A, anchor_dim=D).eval()
    build_split(ae, FieldDataset(fields, cache, "train", num_surface=128), tmp_path / "targets", "train", steps=1, device="cpu")
    return cache, str(tmp_path / "targets")


def test_code_dataset_matches_rig_and_pads(tmp_path):
    from data.axl.code_dataset import CodeDataset, collate_codes
    cache, targets = _targets(tmp_path)
    ds = CodeDataset(cache, targets, "train", num_cloud=64)
    assert len(ds) >= 2 and ds.groups.shape == (len(ds),)
    batch = collate_codes([ds[0], ds[1]])
    J = batch["joints"].shape[1]
    assert batch["codes"].shape == (2, J, C) and batch["positions"].shape == (2, J, A, 3) and batch["latents"].shape == (2, J, A, D)
    assert batch["points"].shape == (2, 64, 3) and batch["joint_mask"].any(1).all()
    assert torch.isfinite(_flow().loss({k: batch[k] for k in ("codes", "positions", "latents", "joints", "parents", "presence", "joint_mask", "points")}))


def test_code_dataset_refuses_targets_of_another_rig(tmp_path):
    import pytest
    from data.axl.code_dataset import CodeDataset
    cache, targets = _targets(tmp_path)
    ds = CodeDataset(cache, targets, "train", num_cloud=64)
    u = ds.items[0][0]
    ds.targets[u] = {k: (v[:-1] if hasattr(v, "shape") else v) for k, v in ds.targets[u].items()}
    with pytest.raises(ValueError, match="joints"):
        ds[0]


def test_overfit_uuids_keeps_big_rigs_and_animals():
    from types import SimpleNamespace
    from data.axl.code_dataset import overfit_uuids
    n = 400
    groups = np.array(["animal" if i % 4 == 0 else "humanoid" for i in range(n)])
    counts = np.array([100 if i % 20 == 0 else 50 for i in range(n)])
    ds = SimpleNamespace(groups=groups, items=[(f"u{i}", i) for i in range(n)], joint_counts=lambda: counts)
    picked = overfit_uuids(ds, 100, animals=50, big=10, big_above=75)
    ids = [int(u[1:]) for u in picked]
    assert len(ids) == 100 and sum(counts[i] > 75 for i in ids) >= 10 and sum(groups[i] == "animal" for i in ids) >= 50
    assert picked == overfit_uuids(ds, 100, animals=50, big=10, big_above=75)


def test_train_code_flow_resumes(tmp_path, monkeypatch):
    import os, sys, yaml
    from scripts.train_code_flow import main
    cache, targets = _targets(tmp_path)
    cfg = {"data": {"cache_dir": cache, "targets_dir": targets, "num_cloud": 64, "num_workers": 0},
           "model": {"z_dropout": 0.1, "shape_encoder": {"hidden_dim": 16, "num_points": 64},
                     "denoiser": {"hidden": 32, "layers": 1, "heads": 4, "anchors": A, "code_dim": C, "anchor_dim": D, "z_dim": 8}},
           "training": {"batch_size": 2, "micro_batch": 1, "learning_rate": 0.001, "num_epochs": 1, "save_every": 1, "checkpoint_dir": str(tmp_path / "ckpt"), "device": "cpu"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path)])
    main()
    cfg["training"]["num_epochs"] = 2
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path), "--resume"])
    main()
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["model_epoch_001.pt", "model_epoch_002.pt"]


def test_latest_checkpoint_orders_epochs_as_numbers(tmp_path):
    from scripts.train_code_flow import latest_checkpoint
    assert latest_checkpoint(str(tmp_path)) is None
    for epoch in (100, 900, 1000):
        (tmp_path / f"model_epoch_{epoch:03d}.pt").write_text("x")
    assert latest_checkpoint(str(tmp_path)).endswith("model_epoch_1000.pt")


def test_head_weight_one_is_the_plain_loss():
    flow = _flow()
    batch = _batch()
    torch.manual_seed(1)
    plain = flow.loss(batch)
    torch.manual_seed(1)
    weighted = flow.loss({**batch, "head": torch.tensor([[True, False, False]])}, head_weight=1.0)
    assert torch.isclose(plain, weighted, atol=1e-6)


def test_head_weight_counts_the_head_joints_more():
    flow = _flow()                                   # untrained: velocities are zero, the error is the target itself
    batch = _batch()
    batch["codes"][0, 0] += 10.0                      # joint 0 is far off, the others are not
    losses = {}
    for name, head in (("plain", None), ("off_joint_head", [True, False, False]), ("quiet_joint_head", [False, False, True])):
        torch.manual_seed(1)
        b = batch if head is None else {**batch, "head": torch.tensor([head])}
        losses[name] = flow.loss(b, head_weight=4.0).item()
    assert losses["off_joint_head"] > losses["plain"] > losses["quiet_joint_head"]


def test_code_dataset_gives_head_joints_padded_with_false(tmp_path):
    from data.axl.code_dataset import CodeDataset, collate_codes
    cache, targets = _targets(tmp_path)
    ds = CodeDataset(cache, targets, "train", num_cloud=64, head_masks=True)
    items = [ds[0], ds[1]]
    for item in items:
        assert item["head"].dtype == torch.bool and item["head"].shape == (len(item["joints"]),)
    batch = collate_codes(items)
    assert batch["head"].shape == batch["joint_mask"].shape and not (batch["head"] & ~batch["joint_mask"]).any()
    assert "head" not in CodeDataset(cache, targets, "train", num_cloud=64)[0]


def test_train_code_flow_starts_from_another_run_with_a_fresh_schedule(tmp_path, monkeypatch):
    import os, sys, yaml
    from scripts.train_code_flow import main
    cache, targets = _targets(tmp_path)
    cfg = {"data": {"cache_dir": cache, "targets_dir": targets, "num_cloud": 64, "num_workers": 0},
           "model": {"z_dropout": 0.1, "shape_encoder": {"hidden_dim": 16, "num_points": 64},
                     "denoiser": {"hidden": 32, "layers": 1, "heads": 4, "anchors": A, "code_dim": C, "anchor_dim": D, "z_dim": 8}},
           "training": {"batch_size": 2, "micro_batch": 1, "learning_rate": 0.001, "num_epochs": 1, "save_every": 1,
                        "checkpoint_dir": str(tmp_path / "first"), "device": "cpu"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path)])
    main()
    first = str(tmp_path / "first" / "model_epoch_001.pt")
    cfg["training"].update(checkpoint_dir=str(tmp_path / "second"), init_from=first, learning_rate=0.0, head_weight=4.0)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    main()
    assert os.listdir(tmp_path / "second") == ["model_epoch_001.pt"]
    a = torch.load(first, weights_only=False)["model"]
    b = torch.load(tmp_path / "second" / "model_epoch_001.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)      # lr 0: the second run is the first one, loaded


def test_guidance_one_is_the_plain_sample_and_zero_is_the_null_code():
    flow = _awake()
    joints, parents, presence, mask = _rig()
    z = torch.randn(1, 8, generator=torch.Generator().manual_seed(3))
    plain = flow.sample(joints, parents, presence, mask, z, seed=0, steps=4)
    one = flow.sample(joints, parents, presence, mask, z, seed=0, steps=4, guidance=1.0)
    zero = flow.sample(joints, parents, presence, mask, z, seed=0, steps=4, guidance=0.0)
    null = flow.sample(joints, parents, presence, mask, None, seed=0, steps=4)
    flat = lambda s: torch.cat([s[0].flatten(), s[1][0].flatten(), s[1][1].flatten()])
    assert torch.allclose(flat(plain), flat(one), atol=1e-5)
    assert torch.allclose(flat(zero), flat(null), atol=1e-5)
    pushed = flow.sample(joints, parents, presence, mask, z, seed=0, steps=4, guidance=3.0)
    assert (flat(pushed) - flat(null)).norm() > (flat(plain) - flat(null)).norm()

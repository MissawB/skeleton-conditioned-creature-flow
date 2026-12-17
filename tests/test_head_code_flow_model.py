import numpy as np
import torch
from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow
from models.head_code_flow import HeadCodeFlow, LocalBoneEncoder
from models.shape_encoder import ShapeEncoder
from tests.test_bone_code_flow import A, C, D, _batch, _rig, _targets

L = 5


def _head_flow(local_dropout=0.0, awake=False):
    torch.manual_seed(0)
    denoiser = BoneCodeDenoiser(hidden=32, layers=2, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8, local_dim=L)
    flow = HeadCodeFlow(denoiser, ShapeEncoder(z_dim=8, hidden_dim=16, num_points=64), LocalBoneEncoder(L, hidden=16),
                        z_dropout=0.0, local_dropout=local_dropout)
    if awake:          # outputs and the joint code input start at zero: wake them so that the codes change the samples
        for layer in (flow.denoiser.code_out, flow.denoiser.anchor_out, flow.denoiser.local_in):
            torch.nn.init.normal_(layer.weight, std=0.5)
        for block in flow.denoiser.blocks:
            torch.nn.init.normal_(block.modulation.weight, std=0.1)
    return flow.eval()


def _local(J=3, K=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, J, K, 3, generator=g), torch.tensor([[K, 2, 0]])


def test_local_encoder_ignores_padding_and_codes_empty_joints():
    enc = LocalBoneEncoder(L, hidden=8)
    local, count = _local()
    a = enc(local, count)
    garbage = local.clone()
    garbage[0, 1, 2:] = 1e6
    garbage[0, 2] = 1e6
    b = enc(garbage, count)
    assert a.shape == (1, 3, L) and torch.isfinite(b).all()
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(a[0, 2], enc.empty)


def test_denoiser_without_local_dim_keeps_its_weights_and_starts_unchanged():
    torch.manual_seed(0)
    old = BoneCodeDenoiser(hidden=32, layers=1, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8)
    assert not any(k.startswith("local_in") for k in old.state_dict())
    new = BoneCodeDenoiser(hidden=32, layers=1, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8, local_dim=L)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert sorted(missing) == ["local_in.bias", "local_in.weight"] and not unexpected
    b = _batch()
    args = (b["codes"], b["positions"], b["latents"], torch.full((1,), 0.3), b["joints"], b["parents"], b["presence"], b["joint_mask"], torch.zeros(1, 8))
    for x, y in zip(old(*args), new(*args, local=torch.randn(1, 3, L))):
        assert torch.allclose(x, y, atol=1e-6)


def test_head_loss_is_finite_and_learns_from_the_joint_codes():
    flow = _head_flow(awake=True).train()        # zero outputs would pass no gradient back to the joint code input
    batch = {**_batch(), "local": _local()[0], "local_count": _local()[1]}
    loss = flow.loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and flow.denoiser.local_in.weight.grad.abs().sum() > 0


def test_head_loss_drops_the_joint_codes_to_null():
    flow = _head_flow(local_dropout=1.0).train()
    batch = {**_batch(), "local": _local()[0], "local_count": _local()[1]}
    flow.loss(batch).backward()
    assert flow.local_encoder.head[-1].weight.grad is None or flow.local_encoder.head[-1].weight.grad.abs().sum() == 0
    assert flow.null_local.grad is not None


def test_sample_reads_the_joint_codes_and_guidance_one_is_plain():
    flow = _head_flow(awake=True)
    rig = _rig()
    code = flow.encode_local(*_local())
    other = flow.encode_local(*_local(seed=1))
    a = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3, local=code)
    b = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3, local=other)
    null = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3)
    same = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3, local=flow.null_local.expand(1, 3, -1))
    plain = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3, local=code, guidance=1.0)
    zero = flow.sample(*rig, torch.zeros(1, 8), seed=0, steps=3, local=code, guidance=0.0)
    assert not torch.allclose(a[0], b[0], atol=1e-4)
    assert torch.allclose(null[0], same[0]) and torch.allclose(a[0], plain[0]) and torch.allclose(zero[0], null[0], atol=1e-5)


def test_head_crop_puts_the_neck_first_as_root():
    from data.axl.head_code_dataset import head_crop
    parents = np.array([-1, 0, 1, 2, 3, 2, 1])         # 0 root, 1 spine, 2 neck, 3 head, 4 jaw, 5 ear, 6 arm
    head = np.array([False, False, False, True, True, False, False])
    head[5] = False
    index, crop, is_head = head_crop(parents, head)
    assert index.tolist() == [2, 3, 4] and crop.tolist() == [-1, 0, 1] and is_head.tolist() == [False, True, True]
    rooted = head_crop(parents, np.ones(7, bool))
    assert rooted[0].tolist() == list(range(7)) and rooted[1].tolist() == parents.tolist() and rooted[2].all()


def test_local_clouds_are_in_the_joint_frame():
    from data.axl.head_code_dataset import local_clouds
    joints = np.array([[0, 0, 0], [0, 2, 0], [0, 4, 0]], np.float32)
    parents = np.array([-1, 0, 1])
    points = np.array([[0, 2, 0], [0, 3, 0], [5, 5, 5]], np.float32)
    owners = np.array([1, 1, 0])
    local, count = local_clouds(points, owners, joints, parents, np.array([1, 2]), np.random.default_rng(0), k=4)
    assert count.tolist() == [2, 0] and local.shape == (2, 4, 3)
    got = sorted(map(tuple, np.round(local[0, :2], 5)))
    assert got == [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]          # x along the bone, divided by its length 2
    assert not local[1].any()


def _head_of_last_joint(axl, i, max_share=0.6):
    """The tiny test rigs have no named head: their last joint (a leaf) stands for one."""
    J = len(axl.deformed(i, np.random.default_rng(0), augment=False)["joints"])
    mask = np.zeros(J, bool)
    mask[-1] = True
    return mask


def test_head_dataset_crops_targets_and_pads(tmp_path, monkeypatch):
    import data.axl.head_code_dataset as hcd
    monkeypatch.setattr(hcd, "head_joint_mask", _head_of_last_joint)
    cache, targets = _targets(tmp_path)
    ds = hcd.HeadCodeDataset(cache, targets, "train", num_cloud=64, local_points=8)
    item = ds[0]
    u = ds.items[0][0]
    n = len(item["joints"])
    assert n == 2 and item["head"].tolist() == [False, True] and item["parents"].tolist() == [-1, 0]
    assert torch.allclose(item["codes"], torch.from_numpy(ds.targets[u]["codes"][item["index"].numpy()].astype(np.float32)))
    assert item["local"].shape == (2, 8, 3) and (item["local_count"] <= 8).all()
    batch = hcd.collate_heads([ds[0], ds[1]])
    assert batch["local"].shape[:2] == batch["joint_mask"].shape and batch["local_count"].shape == batch["joint_mask"].shape
    flow = _head_flow().train()
    keys = ("codes", "positions", "latents", "joints", "parents", "presence", "joint_mask", "points", "local", "local_count")
    assert torch.isfinite(flow.loss({k: batch[k] for k in keys}))


def test_train_head_flow_starts_from_code_flow(tmp_path, monkeypatch):
    import os, sys, yaml
    import data.axl.head_code_dataset as hcd
    from scripts.train_code_flow import main
    monkeypatch.setattr(hcd, "head_joint_mask", _head_of_last_joint)
    cache, targets = _targets(tmp_path)
    denoiser = {"hidden": 32, "layers": 1, "heads": 4, "anchors": A, "code_dim": C, "anchor_dim": D, "z_dim": 8}
    cfg = {"data": {"cache_dir": cache, "targets_dir": targets, "num_cloud": 64, "num_workers": 0},
           "model": {"z_dropout": 0.1, "shape_encoder": {"hidden_dim": 16, "num_points": 64}, "denoiser": denoiser},
           "training": {"batch_size": 2, "micro_batch": 1, "learning_rate": 0.001, "num_epochs": 1, "save_every": 1,
                        "checkpoint_dir": str(tmp_path / "base"), "device": "cpu"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path)])
    main()
    cfg["model"] = {**cfg["model"], "kind": "head", "local_encoder": {"hidden": 8}, "denoiser": {**denoiser, "local_dim": L}}
    cfg["data"]["local_points"] = 8
    cfg["training"] = {**cfg["training"], "init_from": str(tmp_path / "base" / "model_epoch_001.pt"), "checkpoint_dir": str(tmp_path / "head")}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    main()
    state = torch.load(tmp_path / "head" / "model_epoch_001.pt", map_location="cpu", weights_only=False)["model"]
    assert "denoiser.local_in.weight" in state and "null_local" in state and any(k.startswith("local_encoder.") for k in state)


def test_hybrid_codes_replace_only_the_head_joints(monkeypatch):
    import scripts.eval_head_flow as ehf
    from scripts.eval_head_flow import hybrid_codes
    monkeypatch.setattr(ehf, "_device", "cpu")                    # CPU tensors, even with a GPU on the machine
    target = {"codes": np.zeros((5, C)), "positions": np.zeros((5, A, 3)), "latents": np.zeros((5, A, D))}
    index, head = np.array([2, 3, 4]), np.array([False, True, True])
    generated = (torch.ones(1, 3, C), (torch.ones(1, 3, A, 3) * 2, torch.ones(1, 3, A, D) * 3))
    codes, (positions, latents) = hybrid_codes(target, index, head, generated)
    assert codes[0, :, 0].tolist() == [0, 0, 0, 1, 1]
    assert positions[0, :, 0, 0].tolist() == [0, 0, 0, 2, 2] and latents[0, :, 0, 0].tolist() == [0, 0, 0, 3, 3]


def test_joint_code_gain_compares_on_the_same_noise_and_restores_the_flow():
    from scripts.train_code_flow import joint_code_gain
    flow = _head_flow(local_dropout=0.1).train()
    batch = {**_batch(), "local": _local()[0], "local_count": _local()[1]}
    with_codes, without = joint_code_gain(flow, batch, seeds=2)
    assert abs(with_codes - without) < 1e-6           # the joint code input starts at zero: no gap yet
    assert flow.training and flow.local_dropout == 0.1
    awake = _head_flow(local_dropout=0.1, awake=True)
    a, b = joint_code_gain(awake, batch, seeds=2)
    assert a != b


def test_denoiser_dropout_loads_old_weights_and_is_off_in_eval():
    torch.manual_seed(0)
    old = BoneCodeDenoiser(hidden=32, layers=1, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8)
    new = BoneCodeDenoiser(hidden=32, layers=1, heads=4, anchors=A, code_dim=C, anchor_dim=D, z_dim=8, dropout=0.5)
    new.load_state_dict(old.state_dict())          # strict: dropout renames no weight
    for block in (*old.blocks, *new.blocks):       # wake the blocks, whose modulation starts at zero
        torch.nn.init.normal_(block.modulation.weight, std=0.1)
    new.load_state_dict(old.state_dict())
    old.eval(), new.eval()
    b = _batch()
    args = (b["codes"], b["positions"], b["latents"], torch.full((1,), 0.3), b["joints"], b["parents"], b["presence"], b["joint_mask"], torch.zeros(1, 8))
    for x, y in zip(old(*args), new(*args)):
        assert torch.allclose(x, y, atol=1e-6)


def test_augment_local_keeps_padding_and_a_share_of_the_points():
    from data.axl.head_code_dataset import augment_local
    local = torch.zeros(3, 10, 3)
    local[0, :10] = torch.randn(10, 3)
    local[1, :4] = torch.randn(4, 3)
    count = torch.tensor([10, 4, 0])
    out, n = augment_local(local, count, np.random.default_rng(0), 0.0, 0.5)
    assert 5 <= int(n[0]) <= 10 and 2 <= int(n[1]) <= 4 and int(n[2]) == 0
    for j in range(2):                        # without noise: some of its own points, padding zero
        kept = out[j, :int(n[j])]
        assert all(any(torch.equal(p, q) for q in local[j, :int(count[j])]) for p in kept)
        assert (out[j, int(n[j]):] == 0).all()
    assert (out[2] == 0).all()
    noisy, m = augment_local(local, count, np.random.default_rng(0), 0.1, 1.0)
    assert m.tolist() == [10, 4, 0] and (noisy[0] != local[0]).any() and (noisy[2] == 0).all()


def test_train_head_flow_regularised_keeps_the_best_probe(tmp_path, monkeypatch):
    import sys, yaml
    import data.axl.head_code_dataset as hcd
    from scripts.train_code_flow import main
    import data.axl.code_targets as ct
    monkeypatch.setattr(hcd, "head_joint_mask", _head_of_last_joint)
    cache, targets = _targets(tmp_path)
    plain = hcd.HeadCodeDataset
    monkeypatch.setattr(hcd, "HeadCodeDataset", lambda c, t, split, **kw: plain(c, t, "train", **kw))   # the fixture has no test split
    load = ct.load_targets
    monkeypatch.setattr(ct, "load_targets", lambda folder, split: load(folder, "train"))
    denoiser = {"hidden": 32, "layers": 1, "heads": 4, "anchors": A, "code_dim": C, "anchor_dim": D, "z_dim": 8, "local_dim": L, "dropout": 0.1}
    cfg = {"data": {"cache_dir": cache, "targets_dir": targets, "num_cloud": 64, "num_workers": 0, "local_points": 8,
                    "local_jitter": 0.05, "local_keep": 0.5, "probe": 4, "probe_every": 1},
           "model": {"kind": "head", "z_dropout": 0.1, "shape_encoder": {"hidden_dim": 16, "num_points": 64},
                     "local_encoder": {"hidden": 8}, "denoiser": denoiser},
           "training": {"batch_size": 2, "micro_batch": 0, "learning_rate": 0.001, "weight_decay": 0.01, "num_epochs": 2,
                        "save_every": 1000, "keep_best": True, "checkpoint_dir": str(tmp_path / "reg"), "device": "cpu"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path)])
    main()
    best = torch.load(tmp_path / "reg" / "best.pt", map_location="cpu", weights_only=False)
    assert "optimizer" not in best and best["epoch"] in (1, 2) and np.isfinite(best["probe"])
    assert (tmp_path / "reg" / "model_epoch_002.pt").exists() and not (tmp_path / "reg" / "model_epoch_001.pt").exists()


def test_train_head_flow_frozen_learns_only_the_joint_code_path(tmp_path, monkeypatch):
    import sys, yaml
    import data.axl.head_code_dataset as hcd
    from scripts.train_code_flow import main
    monkeypatch.setattr(hcd, "head_joint_mask", _head_of_last_joint)
    cache, targets = _targets(tmp_path)
    denoiser = {"hidden": 32, "layers": 1, "heads": 4, "anchors": A, "code_dim": C, "anchor_dim": D, "z_dim": 8}
    cfg = {"data": {"cache_dir": cache, "targets_dir": targets, "num_cloud": 64, "num_workers": 0},
           "model": {"z_dropout": 0.1, "shape_encoder": {"hidden_dim": 16, "num_points": 64}, "denoiser": denoiser},
           "training": {"batch_size": 2, "micro_batch": 0, "learning_rate": 0.01, "num_epochs": 1, "save_every": 1,
                        "checkpoint_dir": str(tmp_path / "base"), "device": "cpu"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["t", "--config", str(path)])
    main()
    base = torch.load(tmp_path / "base" / "model_epoch_001.pt", map_location="cpu", weights_only=False)["model"]
    cfg["model"] = {**cfg["model"], "kind": "head", "local_encoder": {"hidden": 8}, "denoiser": {**denoiser, "local_dim": L}}
    cfg["data"]["local_points"] = 8
    cfg["training"] = {**cfg["training"], "num_epochs": 2, "init_from": str(tmp_path / "base" / "model_epoch_001.pt"),
                       "train_only": ["local_encoder.", "denoiser.local_in.", "null_local"], "checkpoint_dir": str(tmp_path / "frozen")}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    main()
    state = torch.load(tmp_path / "frozen" / "model_epoch_002.pt", map_location="cpu", weights_only=False)["model"]
    assert all(torch.equal(state[k], v) for k, v in base.items())          # code_flow's weights untouched
    assert state["denoiser.local_in.weight"].abs().sum() > 0               # the joint code input moved off zero


def test_head_reference_draws_train_creatures_with_a_head(tmp_path, monkeypatch):
    import sys
    import data.axl.code_dataset as cd
    from scripts.head_reference import main
    cache, targets = _targets(tmp_path)
    monkeypatch.setattr(cd, "head_joint_mask", _head_of_last_joint)
    out = tmp_path / "ref.npz"
    monkeypatch.setattr(sys, "argv", ["t", "--split", "train", "--count", "1", "--cache-dir", cache, "--targets-dir", targets, "--out", str(out)])
    main()
    ref = np.load(out)
    assert ref["real"].shape == (1, 8192, 3) and "gen" not in ref.files
    assert ref["uuids"].shape == ref["indices"].shape == ref["groups"].shape == (1,)


def test_head_code_noise_touches_only_the_head_joints_and_matches_the_error_size(monkeypatch):
    import types
    import scripts.eval_head_flow as ehf
    import scripts.head_code_noise as hcn
    from scripts.head_code_noise import noisy_codes, normalised_error, swapped_codes
    monkeypatch.setattr(ehf, "_device", "cpu")                    # CPU tensors, even with a GPU on the machine
    monkeypatch.setattr(hcn, "_device", "cpu")
    rng = np.random.default_rng(0)
    target = {"codes": rng.standard_normal((5, 4)).astype(np.float32), "positions": rng.standard_normal((5, 2, 3)).astype(np.float32),
              "latents": rng.standard_normal((5, 2, 6)).astype(np.float32)}
    flow = types.SimpleNamespace(code_std=torch.full((4,), 2.0), position_std=torch.full((2, 3), 0.5), latent_std=torch.ones(2, 6))
    index, head = np.array([4, 1, 2]), np.array([False, True, True])
    codes, (positions, latents) = noisy_codes(flow, target, index, head, [np.ones(4), np.ones((2, 3)), np.ones((2, 6))], 1.0, rng)
    assert codes.shape == (1, 3, 4) and positions.shape == (1, 3, 2, 3) and latents.shape == (1, 3, 2, 6)
    assert torch.equal(codes[0, 0], torch.from_numpy(target["codes"][4]))           # the neck keeps its target
    assert not torch.equal(codes[0, 1], torch.from_numpy(target["codes"][1]))
    zero = noisy_codes(flow, target, index, head, [np.ones(4), np.ones((2, 3)), np.ones((2, 6))], 0.0, rng)
    assert torch.equal(zero[0][0], torch.from_numpy(target["codes"][index]))
    generated = tuple(t + 1 for t in (codes,)) + ((positions + 1, latents + 1),)
    errors = normalised_error(flow, generated, target, index, head)
    assert errors[0].shape == (2, 4) and errors[1].shape == (2, 2, 3)
    swapped = swapped_codes(target, index, generated, "positions")
    assert torch.equal(swapped[1][0], generated[1][0])
    assert torch.equal(swapped[0][0], torch.from_numpy(target["codes"][index]))


def test_head_seed_spread_separates_pinned_from_free_samples():
    from scripts.head_seed_spread import spread
    rng = np.random.default_rng(0)
    pinned = spread([np.full((50, 4), 0.5)] * 4)                         # the same answer every time, off the target
    assert pinned["between"] == 0 and abs(pinned["to_target"] - 0.5) < 1e-9 and abs(pinned["mean_to_target"] - 0.5) < 1e-9
    free = spread([rng.standard_normal((2000, 4)) for _ in range(4)])    # independent draws around the target
    assert abs(free["between"] - np.sqrt(2)) < 0.05 and free["mean_to_target"] < 0.6


def test_head_encoder_ceiling_mixes_only_the_named_parts_of_the_head_joints():
    from scripts.head_encoder_ceiling import mixed_codes
    target = (torch.zeros(1, 4, 3), (torch.zeros(1, 4, 2, 3), torch.zeros(1, 4, 2, 5)))
    encoded = (torch.ones(1, 4, 3), (torch.ones(1, 4, 2, 3), torch.ones(1, 4, 2, 5)))
    codes, (positions, latents) = mixed_codes(target, encoded, np.array([1, 3]), ("latents",))
    assert codes.abs().sum() == 0 and positions.abs().sum() == 0
    assert latents[0, [1, 3]].eq(1).all() and latents[0, [0, 2]].eq(0).all()
    assert target[1][1].abs().sum() == 0                                  # the target is left untouched
    whole = mixed_codes(target, encoded, np.array([2]), ("codes", "positions", "latents"))
    assert whole[0][0, 2].eq(1).all() and whole[0][0, 0].eq(0).all() and whole[1][0][0, 2].eq(1).all()

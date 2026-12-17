import numpy as np
from pipeline.recognition import recognition


def _blob(centre, n=500, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 3)) * 0.05 + np.array(centre, float)


def _clouds():
    return [_blob([0, 0, 0]), _blob([1, 0, 0]), _blob([0, 1, 0]), _blob([1, 1, 0])]


def test_identical_clouds_are_recognized():
    real = _clouds()
    out = recognition(real, real, ["a", "a", "b", "b"], points=128)
    assert out["top1"] == 1.0 and out["top1_same_group"] == 1.0


def test_shuffled_clouds_are_not():
    real = _clouds()
    out = recognition(real[1:] + real[:1], real, ["a", "a", "b", "b"], points=128)
    assert out["top1"] == 0.0


def test_same_group_is_harder():
    real = [_blob([0, 0, 0]), _blob([0.3, 0, 0]), _blob([5, 0, 0]), _blob([5.3, 0, 0])]
    # Each generated creature sits nearer its group-mate than itself: right group only
    generated = [_blob([0.3, 0, 0], seed=1), _blob([0.0, 0, 0], seed=1), _blob([5.3, 0, 0], seed=1), _blob([5.0, 0, 0], seed=1)]
    wide = recognition(generated, real, ["a", "a", "b", "b"], points=128)
    assert wide["top1"] == 0.0 and wide["top1_same_group"] == 0.0
    # A wrong-group neighbour fools top1 but not the score within the group
    real2 = [_blob([0, 0, 0]), _blob([3, 0, 0]), _blob([0.2, 0, 0])]
    gen2 = [_blob([0.15, 0, 0], seed=2), _blob([3, 0, 0], seed=2), _blob([0.2, 0, 0], seed=2)]
    out = recognition(gen2, real2, ["a", "a", "b"], points=128)
    assert out["top1"] < 1.0 and out["top1_same_group"] == 1.0


def test_missing_surface_counts_as_a_miss():
    real = _clouds()
    out = recognition([None] + real[1:], real, ["a", "a", "b", "b"], points=128)
    assert out["top1"] == 0.75 and out["top1_same_group"] == 0.75


def test_creature_clouds_decode_samples_of_the_flow(monkeypatch):
    import torch
    import scripts.eval_code_flow as ecf
    monkeypatch.setattr(ecf, "_device", "cpu")                    # CPU models, even with a GPU on the machine
    from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow
    from models.bone_fields import BoneFieldAE
    from models.shape_encoder import ShapeEncoder
    from scripts.eval_code_flow import creature_clouds, target_surface
    torch.manual_seed(0)
    flow = BoneCodeFlow(BoneCodeDenoiser(hidden=16, layers=1, heads=2, anchors=2, code_dim=8, anchor_dim=4, z_dim=4), ShapeEncoder(z_dim=4, hidden_dim=8)).eval()
    ae = BoneFieldAE(code_dim=8, hidden=16, enc_layers=2, dec_layers=2, fourier=2, k_nearest=2, encoder="resnet", anchors=2, anchor_dim=4).eval()
    rig = {"joints": torch.tensor([[[0., 0, 0], [0., 0.4, 0], [0.3, 0.6, 0]]]), "parents": torch.tensor([[-1, 0, 1]])}
    clouds = creature_clouds(flow, ae, rig, None, [0, 1], resolution=12)
    assert len(clouds) == 2 and all(c is None or c.shape[1] == 3 for c in clouds)
    target = {"codes": np.zeros((3, 8)), "positions": np.zeros((3, 2, 3)), "latents": np.zeros((3, 2, 4))}
    out = target_surface(ae, target, rig, resolution=12)
    assert out is None or out.shape[1] == 3

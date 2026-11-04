from types import SimpleNamespace
import numpy as np
import torch
from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow
from models.shape_encoder import ShapeEncoder


def _flow():
    torch.manual_seed(0)
    return BoneCodeFlow(BoneCodeDenoiser(hidden=16, layers=1, heads=2, anchors=2, code_dim=8, anchor_dim=4, z_dim=4), ShapeEncoder(z_dim=4, hidden_dim=8, num_points=32)).eval()


def _clouds():
    g = np.random.default_rng(0)
    return [g.normal(size=(32, 3)).astype(np.float32), g.normal(size=(32, 3)).astype(np.float32) + 2]


def test_child_z_blends_codes_read_on_faded_clouds(monkeypatch):
    from scripts import chimera_plates
    from scripts.code_flow_chimera_plates import child_z
    clouds = _clouds()
    seen = []
    def faded(ds, i, presence, num, rng):
        seen.append((i, presence))
        return clouds[i]
    monkeypatch.setattr(chimera_plates, "faded_cloud", faded)
    flow = _flow()
    child = SimpleNamespace(parent_presence=[np.ones(3), np.zeros(3)])
    with torch.no_grad():
        z = child_z(flow, None, [0, 1], child, [1.0, 0.0], seed=0, device="cpu")
        first = flow.encode(torch.from_numpy(clouds[0])[None])
        mixed = child_z(flow, None, [0, 1], child, [0.5, 0.5], seed=0, device="cpu")
    assert torch.allclose(z, first, atol=1e-5)
    assert not torch.allclose(mixed, first, atol=1e-3)
    assert [s[0] for s in seen[:2]] == [0, 1] and (seen[1][1] == 0).all()     # each parent read with its own presence


def test_child_sample_runs_with_presence():
    from scripts.code_flow_chimera_plates import child_codes
    flow = _flow()
    child = SimpleNamespace(joints=np.array([[0., 0, 0], [0., 0.4, 0], [0.3, 0.6, 0]]), parents=np.array([-1, 0, 1]), presence=np.array([1., 1., 0.3], np.float32))
    codes, rig = child_codes(flow, child, torch.zeros(1, 4), seed=3, device="cpu")
    assert codes[0].shape == (1, 3, 8) and codes[1][0].shape == (1, 3, 2, 3) and rig["joints"].shape == (1, 3, 3)

import numpy as np
import pytest
import torch
from models.creature_dit import CreatureDiT
from scripts.export_onnx import export_velocity

ort = pytest.importorskip("onnxruntime")


def _inputs(n, j, seed):
    g = torch.Generator().manual_seed(seed)
    parents = torch.arange(j) - 1
    parents[1:] = torch.randint(0, j, (j - 1,), generator=g) % torch.arange(1, j)   # any tree: parent index < child
    return {"x_t": torch.randn(1, n, 3, generator=g), "t": torch.rand(1, generator=g),
            "joints": torch.randn(1, j, 3, generator=g) * 0.5, "parents": parents[None].long(),
            "presence": torch.ones(1, j), "joint_mask": torch.ones(1, j, dtype=torch.bool), "z": torch.randn(1, 8, generator=g)}


def _compare(path, dit, n, j, seed):
    inputs = _inputs(n, j, seed)
    with torch.no_grad():
        ref = dit(**inputs).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {k: v.numpy() for k, v in inputs.items()})[0]
    return np.abs(out - ref).max()


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, data_scale=2.0).eval()
    path = tmp_path_factory.mktemp("onnx") / "velocity.onnx"
    export_velocity(dit, str(path), num_points=2048, num_joints=32)
    return dit, path


def test_onnx_matches_torch(exported):
    dit, path = exported
    assert _compare(path, dit, 2048, 32, 0) < 1e-3


def test_onnx_matches_torch_on_other_sizes(exported):
    dit, path = exported
    assert _compare(path, dit, 4096, 7, 1) < 1e-3
    assert _compare(path, dit, 512, 60, 2) < 1e-3


@pytest.fixture(scope="module")
def exported_cleaner(tmp_path_factory):
    from models.surface_cleaner import SurfaceCleaner
    from scripts.export_onnx import export_cleaner
    torch.manual_seed(0)
    cleaner = SurfaceCleaner(k=16, hidden=32)
    for p in cleaner.head[-1].parameters():
        torch.nn.init.normal_(p, std=0.1)
    path = tmp_path_factory.mktemp("onnx") / "cleaner.onnx"
    export_cleaner(cleaner.eval(), str(path), num_points=2048)
    return cleaner, path


def _compare_cleaner(path, cleaner, n, seed):
    points = torch.rand(1, n, 3, generator=torch.Generator().manual_seed(seed)) * 2 - 1
    with torch.no_grad():
        ref = cleaner(points).numpy()
    out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"points": points.numpy()})[0]
    return np.abs(out - ref).max()


def test_cleaner_onnx_matches_torch(exported_cleaner):
    cleaner, path = exported_cleaner
    assert _compare_cleaner(path, cleaner, 2048, 0) < 1e-4


def test_cleaner_onnx_matches_torch_on_other_sizes(exported_cleaner):
    cleaner, path = exported_cleaner
    assert _compare_cleaner(path, cleaner, 300, 1) < 1e-4
    assert _compare_cleaner(path, cleaner, 5000, 2) < 1e-4


@pytest.fixture(scope="module")
def exported_tokens(tmp_path_factory):
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, data_scale=2.0, num_shape_tokens=6).eval()
    for p in [dit.out_proj.weight, dit.z_proj.weight, *dit.token_gates]:
        torch.nn.init.normal_(p, std=0.1)
    path = tmp_path_factory.mktemp("onnx") / "velocity_tokens.onnx"
    export_velocity(dit, str(path), num_points=2048, num_joints=32)
    return dit, path


def _compare_tokens(path, dit, n, j, seed):
    inputs = _inputs(n, j, seed)
    inputs["z"] = torch.randn(1, 6, 8, generator=torch.Generator().manual_seed(seed + 10))
    with torch.no_grad():
        ref = dit(**inputs).numpy()
    out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {k: v.numpy() for k, v in inputs.items()})[0]
    return np.abs(out - ref).max()


def test_token_onnx_matches_torch(exported_tokens):
    dit, path = exported_tokens
    assert _compare_tokens(path, dit, 2048, 32, 0) < 1e-3


def test_token_onnx_matches_torch_on_other_sizes(exported_tokens):
    dit, path = exported_tokens
    assert _compare_tokens(path, dit, 4096, 7, 1) < 1e-3
    assert _compare_tokens(path, dit, 512, 60, 2) < 1e-3

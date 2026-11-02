import numpy as np
import torch
from scripts.eval_fields import corner_distances, field_surface, score_creature


def _one_joint():
    return torch.zeros(1, 3), torch.tensor([-1])


def _cube_surface(half, centre, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-half, half, (n, 3))
    axis = rng.integers(3, size=n)
    p[np.arange(n), axis] = np.where(rng.random(n) < 0.5, -half, half)
    return p + np.asarray(centre)


def test_field_surface_of_a_sphere():
    pts = field_surface(lambda q: 0.3 - q.norm(dim=-1), *_one_joint(), resolution=64, rng=np.random.default_rng(0))
    r = np.linalg.norm(pts, axis=1)
    assert pts.shape == (8192, 3) and abs(np.median(r) - 0.3) < 0.01


def test_empty_field_scores_as_lost():
    rng = np.random.default_rng(0)
    assert field_surface(lambda q: -torch.ones(q.shape[:-1]), *_one_joint(), resolution=32, rng=rng) is None
    assert field_surface(lambda q: torch.ones(q.shape[:-1]), *_one_joint(), resolution=32, rng=rng) is None
    real = torch.from_numpy(_cube_surface(0.2, (0, 0, 0), n=512)).float()
    joints, parents = torch.tensor([[0., -0.2, 0], [0., 0.2, 0]]), torch.tensor([-1, 0])
    row = score_creature(None, real, joints, parents)
    assert row["lost"] == 1.0 and row["out>0.02"] == 1.0 and row["out>0.05"] == 1.0 and 0 <= row["far_share"] <= 1


def test_corner_distances_on_a_cube():
    real = _cube_surface(half=0.2, centre=(0, 0.6, 0))
    assert np.allclose(corner_distances(real.copy(), real), 0, atol=0.02)
    shrunk = (real - [0, 0.6, 0]) * 0.8 + [0, 0.6, 0]       # corners pulled inwards by 0.04 per axis
    assert (corner_distances(shrunk, real) > 0.03).all()


def test_field_corner_distances_without_meshing():
    from scripts.eval_fields import field_corner_distances
    real = _cube_surface(half=0.2, centre=(0, 0.7, 0))       # whole cube above head_min_y
    centre = torch.tensor([0, 0.7, 0])
    cube = lambda q: 0.2 - (q - centre).abs().max(dim=-1).values
    assert (field_corner_distances(cube, real) < 0.006).all()
    sphere = lambda q: 0.3 - (q - centre).norm(dim=-1)       # corners sit 0.2*sqrt(3) - 0.3 = 0.046 outside
    assert np.allclose(field_corner_distances(sphere, real), 0.2 * np.sqrt(3) - 0.3, atol=0.006)
    assert np.isinf(field_corner_distances(lambda q: -torch.ones(q.shape[:-1]), real)).all()


def test_summary_is_json_serialisable():
    import json
    from scripts.eval_fields import summarize
    real = torch.from_numpy(_cube_surface(0.2, (0, 0, 0), n=512)).float()
    joints, parents = torch.tensor([[0., -0.2, 0], [0., 0.2, 0]]), torch.tensor([-1, 0])
    rows = [score_creature(None, real, joints, parents), score_creature(real.numpy(), real, joints, parents)]
    summary = summarize(rows)
    assert summary["missing"] == 1 and json.loads(json.dumps(summary))["missing"] == 1


def test_saved_ceiling_is_reused_by_position(tmp_path):
    import pytest
    from scripts.eval_fields import load_ceiling
    cloud = np.ones((8, 3), np.float32)
    np.savez(tmp_path / "c.npz", uuids=np.array(["a", "b"]), plafond_1=cloud)
    ceilings = load_ceiling(str(tmp_path / "c.npz"), ["a", "b"])
    assert ceilings[0] is None and np.array_equal(ceilings[1], cloud)
    with pytest.raises(ValueError):
        load_ceiling(str(tmp_path / "c.npz"), ["b", "a"])

def test_mesh_cache_reads_only_the_missing_creatures(tmp_path, monkeypatch):
    import scripts.eval_fields as ev
    mesh = lambda u: (np.full((3, 3), ord(u), np.float32), np.zeros((1, 3), np.int64))
    asked = []
    monkeypatch.setattr(ev, "_read_meshes", lambda cache_dir, uuids: asked.append(set(uuids)) or {u: mesh(u) for u in uuids})
    assert set(ev.test_meshes("c", str(tmp_path), {"a", "b"})) == {"a", "b"}
    got = ev.test_meshes("c", str(tmp_path), {"b", "c"})
    assert asked == [{"a", "b"}, {"c"}]
    assert set(got) == {"b", "c"} and got["c"][0][0, 0] == ord("c")
    assert set(ev.test_meshes("c", str(tmp_path), {"a", "c"})) == {"a", "c"} and len(asked) == 2

import numpy as np
import pyarrow.parquet as pq
import torch
from data.axl.build import build_split
from data.axl.build_heads import build_head_row_group, build_heads, head_frame
from data.axl.head import HEAD_RADIUS, named_head
from data.axl.normalize import normalize
from data.smal_quadrupeds import JOINT_NAMES, PARENT_INDICES, SMALQuadrupedGenerator
from tests.axl_fixtures import prism_model, write_mirror


def _mirror(tmp_path):
    joints = SMALQuadrupedGenerator(seed=0).generate_instance("felidae")["joints"]
    models = [prism_model(joints, np.array(PARENT_INDICES), "quad", joint_names=JOINT_NAMES),
              prism_model(np.array([[0, 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick")]
    write_mirror(tmp_path / "mirror", "train", models, {"quad": ["animal"], "stick": ["animal"]})
    open_fn = lambda p: pq.ParquetFile(tmp_path / "mirror" / p)
    build_split("train", tmp_path / "cache", num_points=4096, open_fn=open_fn)
    return open_fn


def _shard(path):
    with np.load(path) as s:
        return {k: s[k] for k in s.files}


def test_head_frame_recovers_the_cache_normalisation():
    rng = np.random.default_rng(0)
    raw_points, raw_joints = rng.normal(size=(500, 3)), rng.normal(size=(12, 3))
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    points, joints, scale = normalize(raw_points, raw_joints, R)
    centre = head_frame(raw_joints, joints, scale, R)
    assert np.allclose((raw_points @ R - centre) * scale, points, atol=1e-5)


def test_dense_head_points_lie_within_the_radius_and_on_the_cached_surface(tmp_path):
    open_fn = _mirror(tmp_path)
    kept, rejected = build_head_row_group("train", 0, tmp_path / "cache", tmp_path / "heads", 2048, open_fn)
    heads, main = _shard(tmp_path / "heads" / "train" / "rg0000.npz"), _shard(tmp_path / "cache" / "train" / "rg0000.npz")
    k = main["uuids"].tolist().index("quad")
    j0, j1 = main["joint_offsets"][k], main["joint_offsets"][k + 1]
    import json
    head = named_head(json.loads(str(main["names"]))[k], main["parents"][j0:j1])
    centre = main["joints"][j0:j1][head]
    h = heads["uuids"].tolist().index("quad")
    pts = heads["points"][heads["point_offsets"][h]:heads["point_offsets"][h + 1]].astype(np.float32)
    assert len(pts) == 2048 and heads["skin_idx"].shape == (len(heads["points"]), 4)
    assert np.linalg.norm(pts - centre, axis=1).max() < HEAD_RADIUS + 1e-3
    body = main["points"][main["point_offsets"][k]:main["point_offsets"][k + 1]].astype(np.float32)
    nearest = torch.cdist(torch.from_numpy(pts), torch.from_numpy(body)).min(dim=1).values
    assert nearest.median() < 0.02


def test_creatures_without_named_head_get_no_dense_head(tmp_path):
    open_fn = _mirror(tmp_path)
    build_heads("train", tmp_path / "cache", tmp_path / "heads", 256, open_fn)
    uuids = []
    for shard in sorted((tmp_path / "heads" / "train").glob("rg*.npz")):
        uuids += _shard(shard)["uuids"].tolist()
    assert uuids == ["quad"]

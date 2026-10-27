import pickle
import numpy as np
import torch
import pyarrow.parquet as pq
from data.axl.build import build_split
from data.axl.dataset import AXLDataset
from data.axl.head import SKELETON_REACH, HeadDataset, collate_heads, local_skeleton, named_head
from data.smal_quadrupeds import JOINT_NAMES, PARENT_INDICES, SMALQuadrupedGenerator
from tests.axl_fixtures import prism_model, write_mirror


def _cache(tmp_path):
    joints = SMALQuadrupedGenerator(seed=0).generate_instance("felidae")["joints"]
    models = [
        prism_model(joints, np.array(PARENT_INDICES), "quad", joint_names=JOINT_NAMES),
        prism_model(np.array([[0, 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick"),
    ]
    write_mirror(tmp_path / "mirror", "train", models, {"quad": ["animal"], "stick": ["animal"]})
    build_split("train", tmp_path / "cache", num_points=512, open_fn=lambda p: pq.ParquetFile(tmp_path / "mirror" / p))
    return str(tmp_path / "cache")


def test_deformed_then_resampled_matches_getitem_shapes(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=300, augment=True)
    for i in range(len(ds)):
        item = ds[i]
        assert item["points"].shape == (300, 3) and torch.isfinite(item["points"]).all()
        raw = ds.deformed(i, np.random.default_rng(0))
        assert raw["points"].shape[0] == raw["area"].shape[0] == raw["keep"].shape[0]
        assert raw["joints"].shape == (len(item["joints"]), 3)


def test_named_head_ignores_unnamed_and_forehead():
    parents = np.array([-1, 0, 1, 2, 3])
    assert named_head(["root", "forehead", "neck", "head", "head_end"], parents) == 3
    assert named_head(["a", "b"], np.array([-1, 0])) is None


def test_local_skeleton_reroots_and_normalises():
    joints = np.array([[0, 0, 0], [0, 0.2, 0], [0, 0.4, 0], [0, 0.5, 0], [0, 0.55, 0.05]], np.float32)
    parents = np.array([-1, 0, 1, 2, 3])
    j, p, w = local_skeleton(joints, parents, np.ones(5, np.float32), head=3, radius=0.25)
    head_local = j[np.argmin(np.linalg.norm(j, axis=1))]
    assert np.allclose(head_local, 0)
    assert all(q == -1 or 0 <= q < len(j) for q in p)
    assert np.linalg.norm(j, axis=1).max() <= SKELETON_REACH + 1e-6
    assert len(w) == len(j) and (p == -1).sum() >= 1


def test_single_joint_local_skeleton():
    joints = np.array([[0, 0, 0], [0, 2, 0]], np.float32)
    j, p, w = local_skeleton(joints, np.array([-1, 0]), np.ones(2, np.float32), head=1, radius=0.25)
    assert j.shape == (1, 3) and p.tolist() == [-1] and np.allclose(j, 0)


def test_head_item_is_local_and_unit_scale(tmp_path):
    ds = HeadDataset(_cache(tmp_path), "train", head_points=2048, body_points=2048, augment=True, min_head_points=10)
    for _ in range(5):
        item = ds[0]
        assert item["points"].shape == (2048, 3) and item["body_points"].shape == (2048, 3)
        assert item["points"].norm(dim=1).max() <= 1 + 1e-5
        assert item["center"].shape == (3,)
    batch = collate_heads([ds[0], ds[0]])
    assert batch["body_points"].shape == (2, 2048, 3) and batch["center"].shape == (2, 3) and "joint_mask" in batch


def test_creatures_without_named_head_are_left_out(tmp_path):
    ds = HeadDataset(_cache(tmp_path), "train", augment=False, min_head_points=10)
    assert len(ds) == 1 and ds.excluded_heads == 1 and ds.uuids.tolist() == ["quad"]


def test_head_dataset_pickles_without_open_memmaps(tmp_path):
    ds = HeadDataset(_cache(tmp_path), "train", augment=False, min_head_points=10)
    ds[0]
    # Our own object round-tripped, as DataLoader workers do under Windows spawn
    clone = pickle.loads(pickle.dumps(ds))
    assert clone.body._arrays == {}
    assert clone[0]["points"].shape == ds[0]["points"].shape


def _dense(tmp_path):
    from data.axl.build_heads import build_heads
    joints = SMALQuadrupedGenerator(seed=0).generate_instance("felidae")["joints"]
    models = [prism_model(joints, np.array(PARENT_INDICES), "quad", joint_names=JOINT_NAMES),
              prism_model(joints, np.array(PARENT_INDICES), "quad2", joint_names=JOINT_NAMES),
              prism_model(np.array([[0, 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick")]
    write_mirror(tmp_path / "mirror", "train", models, {"quad": ["animal"], "quad2": ["animal"], "stick": ["animal"]})
    open_fn = lambda p: pq.ParquetFile(tmp_path / "mirror" / p)
    build_split("train", tmp_path / "cache", num_points=4096, open_fn=open_fn)
    build_heads("train", tmp_path / "cache", tmp_path / "heads", 1024, open_fn)
    return str(tmp_path / "cache"), str(tmp_path / "heads")


def test_dense_head_crop_is_deformed_like_the_body(tmp_path):
    cache, heads = _dense(tmp_path)
    ds = HeadDataset(cache, "train", head_points=1024, body_points=4096, augment=True, dense_dir=heads)
    np.random.seed(0)
    for _ in range(5):
        item = ds[0]
        head = item["points"] * 0.25 + item["center"]
        near_body = item["body_points"][(item["body_points"] - item["center"]).norm(dim=1) < 0.25]
        assert item["points"].norm(dim=1).max() <= 1 + 1e-5
        assert torch.cdist(head, near_body).min(dim=1).values.median() < 0.02


def test_dense_head_dataset_keeps_only_creatures_with_a_dense_head(tmp_path):
    cache, heads = _dense(tmp_path)
    ds = HeadDataset(cache, "train", augment=False, dense_dir=heads)
    assert sorted(ds.uuids.tolist()) == ["quad", "quad2"] and ds.excluded_heads == 1
    clone = pickle.loads(pickle.dumps(ds))      # our own object, as DataLoader workers under spawn
    assert clone._dense_arrays == {} and clone[0]["points"].shape == (2048, 3)

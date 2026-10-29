import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from data.axl.build import build_split
from data.axl.dataset import AXLDataset
from scripts.build_appendage_annex import annex_path, build_annex
from tests.axl_fixtures import prism_model, write_mirror


def _cache(tmp_path):
    """A stick creature whose mesh has an antenna that its rig forgot (skinned to the top joint, no bone of its own)."""
    joints = np.array([[0., -0.5, 0], [0., 0.5, 0], [0.9, 0.5, 0]])
    model = prism_model(joints, np.array([-1, 0, 1]), "antenna")
    model.update(joints=joints[:2].tolist(), bones=[[0, 1]], joint_names=["root", "top"], n_cols=2)
    plain = prism_model(np.array([[0., 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick")
    write_mirror(tmp_path / "mirror", "train", [model, plain], {"antenna": ["animal"], "stick": ["character"]})
    build_split("train", tmp_path / "cache", num_points=2048, open_fn=lambda p: pq.ParquetFile(tmp_path / "mirror" / p))
    cache = str(tmp_path / "cache")
    build_annex(cache, "train", workers=1)
    return cache


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_dataset_applies_annex(tmp_path):
    cache = _cache(tmp_path)
    plain, extended = (AXLDataset(cache, "train", num_points=256, augment=False, appendages=a) for a in (False, True))
    i = list(plain.uuids).index("antenna")
    raw = extended.deformed(i, _rng(), augment=False)
    assert len(raw["joints"]) > len(plain.deformed(i, _rng(), augment=False)["joints"])
    assert raw["appendage"].any() and len(raw["appendage"]) == len(raw["points"])
    j = list(plain.uuids).index("stick")
    assert len(extended.deformed(j, _rng(), augment=False)["joints"]) == 2      # nothing far: rig unchanged


def test_annex_must_match_the_split(tmp_path):
    cache = _cache(tmp_path)
    path = annex_path(cache, "train")
    data = dict(np.load(path))
    data["uuids"] = data["uuids"][::-1]
    np.savez(path, **data)
    with pytest.raises(ValueError):
        AXLDataset(cache, "train", appendages=True)


def test_augmentation_with_appendage_bones(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=256, augment=True, appendages=True, oversample=4.0)
    i = list(ds.uuids).index("antenna")
    np.random.seed(0)
    for _ in range(50):
        item = ds[i]
        assert torch.isfinite(item["points"]).all() and len(item["presence"]) == len(item["joints"]) > 2


def test_oversample_raises_appendage_share(tmp_path):
    cache = _cache(tmp_path)
    shares = []
    for factor in (1.0, 4.0):
        ds = AXLDataset(cache, "train", num_points=512, augment=False, appendages=True, oversample=factor)
        i = list(ds.uuids).index("antenna")
        raw = ds.deformed(i, _rng(), augment=False)
        far = {tuple(p) for p in np.round(raw["points"][raw["appendage"]], 5)}
        cloud = ds.encoder_cloud(i, 512, _rng(1)).numpy()
        shares.append(np.mean([tuple(p) in far for p in np.round(cloud, 5)]))
    # drawing appendage points 4 times as often turns a share a into 4a / (1 + 3a)
    expected = 4 * shares[0] / (1 + 3 * shares[0])
    assert 0 < shares[0] < 0.6 and abs(shares[1] - expected) < 0.06


def test_pickled_dataset_reloads_the_annex_instead_of_carrying_it(tmp_path):
    import pickle
    ds = AXLDataset(_cache(tmp_path), "train", num_points=64, augment=False, appendages=True)
    i = list(ds.uuids).index("antenna")
    joints = ds.deformed(i, _rng(), augment=False)["joints"]
    copy = pickle.loads(pickle.dumps(ds))
    assert copy._annex is None                         # DataLoader workers get no copy of the annex arrays
    assert np.array_equal(copy.deformed(i, _rng(), augment=False)["joints"], joints)


def test_annex_must_match_the_cache_layout(tmp_path):
    # Same uuids but a cache rebuilt with another point count: the stored point indices no longer apply
    cache = _cache(tmp_path)
    path = annex_path(cache, "train")
    data = dict(np.load(path))
    data["base_points"] = data["base_points"] + 1
    np.savez(path, **data)
    with pytest.raises(ValueError):
        AXLDataset(cache, "train", appendages=True)
    del data["base_points"], data["base_joints"]          # an annex written before the check: rebuild asked
    np.savez(path, **data)
    with pytest.raises(ValueError):
        AXLDataset(cache, "train", appendages=True)


def test_absent_appendage_joint_masks_its_branch(tmp_path, monkeypatch):
    from data.axl import dataset as dataset_module
    from data.axl.augment import DeformParams
    ds = AXLDataset(_cache(tmp_path), "train", num_points=256, augment=True, appendages=True)
    i = list(ds.uuids).index("antenna")
    base = 2                                               # the stick rig: root and top, then the added joints

    def without_appendages(parents, rng, cfg):
        params = DeformParams.identity(len(parents))
        params.presence[base:] = 0
        return params

    monkeypatch.setattr(dataset_module, "random_params", without_appendages)
    raw = ds.deformed(i, _rng())
    assert raw["appendage"].any() and not raw["keep"][raw["appendage"]].any()
    # the bone leading to a removed child goes with it (keep_mask), so only the body away from the antenna root must stay
    body = ~raw["appendage"] & (raw["points"][:, 1] < 0.25)
    assert body.sum() > 100 and raw["keep"][body].all() and (raw["presence"][base:] == 0).all()

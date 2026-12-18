"""scripts/build_fields.py: the uuids of a whole split and the closing statistics read shard by shard."""
import numpy as np

from scripts.build_fields import all_creatures, shard_stats


def test_all_creatures_and_shard_stats(tmp_path):
    for i, uuids in enumerate([["a", "b"], ["c"]]):
        (tmp_path / "cache" / "train").mkdir(parents=True, exist_ok=True)
        np.savez(tmp_path / "cache" / "train" / f"rg{i:04d}.npz", uuids=np.array(uuids))
    assert all_creatures(tmp_path / "cache", "train") == {"a", "b", "c"}
    out = tmp_path / "fields" / "train"
    out.mkdir(parents=True)
    np.savez(out / "rg0000.npz", uuids=np.array(["a", "b"]), occ=np.array([True, False, False, False]))
    np.savez(out / "rg0001.npz", uuids=np.array(["c"]), occ=np.array([True, True, False, False]))
    np.savez(out / "rg0002.tmp.npz", uuids=np.array(["d"]), occ=np.array([True]))
    assert shard_stats(tmp_path / "fields", "train") == (3, 3 / 8)

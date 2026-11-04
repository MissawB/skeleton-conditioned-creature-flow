import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from data.axl.build_fields import build_fields, load_fields, select_field_creatures
from data.axl.dataset import AXLDataset
from tests.test_appendage_annex import _cache


def _built(tmp_path, shell=False):
    cache = _cache(tmp_path)
    open_fn = lambda p: pq.ParquetFile(tmp_path / "mirror" / p)
    out = tmp_path / ("shell" if shell else "fields")
    build_fields("train", cache, out, select_field_creatures(cache)["train"], open_fn=open_fn, shell=shell)
    return cache, load_fields(out, "train")


def _rng():
    return np.random.default_rng(0)


def test_fields_are_in_the_main_cache_frame(tmp_path):
    cache, fields = _built(tmp_path)
    ds = AXLDataset(cache, "train", augment=False)
    i = list(ds.uuids).index("antenna")
    dense = ds.deformed(i, _rng(), augment=False)["points"]
    surface = fields["antenna"]["surface"].astype(np.float32)
    assert np.median(cKDTree(dense).query(surface)[0]) < 0.01


def test_query_labels_match_the_mesh(tmp_path):
    _, fields = _built(tmp_path)
    entry = fields["antenna"]
    occ, q = entry["occ"], entry["query"].astype(np.float32)
    assert occ.dtype == bool and len(occ) == len(q)
    assert 0.02 < occ.mean() < 0.6                         # both labels present near the thin prisms
    far = cKDTree(entry["surface"].astype(np.float32)).query(q)[0] > 0.05
    assert far.any() and not occ[far].any()                 # nothing is inside far from the thin prisms
    assert len(entry["edge"]) > 0                           # prism rims are sharp


def test_shell_queries_sit_beyond_the_thickened_shell(tmp_path):
    from data.axl.build_fields import NUM_NEAR
    tight_from_surface = np.arange(0, NUM_NEAR // 2, 2)
    gap = {}
    for shell in (False, True):
        entry = _built(tmp_path, shell)[1]["antenna"]
        tree = cKDTree(entry["surface"].astype(np.float32))
        gap[shell] = tree.query(entry["query"][tight_from_surface].astype(np.float32))[0]
    assert np.median(gap[False]) < 0.008 < np.median(gap[True])
    assert np.mean(gap[True] > 0.006) > 0.8                 # the toy prisms are thin: some offsets near another face


def test_owners_follow_the_annex(tmp_path):
    cache = _cache(tmp_path)
    ds = AXLDataset(cache, "train", augment=False, appendages=True)
    i = list(ds.uuids).index("antenna")
    raw = ds.deformed(i, _rng(), augment=False)
    own = ds.owners(i)
    assert len(own) == len(raw["points"]) and own.dtype == np.int64
    # appendage points take the annex owner (an added joint, or the anchor joint for the first level of a branch)
    a = ds._appendages()
    p0, p1 = a["point_offsets"][i], a["point_offsets"][i + 1]
    assert np.array_equal(own[a["point_index"][p0:p1]], a["point_joint"][p0:p1])
    assert raw["appendage"].any() and np.mean(own[raw["appendage"]] >= 2) > 0.5
    assert (own[~raw["appendage"]] < 2).all()


def test_selection_takes_whole_shards_and_the_test_creatures(tmp_path):
    cache = _cache(tmp_path)
    sel = select_field_creatures(cache)
    assert sel["train"] == set(AXLDataset(cache, "train").uuids)    # the toy cache has fewer than 2000 creatures
    assert sel["test"] == set()                                     # no test split in the toy cache


def test_spread_animals_reaches_the_target_across_the_shards():
    from data.axl.build_fields import spread_animals
    shards = [[f"s{i}a{k}" for k in range(5)] for i in range(40)]              # 200 animals
    picked = spread_animals(shards, have=10, target=30)
    assert len(picked) == 20 and len(set(picked)) == 20
    used = sorted({int(u[1:u.index("a")]) for u in picked})
    assert used[-1] - used[0] >= 30                                            # not only the first shards
    assert spread_animals(shards, have=30, target=30) == [] and spread_animals([[], []], 0, 5) == []
    assert len(spread_animals(shards, have=0, target=500)) == 200              # all there is

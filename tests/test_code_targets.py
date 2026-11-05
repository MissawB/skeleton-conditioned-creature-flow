import os
import numpy as np
import torch
from data.axl.code_targets import build_split, fill_empty_anchors, load_targets
from data.axl.fields_dataset import FieldDataset
from models.bone_fields import FAR_ANCHOR, BoneFieldAE
from tests.test_train_fields import _fields


def test_fill_repeats_the_filled_anchors_of_the_joint():
    position = torch.full((3, 4, 3), FAR_ANCHOR)
    latents = torch.zeros(3, 4, 2)
    position[0] = torch.arange(12.).view(4, 3)                        # all filled
    latents[0] = torch.arange(8.).view(4, 2)
    position[1, 1] = torch.tensor([1., 2, 3])                         # one filled, not first
    latents[1, 1] = torch.tensor([7., 8])
    p, z = fill_empty_anchors(position, latents)
    assert (p.abs() < FAR_ANCHOR / 2).all()
    assert torch.equal(p[0], position[0]) and torch.equal(z[0], latents[0])
    assert (p[1] == torch.tensor([1., 2, 3])).all() and (z[1] == torch.tensor([7., 8])).all()
    assert (p[2] == 0).all() and (z[2] == 0).all()                    # a joint without any anchor stays finite


def test_filled_targets_decode_almost_like_the_originals():
    torch.manual_seed(0)
    joints = torch.tensor([[[0., 0, 0], [0., 0.4, 0], [0.3, 0.6, 0]]])
    parents, mask = torch.tensor([[-1, 0, 1]]), torch.ones(1, 3, dtype=torch.bool)
    surface = torch.rand(1, 64, 3) * 0.6
    owners = torch.zeros(1, 64, dtype=torch.long)
    owners[0, :2] = 1                                                 # joint 1 has 2 points: most of its anchors are empty
    owners[0, 2:40] = 2
    m = BoneFieldAE(code_dim=16, hidden=32, encoder="resnet", anchors=6, anchor_dim=8).eval()
    q = torch.rand(1, 2048, 3) * 0.8 - 0.1
    with torch.no_grad():
        codes, (position, latents) = m.encode(surface, owners, joints, parents, mask)
        assert (position.abs() >= FAR_ANCHOR / 2).any()
        p, z = fill_empty_anchors(position[0], latents[0])
        a = m.decode((codes, (position, latents)), joints, parents, mask, q)
        b = m.decode((codes, (p[None], z[None])), joints, parents, mask, q)
    assert ((a > 0) == (b > 0)).float().mean() >= 0.99 and torch.isfinite(b).all()


def _model():
    torch.manual_seed(0)
    return BoneFieldAE(code_dim=8, hidden=16, enc_layers=2, dec_layers=2, fourier=2, k_nearest=4, encoder="resnet", anchors=3, anchor_dim=4).eval()


def test_targets_round_trip(tmp_path):
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    build_split(_model(), items, tmp_path / "t", "train", steps=1, device="cpu")
    targets = load_targets(tmp_path / "t", "train")
    assert set(targets) == {items.uuid(n) for n in range(len(items))}
    for u, t in targets.items():
        J = t["codes"].shape[0]
        assert t["positions"].shape == (J, 3, 3) and t["latents"].shape == (J, 3, 4) and t["codes"].shape == (J, 8)
        assert np.isfinite(t["positions"]).all() and 0 <= t["agreement"] <= 1


def test_same_seed_gives_the_same_targets(tmp_path):
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    build_split(_model(), items, tmp_path / "a", "train", steps=1, device="cpu")
    build_split(_model(), items, tmp_path / "b", "train", steps=1, device="cpu")
    a, b = load_targets(tmp_path / "a", "train"), load_targets(tmp_path / "b", "train")
    for u in a:
        assert np.array_equal(a[u]["codes"], b[u]["codes"]) and np.array_equal(a[u]["positions"], b[u]["positions"])


def test_build_resumes_without_redoing_finished_shards(tmp_path):
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    out = tmp_path / "t"
    assert build_split(_model(), items, out, "train", steps=1, device="cpu", minutes=0) == 0      # a cut session writes nothing
    build_split(_model(), items, out, "train", steps=1, device="cpu")
    shards = sorted((out / "train").glob("rg*.npz"))
    stamps = [os.path.getmtime(s) for s in shards]
    orphan = out / "train" / "rg9999.tmp.npz"
    np.savez(orphan, junk=np.zeros(1))
    assert build_split(_model(), items, out, "train", steps=1, device="cpu") == 0                 # nothing left to do
    assert [os.path.getmtime(s) for s in shards] == stamps
    assert set(load_targets(out, "train")) == {items.uuid(n) for n in range(len(items))}


def test_limit_stops_after_that_many_creatures(tmp_path):
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    assert build_split(_model(), items, tmp_path / "t", "train", steps=1, device="cpu", limit=1) == 1
    assert len(load_targets(tmp_path / "t", "train")) == 1


def test_only_builds_the_given_creatures_and_writes_no_empty_shard(tmp_path):
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    chosen = {items.uuid(0)}
    assert build_split(_model(), items, tmp_path / "t", "train", steps=1, device="cpu", only=chosen) == 1
    assert set(load_targets(tmp_path / "t", "train")) == chosen
    assert len(list((tmp_path / "t" / "train").glob("rg*.npz"))) == len({items.items[0][0]})


def test_balanced_choice_names_creatures_of_the_field_cache(tmp_path):
    from data.axl.code_targets import balanced_choice
    cache, fields = _fields(tmp_path)
    items = FieldDataset(fields, cache, "train", num_surface=128)
    everyone = {items.uuid(n) for n in range(len(items))}
    picked = balanced_choice(items, 2, animals=1, big=0)
    assert len(picked) == 2 and picked <= everyone
    assert picked == balanced_choice(items, 2, animals=1, big=0)

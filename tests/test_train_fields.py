import os
import sys
import pyarrow.parquet as pq
import torch
import yaml
from data.axl.build_fields import build_fields, select_field_creatures
from data.axl.fields_dataset import FieldDataset
from scripts.train_fields import main
from tests.test_appendage_annex import _cache


def _fields(tmp_path):
    cache = _cache(tmp_path)
    out = tmp_path / "fields"
    build_fields("train", cache, out, select_field_creatures(cache)["train"],
                 open_fn=lambda p: pq.ParquetFile(tmp_path / "mirror" / p))
    return cache, str(out)


def _config(tmp_path, cache, fields, epochs=1):
    cfg = {"data": {"cache_dir": cache, "fields_dir": fields, "num_surface": 256, "num_query": 512, "num_workers": 0},
           "model": {"code_dim": 16, "hidden": 32, "enc_layers": 2, "dec_layers": 2, "fourier": 4, "k_nearest": 4,
                     "temperature": 0.05},
           "training": {"batch_size": 2, "learning_rate": 0.001, "weight_decay": 0.0, "num_epochs": epochs,
                        "checkpoint_dir": str(tmp_path / "unused"), "device": "cpu"}}
    path = tmp_path / "fields_cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_dataset_item_shapes_and_owner_range(tmp_path):
    cache, fields = _fields(tmp_path)
    item = FieldDataset(fields, cache, "train", num_surface=256, num_query=512)[0]
    assert item["surface"].shape == (256, 3) and item["query"].shape == (512, 3) and item["occ"].dtype == torch.bool
    assert item["owners"].min() >= 0 and item["owners"].max() < len(item["joints"])
    assert len(item["parents"]) == len(item["joints"])


def test_train_fields_budget_stops_and_saves(tmp_path, monkeypatch):
    cache, fields = _fields(tmp_path)
    config = _config(tmp_path, cache, fields, epochs=3)
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(config), "--max-minutes", "0.0001",
                                      "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]


def test_train_fields_resumes(tmp_path, monkeypatch):
    cache, fields = _fields(tmp_path)
    ckpt = str(tmp_path / "ckpt")
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(_config(tmp_path, cache, fields, 1)), "--checkpoint-dir", ckpt])
    main()
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(_config(tmp_path, cache, fields, 2)),
                                      "--checkpoint-dir", ckpt, "--resume"])
    main()
    assert sorted(os.listdir(ckpt)) == ["model_epoch_001.pt", "model_epoch_002.pt"]
    assert torch.load(os.path.join(ckpt, "model_epoch_002.pt"), weights_only=False)["epoch"] == 2


def test_balanced_weights_even_out_each_part():
    from scripts.train_fields import balanced_weights
    occ = torch.tensor([[1, 1, 1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 1]], dtype=torch.bool)
    w = balanced_weights(occ, n_near=4)                 # first 4 queries of each row are near, the rest volume
    for part in (slice(0, 4), slice(4, 8)):
        o, p = occ[:, part], w[:, part]
        assert torch.isclose(p[o].sum(), p[~o].sum())
    assert torch.isclose(w.mean(), torch.tensor(1.0))
    assert torch.equal(balanced_weights(torch.ones(1, 8, dtype=torch.bool), n_near=4), torch.ones(1, 8))


def test_train_fields_runs_balanced(tmp_path, monkeypatch):
    cache, fields = _fields(tmp_path)
    config = _config(tmp_path, cache, fields, epochs=1)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["training"]["balance"] = True
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(config), "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]


def test_oversample_draws_more_appendage_points_and_near_queries(tmp_path):
    import numpy as np
    from scipy.spatial import cKDTree
    from data.axl.build_fields import NUM_NEAR
    cache, fields = _fields(tmp_path)
    shares = {}
    for oversample in (1.0, 8.0):
        ds = FieldDataset(fields, cache, "train", num_surface=2048, num_query=4096, near_share=1.0, oversample=oversample)
        n = next(n for n in range(len(ds)) if ds.axl.deformed(ds.items[n][2], np.random.default_rng(0), augment=False)["appendage"].any())
        raw = ds.axl.deformed(ds.items[n][2], np.random.default_rng(0), augment=False)
        tree = cKDTree(raw["points"])
        np.random.seed(0)
        item = ds[n]
        shares[oversample] = [raw["appendage"][tree.query(item[k].numpy())[1]].mean() for k in ("surface", "query")]
    assert shares[8.0][0] > 1.5 * shares[1.0][0] and shares[8.0][1] > 1.5 * shares[1.0][1]


def test_select_queries_keeps_the_hardest_and_each_part():
    from scripts.train_fields import select_queries
    torch.manual_seed(0)
    loss = torch.rand(3, 20)                            # 12 near candidates then 8 volume ones
    pick = select_queries(loss, pool_near=12, n_near=6, num_query=10, hard_share=0.5)
    assert pick.shape == (3, 10)
    assert (pick[:, :6] < 12).all() and (pick[:, 6:] >= 12).all()
    for row in range(3):
        assert len(set(pick[row].tolist())) == 10
        assert set(pick[row, :3].tolist()) == set(loss[row, :12].topk(3).indices.tolist())
        assert set(pick[row, 6:8].tolist()) == set((loss[row, 12:].topk(2).indices + 12).tolist())


def test_train_fields_runs_with_query_mining(tmp_path, monkeypatch):
    cache, fields = _fields(tmp_path)
    config = _config(tmp_path, cache, fields, epochs=2)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["data"]["query_pool"] = 2.0
    cfg["training"].update(balance=True, hard_share=0.5, mine_warmup=1)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert FieldDataset(fields, cache, "train", num_surface=256, num_query=512, query_pool=2.0)[0]["query"].shape == (1024, 3)
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(config), "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["model_epoch_001.pt", "model_epoch_002.pt"]


def test_micro_batches_cut_every_field():
    from scripts.train_fields import micro_batches
    batch = {"query": torch.zeros(5, 7, 3), "joint_mask": torch.ones(5, 4, dtype=torch.bool), "uuid": list("abcde")}
    parts = micro_batches(batch, 2)
    assert [len(p["uuid"]) for p in parts] == [2, 2, 1] and parts[2]["query"].shape == (1, 7, 3)
    assert micro_batches(batch, 0) == [batch] and micro_batches(batch, 8) == [batch]


def test_train_fields_runs_with_micro_batches(tmp_path, monkeypatch):
    cache, fields = _fields(tmp_path)
    config = _config(tmp_path, cache, fields, epochs=1)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["training"].update(balance=True, micro_batch=1)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_fields.py", "--config", str(config), "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]


def test_latent_penalty_ignores_padded_joints():
    from scripts.train_fields import latent_penalty
    mask = torch.tensor([[True, False]])
    codes = torch.tensor([[[1.0, 1.0], [100.0, 100.0]]])
    latents = 2 * torch.ones(1, 2, 3, 4)
    latents[0, 1] = 100.0
    assert latent_penalty(codes, mask).item() == 1.0
    assert latent_penalty((codes, (torch.zeros(1, 2, 3, 3), latents)), mask).item() == 5.0     # 1 for the code, 4 for the latents


def test_step_adds_the_latent_penalty_to_the_loss():
    from models.bone_fields import BoneFieldAE
    from scripts.train_fields import ARGS, _step, latent_penalty
    torch.manual_seed(0)
    model = BoneFieldAE(code_dim=8, hidden=16, encoder="resnet", enc_hidden=16, anchors=2, anchor_dim=4, neighbours=True).eval()
    batch = {"surface": torch.randn(1, 32, 3), "owners": torch.randint(0, 2, (1, 32)), "joints": torch.tensor([[[0.0, 0, 0], [0, 0.5, 0]]]),
             "parents": torch.tensor([[-1, 0]]), "joint_mask": torch.ones(1, 2, dtype=torch.bool), "query": torch.randn(1, 16, 3),
             "occ": torch.randint(0, 2, (1, 16)).bool()}
    plain = _step(model, batch, "cpu")[0]
    penalised = _step(model, batch, "cpu", latent_reg=0.5)[0]
    expected = 0.5 * latent_penalty(model.encode(*[batch[k] for k in ARGS[:5]]), batch["joint_mask"])
    assert torch.isclose(penalised - plain, expected, atol=1e-5)
    assert expected > 0

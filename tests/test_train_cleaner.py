import argparse
import os
import sys
import numpy as np
import pytest
import torch
import yaml
from models.surface_cleaner import SurfaceCleaner
from scripts import measure_haze
from scripts.train_cleaner import main, validate
from tests.test_surfaces import write_points_shard


def write_val(root, creatures=3):
    rng = np.random.default_rng(0)
    real = rng.random((creatures, 400, 3)) * 2 - 1
    real[..., 2] = 0
    gen = real[:, :200] + rng.normal(0, 0.05, (creatures, 200, 3))
    path = root / "val.npz"
    np.savez(path, real=real.astype(np.float16), gen=gen.astype(np.float16), groups=np.array(["animal"] * creatures))
    return path


def write_config(root, cache_dir, val_path):
    cfg = {"data": {"cache_dir": cache_dir, "num_points": 400, "animal_ratio": 0.7, "num_workers": 0, "epoch_samples": 8},
           "model": {"k": 8, "hidden": 16, "offset_scale": 10.0},
           "perturb": {"sigma_min": 0.005, "sigma_max": 0.08, "tail_fraction": 0.2, "tail_scale": 2.5},
           "training": {"batch_size": 2, "queries": 64, "densities": [256], "learning_rate": 0.0005, "lr_schedule": "cosine",
                        "warmup_steps": 2, "min_lr_ratio": 0.1, "weight_decay": 0.00001, "num_epochs": 2,
                        "mixed_precision": "no", "ema_decay": 0.995, "save_every": 1,
                        "checkpoint_dir": str(root / "ckpt"), "device": "cpu"},
           "validation": {"path": str(val_path), "passes": [1, 2]}}
    path = root / "cleaner.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def run_main(monkeypatch, config, *extra):
    monkeypatch.setattr(sys, "argv", ["train_cleaner.py", "--config", str(config), *extra])
    main()


def test_validate_reports_each_pass_count(tmp_path):
    out = validate(SurfaceCleaner(k=8, hidden=16), str(write_val(tmp_path)), passes=[1, 2])
    assert set(out) == {1, 2} and 0 <= out[1]["out>0.05"] <= 1


def test_train_cleaner_runs_one_epoch_and_resumes(tmp_path, monkeypatch):
    config = write_config(tmp_path, write_points_shard(tmp_path / "cache"), write_val(tmp_path))
    run_main(monkeypatch, config, "--epochs", "1")
    run_main(monkeypatch, config, "--resume")
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["model_epoch_001.pt", "model_epoch_002.pt"]


def test_score_with_zero_cleaner_equals_raw(tmp_path):
    config = write_config(tmp_path, str(tmp_path), write_val(tmp_path))
    ckpt = tmp_path / "zero.pt"
    torch.save({"ema_state": SurfaceCleaner(k=8, hidden=16).state_dict()}, ckpt)
    args = argparse.Namespace(generated=str(tmp_path / "val.npz"), plate=None, cleaner=str(ckpt), passes=2,
                              config=str(config))
    results = measure_haze.score(args)
    assert results["cleaned"] == pytest.approx(results["raw"])

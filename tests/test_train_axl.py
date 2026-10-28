import os
import sys
import yaml
from scripts.train_axl import main
from tests.test_creature_flow import _cache


def write_config(tmp_path, num_shape_tokens=0):
    cfg = {"data": {"cache_dir": _cache(tmp_path), "num_points": 64, "animal_ratio": 0.7, "num_workers": 0},
           "model": {"hidden_dim": 32, "num_layers": 2, "num_heads": 4, "z_dim": 16, "data_scale": 3.5,
                     "num_shape_tokens": num_shape_tokens, "encoder_points": 64},
           "training": {"batch_size": 2, "learning_rate": 0.0002, "lr_schedule": "cosine", "warmup_steps": 1,
                        "min_lr_ratio": 0.1, "weight_decay": 0.00001, "num_epochs": 3, "mixed_precision": "no",
                        "ema_decay": 0.995, "stochastic_z": False, "kl_weight": 0.001, "z_drop_prob": 0.3, "ot_iters": 5,
                        "far_weight": 1.0, "save_every": 2, "checkpoint_dir": str(tmp_path / "unused"), "device": "cpu"}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_train_axl_time_budget_stops_and_saves(tmp_path, monkeypatch):
    config = write_config(tmp_path, num_shape_tokens=4)
    monkeypatch.setattr(sys, "argv", ["train_axl.py", "--config", str(config), "--epoch-samples", "4", "--epochs", "3",
                                      "--max-minutes", "0.0001", "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    # one epoch ran (always at least one), the budget stopped the next, and the stop saved it although save_every is 2
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]


def test_cache_dir_option_overrides_the_config(tmp_path, monkeypatch):
    config = write_config(tmp_path)
    real_cache = yaml.safe_load(config.read_text(encoding="utf-8"))["data"]["cache_dir"]
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["data"]["cache_dir"] = str(tmp_path / "missing")
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_axl.py", "--config", str(config), "--epoch-samples", "4", "--epochs", "1",
                                      "--cache-dir", real_cache, "--checkpoint-dir", str(tmp_path / "ckpt")])
    main()
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]

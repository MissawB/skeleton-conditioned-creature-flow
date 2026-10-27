"""
Trains the surface cleaner on real surfaces of the Articulation-XL cache (full cache or the reduced points-only export);
--resume continues from the last checkpoint and --max-minutes stops cleanly before a session limit (Kaggle: 12 h).
"""
import argparse
import glob
import os
import sys
import time
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from torch.utils.data import WeightedRandomSampler
from data.axl.dataset import sampling_weights
from data.surfaces import PerturbConfig, SurfaceDataset
from models.surface_cleaner import CleanerTraining, SurfaceCleaner
from pipeline.trainer import Trainer

def build_cleaner(cfg: dict) -> SurfaceCleaner:
    m = cfg["model"]
    return SurfaceCleaner(k=m["k"], hidden=m["hidden"], offset_scale=m["offset_scale"])

def load_cleaner(cfg: dict, checkpoint: str, device: str) -> SurfaceCleaner:
    cleaner = build_cleaner(cfg)
    cleaner.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["ema_state"])
    return cleaner.to(device).eval()

def validate(cleaner: SurfaceCleaner, path: str, passes: Sequence[int]) -> dict:
    """Median haze stats of the cleaned validation clouds for each pass count (passes applied one after the other)."""
    from scripts.measure_haze import haze_stats, median_stats
    data = np.load(path)
    device = next(cleaner.parameters()).device
    rows = {p: [] for p in passes}
    for real, gen in zip(torch.from_numpy(data["real"]).float(), torch.from_numpy(data["gen"]).float()):
        cloud, done = gen[None].to(device), 0
        for p in sorted(passes):
            cloud, done = cleaner.clean(cloud, passes=p - done), p
            rows[p].append(haze_stats(cloud[0].cpu(), real))
    return {p: median_stats(r) for p, r in rows.items()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cleaner_config.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-shards", type=int, default=None, help="use only the first shards (quick trials)")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop and save before this much wall time")
    parser.add_argument("--epochs", type=int, default=None, help="override num_epochs")
    parser.add_argument("--epoch-samples", type=int, default=None, help="override epoch_samples")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--val-path", default=None)
    parser.add_argument("--mixed-precision", default=None, help="override mixed_precision (no or bf16)")
    args = parser.parse_args()
    started = time.time()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d, t, v = cfg["data"], cfg["training"], cfg["validation"]
    epochs = args.epochs or t["num_epochs"]
    checkpoint_dir = args.checkpoint_dir or t["checkpoint_dir"]
    val_path = args.val_path or v["path"]

    dataset = SurfaceDataset(args.cache_dir or d["cache_dir"], "train", num_points=d["num_points"], augment=True,
                             max_shards=args.max_shards)
    sampler = WeightedRandomSampler(torch.as_tensor(sampling_weights(dataset.groups, d["animal_ratio"])),
                                    num_samples=args.epoch_samples or d["epoch_samples"])
    training = CleanerTraining(build_cleaner(cfg), PerturbConfig(**cfg["perturb"]), densities=t["densities"], queries=t["queries"])
    trainer = Trainer(training, dataset, batch_size=t["batch_size"], lr=t["learning_rate"], weight_decay=t["weight_decay"],
                      checkpoint_dir=checkpoint_dir, device=t["device"], ema_decay=t["ema_decay"], num_epochs=epochs,
                      mixed_precision=args.mixed_precision or t["mixed_precision"], lr_schedule=t["lr_schedule"],
                      warmup_steps=t["warmup_steps"], min_lr_ratio=t["min_lr_ratio"], sampler=sampler,
                      num_workers=d["num_workers"])

    start = 1
    if args.resume:
        checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, "model_epoch_*.pt")))
        if checkpoints:
            start = trainer.load_checkpoint(checkpoints[-1]) + 1
            print(f"Resumed from {checkpoints[-1]}")
    params = sum(p.numel() for p in training.model.parameters()) / 1e6
    print(f"{len(dataset)} surfaces, {params:.2f} M parameters, {len(trainer.dataloader)} steps per epoch", flush=True)

    last = 0.0
    for epoch in range(start, epochs + 1):
        if args.max_minutes is not None and (time.time() - started + last) / 60 > args.max_minutes:
            print(f"Time budget reached before epoch {epoch}", flush=True)
            break
        began = time.time()
        loss = trainer.train_epoch(epoch)
        last = time.time() - began
        print(f"Epoch {epoch:03d}/{epochs:03d} | Loss: {loss:.5f} | lr {trainer.optimizer.param_groups[0]['lr']:.1e}, "
              f"{trainer.skipped_steps} non-finite steps skipped | "
              f"{len(trainer.dataloader) * t['batch_size'] / last:.1f} samples/s, {last / 60:.1f} min", flush=True)
        for p, s in validate(trainer.ema.model, val_path, v["passes"]).items():
            print(f"  val {p} pass(es): out>0.05 {s['out>0.05']:.4f} | prec_med {s['prec_med']:.4f} | "
                  f"cov {s['cov_med']:.4f} / {s['cov_p90']:.4f}", flush=True)
        if epoch % t["save_every"] == 0 or epoch == epochs:
            print(f"--> Saved checkpoint to {trainer.save_checkpoint(epoch)}", flush=True)

if __name__ == "__main__":
    main()

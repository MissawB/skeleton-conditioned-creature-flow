"""Trains the head model of the face pass on head crops of the Articulation-XL cache; --resume continues from the last checkpoint."""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import yaml
from torch.utils.data import WeightedRandomSampler
from data.axl.dataset import sampling_weights
from data.axl.head import HeadDataset, collate_heads
from models.creature_dit import CreatureDiT
from models.creature_flow import CreatureFlowMatching
from models.head_flow import HeadFlowMatching, load_body_encoder
from models.shape_encoder import ShapeEncoder
from pipeline.trainer import Trainer

def build_head_flow(cfg: dict) -> CreatureFlowMatching:
    """
    With model.head_code, the head model learns its own code from the head crops (the body code says too little
    about a face: trial 2); otherwise z is the frozen code of the body checkpoint.
    """
    m, t = cfg["model"], cfg["training"]
    dit = CreatureDiT(hidden_dim=m["hidden_dim"], num_layers=m["num_layers"], num_heads=m["num_heads"],
                      z_dim=m["z_dim"], data_scale=m["data_scale"])
    if m.get("head_code"):
        return CreatureFlowMatching(dit, ShapeEncoder(z_dim=m["z_dim"]), z_drop_prob=t["z_drop_prob"],
                                    ot_iters=t["ot_iters"], stochastic_z=False)
    encoder, body_scale = load_body_encoder(cfg["body_checkpoint"], z_dim=m["z_dim"])
    return HeadFlowMatching(dit, encoder, body_scale, z_drop_prob=t["z_drop_prob"], ot_iters=t["ot_iters"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/head_config.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-shards", type=int, default=None, help="use only the first shards (quick trials)")
    parser.add_argument("--epochs", type=int, default=None, help="override num_epochs (short trial)")
    parser.add_argument("--checkpoint-dir", default=None, help="override checkpoint_dir (short trial)")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d, t = cfg["data"], cfg["training"]
    epochs = args.epochs or t["num_epochs"]
    checkpoint_dir = args.checkpoint_dir or t["checkpoint_dir"]

    dataset = HeadDataset(d["cache_dir"], "train", head_points=d["head_points"], body_points=d["body_points"],
                          augment=True, max_shards=args.max_shards, dense_dir=d.get("dense_dir"))
    sampler = WeightedRandomSampler(torch.as_tensor(sampling_weights(dataset.groups, d["animal_ratio"])), num_samples=len(dataset))
    fm = build_head_flow(cfg)
    trainer = Trainer(fm, dataset, batch_size=t["batch_size"], lr=t["learning_rate"], weight_decay=t["weight_decay"],
                      checkpoint_dir=checkpoint_dir, device=t["device"], ema_decay=t["ema_decay"],
                      num_epochs=epochs, mixed_precision=t["mixed_precision"],
                      lr_schedule=t["lr_schedule"], warmup_steps=t["warmup_steps"], min_lr_ratio=t["min_lr_ratio"],
                      sampler=sampler, collate_fn=collate_heads, num_workers=d["num_workers"])
    fm.model.to(trainer.device)

    start = 1
    if args.resume:
        checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, "model_epoch_*.pt")))
        if checkpoints:
            start = trainer.load_checkpoint(checkpoints[-1]) + 1
            print(f"Resumed from {checkpoints[-1]}")

    trainable = sum(p.numel() for p in fm.model.parameters() if p.requires_grad) / 1e6
    print(f"{len(dataset)} heads ({dataset.excluded_heads} creatures without a usable named head left out), "
          f"{trainable:.1f} M trainable parameters, {len(trainer.dataloader)} steps per epoch", flush=True)
    for epoch in range(start, epochs + 1):
        began = time.time()
        loss = trainer.train_epoch(epoch)
        elapsed = time.time() - began
        print(f"Epoch {epoch:03d}/{epochs:03d} | Loss: {loss:.5f} | lr {trainer.optimizer.param_groups[0]['lr']:.1e}, "
              f"{trainer.skipped_steps} non-finite steps skipped "
              f"| {len(trainer.dataloader) * t['batch_size'] / elapsed:.0f} samples/s, {elapsed / 60:.1f} min", flush=True)
        if epoch % t["save_every"] == 0 or epoch == epochs:
            print(f"--> Saved checkpoint to {trainer.save_checkpoint(epoch)}", flush=True)

if __name__ == "__main__":
    main()

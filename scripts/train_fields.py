"""Trains the per-joint occupancy field auto-encoder on the field cache; --resume continues from the last checkpoint."""
import argparse
import glob
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from data.axl.dataset import sampling_weights
from data.axl.fields_dataset import FieldDataset, collate_fields
from models.bone_fields import BoneFieldAE

ARGS = ("surface", "owners", "joints", "parents", "joint_mask", "query")

def build_model(cfg: dict) -> BoneFieldAE:
    return BoneFieldAE(**cfg["model"])

def validation_uuids(cache_dir: str) -> set:
    """The 60 validation creatures of scripts/measure_haze.py (empty when the cache has no test split)."""
    from data.axl.build_fields import _shards
    if not _shards(cache_dir, "test"):
        return set()
    from data.axl.dataset import AXLDataset
    from scripts.measure_haze import NUM_CREATURES, select_creatures
    ds = AXLDataset(cache_dir, "test", augment=False)
    evaluation = select_creatures(ds, NUM_CREATURES, 0)
    return set(ds.uuids[select_creatures(ds, NUM_CREATURES, 1, exclude=evaluation)].tolist())

def balanced_weights(occ: torch.Tensor, n_near: int) -> torch.Tensor:
    """
    (B,Q) loss weights giving inside and outside the same total weight, separately over the near queries (the first
    n_near of each row) and the volume ones; a part holding one class only keeps weight 1. The sheet thickening labels
    most near queries inside, which pushes the learnt surface outwards where the model hesitates.
    """
    w = torch.ones_like(occ, dtype=torch.float)
    for part in (slice(0, n_near), slice(n_near, occ.shape[1])):
        o = occ[:, part]
        n_in, n_out = o.sum(), (~o).sum()
        if n_in and n_out:
            w[:, part] = torch.where(o, o.numel() / (2 * n_in), o.numel() / (2 * n_out))
    return w

AMP = {"bf16": torch.bfloat16, "fp16": torch.float16}

def _step(model, batch, device, n_near=None, precision="bf16"):
    """BCE and accuracy of a batch; with n_near the BCE is weighted by balanced_weights."""
    args = [batch[k].to(device) for k in ARGS]
    with torch.autocast("cuda", dtype=AMP.get(precision, torch.bfloat16), enabled=device == "cuda" and precision in AMP):
        logits = model(*args)
    occ = batch["occ"].to(device)
    weight = balanced_weights(occ, n_near) if n_near is not None else None
    loss = F.binary_cross_entropy_with_logits(logits.float(), occ.float(), weight=weight)
    return loss, ((logits.float() > 0) == occ).float().mean()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_config.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop and save before this much wall time")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--fields-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--mixed-precision", default="bf16", choices=["bf16", "fp16", "no"],
                        help="fp16 (GPUs without bf16, such as Kaggle's T4) scales the loss")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d, t = cfg["data"], cfg["training"]
    d["fields_dir"], d["cache_dir"] = args.fields_dir or d["fields_dir"], args.cache_dir or d["cache_dir"]
    device = t.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    ckpt_dir = args.checkpoint_dir or t["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    sizes = dict(num_surface=d["num_surface"], num_query=d["num_query"], edge_share=d.get("edge_share", 0.25),
                 near_share=d.get("near_share", 0.8))
    train = FieldDataset(d["fields_dir"], d["cache_dir"], "train", oversample=d.get("oversample", 1.0), **sizes)
    val_uuids = validation_uuids(d["cache_dir"])
    val = FieldDataset(d["fields_dir"], d["cache_dir"], "test", uuids=val_uuids, **sizes) if val_uuids else None
    weights = sampling_weights(train.groups, d.get("animal_ratio", 0.7))
    loader = DataLoader(train, batch_size=t["batch_size"], sampler=WeightedRandomSampler(weights, len(train)),
                        collate_fn=collate_fields, num_workers=d.get("num_workers", 4), persistent_workers=d.get("num_workers", 4) > 0)
    model = build_model(cfg).to(device)
    n_near = int(round(sizes["num_query"] * sizes["near_share"])) if t.get("balance") else None
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if args.mixed_precision == "fp16" and device == "cuda" else None
    start = 1
    if args.resume:
        found = sorted(glob.glob(os.path.join(ckpt_dir, "model_epoch_*.pt")))
        if found:
            state = torch.load(found[-1], map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
            if scaler is not None and "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            start = state["epoch"] + 1
    epochs = t["num_epochs"]
    began, last = time.time(), 0.0
    print(f"{len(train)} train creatures, {len(val) if val else 0} validation, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {device}", flush=True)
    for epoch in range(start, epochs + 1):
        lr = t["learning_rate"] * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / max(epochs, 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        tick, losses, seen = time.time(), [], 0
        for batch in loader:
            loss, _ = _step(model, batch, device, n_near, args.mixed_precision)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)            # skips the step when the fp16 gradients overflowed
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            losses.append(loss.item()); seen += len(batch["uuid"])
        line = f"Epoch {epoch:03d}/{epochs:03d} | bce {np.mean(losses):.4f} | lr {lr:.1e} | {seen / (time.time() - tick):.1f} creatures/s"
        if val is not None:
            model.eval()
            with torch.no_grad():
                stats = [_step(model, collate_fields([val[n]]), device, precision=args.mixed_precision) for n in range(len(val))]
            line += f" | val bce {np.mean([s[0].item() for s in stats]):.4f} acc {np.mean([s[1].item() for s in stats]):.4f}"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "config": cfg,
                    **({"scaler": scaler.state_dict()} if scaler is not None else {})},
                   os.path.join(ckpt_dir, f"model_epoch_{epoch:03d}.pt"))
        print(line, flush=True)
        last = time.time() - tick
        if args.max_minutes is not None and time.time() - began + last > args.max_minutes * 60:
            print(f"Time budget reached after epoch {epoch}", flush=True)
            break

if __name__ == "__main__":
    main()

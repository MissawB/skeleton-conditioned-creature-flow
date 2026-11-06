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

def _pick(loss: torch.Tensor, m: int, hard_share: float) -> torch.Tensor:
    """(B,m) indices into each row of loss: the round(m * hard_share) highest losses, then a uniform draw of the rest."""
    h = int(round(m * hard_share))
    order = loss.argsort(dim=1, descending=True)
    rest = order[:, h:]
    draw = torch.rand(rest.shape, device=loss.device).argsort(dim=1)[:, :m - h]
    return torch.cat([order[:, :h], torch.gather(rest, 1, draw)], dim=1)

def select_queries(loss: torch.Tensor, pool_near: int, n_near: int, num_query: int, hard_share: float) -> torch.Tensor:
    """
    (B,num_query) indices into candidate queries (the first pool_near of each row near, the rest volume): n_near near
    queries then num_query - n_near volume ones, each part keeping its highest losses for hard_share of its draw.
    Curriculum DeepSDF's error-driven sampling, online: what the model misclassifies, whatever kind of part it lies on.
    """
    near = _pick(loss[:, :pool_near], n_near, hard_share)
    volume = _pick(loss[:, pool_near:], num_query - n_near, hard_share) + pool_near
    return torch.cat([near, volume], dim=1)

AMP = {"bf16": torch.bfloat16, "fp16": torch.float16}

def micro_batches(batch: dict, size: int) -> list:
    """The batch cut into consecutive pieces of at most size creatures (all of it when size is 0)."""
    n = len(batch["uuid"])
    if not size or size >= n:
        return [batch]
    return [{k: v[i:i + size] for k, v in batch.items()} for i in range(0, n, size)]

def latent_penalty(codes, joint_mask: torch.Tensor) -> torch.Tensor:
    """Mean square of the codes, plus that of the anchor latents if any, over the real joints: what a generator must draw stays small."""
    codes, anchors = codes if isinstance(codes, tuple) else (codes, None)
    penalty = (codes[joint_mask].float() ** 2).mean()
    return penalty if anchors is None else penalty + (anchors[1][joint_mask].float() ** 2).mean()

def _step(model, batch, device, n_near=None, precision="bf16", mining=None, latent_reg=0.0):
    """
    BCE and accuracy of a batch; with n_near the BCE is weighted by balanced_weights. mining = (pool_near, n_near,
    num_query, hard_share) scores the batch's candidate queries without gradients and trains on select_queries.
    latent_reg adds that weight times latent_penalty to the loss.
    """
    args = [batch[k].to(device) for k in ARGS]
    occ = batch["occ"].to(device)
    with torch.autocast("cuda", dtype=AMP.get(precision, torch.bfloat16), enabled=device == "cuda" and precision in AMP):
        codes = model.encode(*args[:5])
        if mining is None:
            logits = model.decode(codes, *args[2:5], args[5])
        else:
            query = args[5]
            if mining[3] > 0:
                with torch.no_grad():
                    scores = torch.cat([model.decode(codes, *args[2:5], q) for q in query.split(mining[2], dim=1)], dim=1)
                loss = F.binary_cross_entropy_with_logits(scores.float(), occ.float(), reduction="none")
            else:
                loss = torch.zeros(occ.shape, device=occ.device)
            pick = select_queries(loss, *mining)
            occ = torch.gather(occ, 1, pick)
            logits = model.decode(codes, *args[2:5], torch.gather(query, 1, pick[..., None].expand(-1, -1, 3)))
    weight = balanced_weights(occ, n_near) if n_near is not None else None
    loss = F.binary_cross_entropy_with_logits(logits.float(), occ.float(), weight=weight)
    if latent_reg:
        loss = loss + latent_reg * latent_penalty(codes, args[4])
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
    pool = d.get("query_pool", 1.0)
    train = FieldDataset(d["fields_dir"], d["cache_dir"], "train", oversample=d.get("oversample", 1.0), query_pool=pool, **sizes)
    val_uuids = validation_uuids(d["cache_dir"])
    val = FieldDataset(d["fields_dir"], d["cache_dir"], "test", uuids=val_uuids, **sizes) if val_uuids else None
    weights = sampling_weights(train.groups, d.get("animal_ratio", 0.7))
    loader = DataLoader(train, batch_size=t["batch_size"], sampler=WeightedRandomSampler(weights, len(train)),
                        collate_fn=collate_fields, num_workers=d.get("num_workers", 4), persistent_workers=d.get("num_workers", 4) > 0)
    model = build_model(cfg).to(device)
    near = int(round(sizes["num_query"] * sizes["near_share"]))
    n_near = near if t.get("balance") else None
    pool_near = int(round(int(round(sizes["num_query"] * pool)) * sizes["near_share"]))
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
        hard = t.get("hard_share", 0.0) * min(1.0, (epoch - 1) / max(t.get("mine_warmup", 0), 1))
        mining = (pool_near, near, sizes["num_query"], hard) if pool > 1 else None
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss, n = 0.0, len(batch["uuid"])
            for part in micro_batches(batch, t.get("micro_batch", 0)):    # gradient accumulation: same step, less memory
                part_loss = _step(model, part, device, n_near, args.mixed_precision, mining, t.get("latent_reg", 0.0))[0] * (len(part["uuid"]) / n)
                (scaler.scale(part_loss) if scaler is not None else part_loss).backward()
                loss += part_loss.detach()
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)            # skips the step when the fp16 gradients overflowed
                scaler.update()
            else:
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

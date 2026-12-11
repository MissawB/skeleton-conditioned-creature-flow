"""
Trains the bone code generator on the code targets; --resume continues from the last checkpoint. training.init_from starts
from another run's weights with a fresh optimizer and schedule (a fine-tuning); training.head_weight counts the head joints
more in the loss (reports/État de l'art têtes nettes.md, E2). model.kind "head" trains the head code generator with a code per
bone (models/head_code_flow.py, §10 of the same report) on the head crops of data/axl/head_code_dataset.py; starting it
from code_flow's weights leaves its joint code encoder new. Runs on Kaggle.
"""
import argparse
import glob
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from data.axl.code_dataset import CodeDataset, collate_codes, overfit_uuids
from data.axl.dataset import sampling_weights
from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow, normalize_stats
from models.shape_encoder import ShapeEncoder
from scripts.train_fields import AMP, micro_batches

KEYS = ("codes", "positions", "latents", "joints", "parents", "presence", "joint_mask", "points")
HEAD_KEYS = KEYS + ("head",)
LOCAL_KEYS = KEYS + ("local", "local_count")

def latest_checkpoint(folder: str):
    """The checkpoint of the highest epoch in a folder (epochs compared as numbers: 1000 comes after 900), or None."""
    found = glob.glob(os.path.join(folder, "model_epoch_*.pt"))
    return max(found, key=lambda p: int(os.path.basename(p)[len("model_epoch_"):-len(".pt")])) if found else None

def joint_code_gain(flow, batch: dict, seeds: int = 8) -> tuple:
    """(loss with the joint codes, with the null ones) of the head generator on batch, the same noise for both: a gap
    says it reads them."""
    saved, out = (flow.local_dropout, flow.z_dropout, flow.training), []
    flow.eval()
    with torch.no_grad():
        for drop in (0.0, 1.0):
            flow.local_dropout, flow.z_dropout = drop, 0.0
            losses = []
            for s in range(seeds):
                torch.manual_seed(1000 + s)
                losses.append(float(flow.loss(batch)))
            out.append(float(np.mean(losses)))
    flow.local_dropout, flow.z_dropout = saved[0], saved[1]
    flow.train(saved[2])
    return tuple(out)

def build_flow(cfg: dict) -> BoneCodeFlow:
    m = cfg["model"]
    if m.get("kind") == "head":
        from models.head_code_flow import HeadCodeFlow, LocalBoneEncoder
        local = LocalBoneEncoder(local_dim=m["denoiser"]["local_dim"], **m.get("local_encoder", {}))
        return HeadCodeFlow(BoneCodeDenoiser(**m["denoiser"]), ShapeEncoder(z_dim=m["denoiser"]["z_dim"], **m.get("shape_encoder", {})),
                            local, z_dropout=m.get("z_dropout", 0.1), local_dropout=m.get("local_dropout", 0.1))
    return BoneCodeFlow(BoneCodeDenoiser(**m["denoiser"]), ShapeEncoder(z_dim=m["denoiser"]["z_dim"], **m.get("shape_encoder", {})),
                        z_dropout=m.get("z_dropout", 0.1))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--mixed-precision", default="bf16", choices=["bf16", "fp16", "no"])
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d, t = cfg["data"], cfg["training"]
    device = t.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    ckpt_dir = args.checkpoint_dir or t["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    head_weight = float(t.get("head_weight", 1.0))
    heads = head_weight != 1.0
    kind_head = cfg["model"].get("kind") == "head"
    if kind_head:
        from data.axl.head_code_dataset import HeadCodeDataset, collate_heads
        train = HeadCodeDataset(d["cache_dir"], d["targets_dir"], "train", num_cloud=d.get("num_cloud", 2048), local_points=d.get("local_points", 64),
                                local_jitter=d.get("local_jitter", 0.0), local_keep=d.get("local_keep", 1.0))
        if d.get("overfit"):
            train = HeadCodeDataset(d["cache_dir"], d["targets_dir"], "train", uuids=set(sorted(train.heads)[:d["overfit"]]),
                                    num_cloud=d.get("num_cloud", 2048), local_points=d.get("local_points", 64), heads=train.heads)
        print(f"Head crops: {len(train)} creatures, {train.skipped} without a head left out", flush=True)
        probe = None
        if d.get("probe", 0):      # test creatures the gain of the joint codes is printed on, every probe_every epochs
            from data.axl.code_targets import load_targets
            first = set(sorted(load_targets(d["targets_dir"], "test"))[:d["probe"]])
            held = HeadCodeDataset(d["cache_dir"], d["targets_dir"], "test", uuids=first, num_cloud=d.get("num_cloud", 2048),
                                   local_points=d.get("local_points", 64))
            if len(held):
                part = collate_heads([held.item(n, np.random.default_rng(n)) for n in range(len(held))])
                probe = {k: part[k] for k in LOCAL_KEYS}
                print(f"Probe: {len(held)} test heads", flush=True)
    else:
        train = CodeDataset(d["cache_dir"], d["targets_dir"], "train", num_cloud=d.get("num_cloud", 2048), head_masks=heads and not d.get("overfit"))
    if d.get("overfit") and not kind_head:
        train = CodeDataset(d["cache_dir"], d["targets_dir"], "train", uuids=overfit_uuids(train, d["overfit"]), num_cloud=d.get("num_cloud", 2048),
                            head_masks=heads)
    flow = build_flow(cfg)
    flow.set_stats(normalize_stats({u: train.targets[u] for u, _ in train.items}))
    if t.get("init_from") and not (args.resume and latest_checkpoint(ckpt_dir)):
        missing, unexpected = flow.load_state_dict(torch.load(t["init_from"], map_location="cpu", weights_only=False)["model"], strict=not kind_head)
        new = [k for k in missing if not k.startswith(("local_encoder.", "denoiser.local_in.", "null_local"))]
        if new or unexpected:
            raise ValueError(f"{t['init_from']} does not fit: missing {new}, unexpected {unexpected}")
        print(f"Starting from {t['init_from']}" + (f" ({len(missing)} new tensors)" if missing else ""), flush=True)
    flow = flow.to(device)
    weights = sampling_weights(train.groups, d.get("animal_ratio", 0.7))
    workers = d.get("num_workers", 2)
    loader = DataLoader(train, batch_size=t["batch_size"], sampler=WeightedRandomSampler(weights, len(train)), collate_fn=collate_heads if kind_head else collate_codes,
                        num_workers=workers, persistent_workers=workers > 0)
    if t.get("train_only"):    # the rest frozen: only the parameters whose name starts with one of these learn
        prefixes = tuple(t["train_only"])
        for name, p in flow.named_parameters():
            p.requires_grad_(name.startswith(prefixes))
        trained = sum(p.numel() for p in flow.parameters() if p.requires_grad)
        if not trained:
            raise ValueError(f"train_only {list(prefixes)} matches no parameter")
        print(f"Training only {list(prefixes)}: {trained} parameters, the rest frozen", flush=True)
    opt = torch.optim.AdamW([p for p in flow.parameters() if p.requires_grad], lr=t["learning_rate"], weight_decay=t.get("weight_decay", 0.0))
    scaler = torch.amp.GradScaler("cuda") if args.mixed_precision == "fp16" and device == "cuda" else None
    start = 1
    if args.resume:
        found = latest_checkpoint(ckpt_dir)
        if found:
            state = torch.load(found, map_location="cpu", weights_only=False)
            flow.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
            if scaler is not None and "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            start = state["epoch"] + 1
    epochs, every = t["num_epochs"], t.get("save_every", 5)
    if heads and not kind_head:
        with_head = sum(bool(m.any()) for m in train.heads.values())
        print(f"Head weight {head_weight}: {with_head}/{len(train)} creatures with head joints", flush=True)
    print(f"{len(train)} train creatures ({int((train.groups == 'animal').sum())} animals), "
          f"{sum(p.numel() for p in flow.parameters()) / 1e6:.2f} M parameters, {device}", flush=True)
    began, last, best = time.time(), 0.0, math.inf
    for epoch in range(start, epochs + 1):
        lr = t["learning_rate"] * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / max(epochs, 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        flow.train()
        tick, losses, seen = time.time(), [], 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss, n = 0.0, len(batch["uuid"])
            for part in micro_batches(batch, t.get("micro_batch", 0)):
                moved = {k: part[k].to(device) for k in (LOCAL_KEYS if kind_head else HEAD_KEYS if heads else KEYS)}
                with torch.autocast("cuda", dtype=AMP.get(args.mixed_precision, torch.bfloat16), enabled=device == "cuda" and args.mixed_precision in AMP):
                    part_loss = flow.loss(moved, head_weight=head_weight) * (len(part["uuid"]) / n)
                (scaler.scale(part_loss) if scaler is not None else part_loss).backward()
                loss += part_loss.detach()
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in flow.parameters() if p.requires_grad], 1.0)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            losses.append(float(loss)); seen += n
        last = time.time() - tick
        print(f"Epoch {epoch:03d}/{epochs:03d} | loss {np.mean(losses):.4f} | lr {lr:.1e} | {seen / last:.1f} creatures/s", flush=True)
        over = args.max_minutes is not None and time.time() - began + last > args.max_minutes * 60
        if epoch % every == 0 or epoch == epochs or over:
            torch.save({"model": flow.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "config": cfg,
                        **({"scaler": scaler.state_dict()} if scaler is not None else {})},
                       os.path.join(ckpt_dir, f"model_epoch_{epoch:03d}.pt"))
        if kind_head and probe is not None and (epoch % d.get("probe_every", 10) == 0 or epoch == epochs or over or epoch == start):
            with_codes, without = joint_code_gain(flow, {k: v.to(device) for k, v in probe.items()})
            print(f"Probe epoch {epoch:03d} | loss with joint codes {with_codes:.4f} | null codes {without:.4f}", flush=True)
            if t.get("keep_best") and with_codes < best:    # early stopping on the probe: the weights alone, about 120 MB
                best = with_codes
                torch.save({"model": flow.state_dict(), "epoch": epoch, "probe": with_codes, "config": cfg}, os.path.join(ckpt_dir, "best.pt"))
                print(f"Best probe so far: epoch {epoch:03d}, saved best.pt", flush=True)
        if over:
            print(f"Time budget reached after epoch {epoch}", flush=True)
            break

if __name__ == "__main__":
    main()

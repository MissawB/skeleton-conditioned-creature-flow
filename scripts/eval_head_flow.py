"""
Clouds of the head code generator with a code per bone (reports/État de l'art têtes nettes.md, §10) for
scripts/head_code_flow.py to measure: for each validation creature, its whole rig decoded with its code targets, the head
joints' codes replaced by generated ones (the neck keeps its target). Saved as "généré" (joint codes read from the
creature's own points), "sans_z" (the null joint codes: whether the generator reads them) and "cible" (the targets alone,
the ceiling), in the layout of scripts/eval_code_flow.py. A creature without a head keeps its targets in every source.
Runs on Kaggle.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from scripts.eval_code_flow import _device, surface_of
from scripts.train_code_flow import build_flow, latest_checkpoint
from scripts.train_fields import build_model


def hybrid_codes(target: dict, index: np.ndarray, head: np.ndarray, generated: tuple) -> tuple:
    """(codes (1,J,C), (positions, latents)) of the whole rig: the targets, with the crop's head joints (index[head])
    taking the generated codes of the crop (n,...)."""
    tensor = lambda x: torch.from_numpy(np.array(x, np.float32))[None].to(_device)
    codes, positions, latents = tensor(target["codes"]), tensor(target["positions"]), tensor(target["latents"])
    rows, picked = torch.as_tensor(index[head], device=_device), torch.as_tensor(np.flatnonzero(head), device=_device)
    g_codes, (g_positions, g_latents) = generated
    codes[0, rows], positions[0, rows], latents[0, rows] = g_codes[0, picked], g_positions[0, picked], g_latents[0, picked]
    return codes, (positions, latents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="a checkpoint, or a folder to take its last one")
    parser.add_argument("--fields-config", required=True)
    parser.add_argument("--fields-checkpoint", required=True)
    parser.add_argument("--set", choices=("val", "eval"), default="val")
    parser.add_argument("--split", default="test", help="split of the creatures (train: scripts/head_reference.py, §18)")
    parser.add_argument("--reference", default=None, help="real clouds listing the creatures (default: the kaggle058 set)")
    parser.add_argument("--guidance", type=float, default=1.0, help="guidance on the joint codes (1: none)")
    parser.add_argument("--skip-targets", action="store_true")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="first creatures only (0: all)")
    parser.add_argument("--out", required=True, help="prefix of the .npz and .json outputs")
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.head_code_dataset import HeadCodeDataset
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.fields_config, encoding="utf-8") as f:
        fields_cfg = yaml.safe_load(f)
    d = cfg["data"]
    path = latest_checkpoint(args.checkpoint) if os.path.isdir(args.checkpoint) else args.checkpoint
    print(path, flush=True)
    flow = build_flow(cfg).to(_device).eval()
    flow.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    ae = build_model(fields_cfg).to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])
    reference = np.load(args.reference or f"data/cache/haze/kaggle058_{args.set}_8192.npz")
    uuids = [str(u) for u in reference["uuids"]][:args.limit or None]
    from data.axl.dataset import AXLDataset
    probe = AXLDataset(d["cache_dir"], args.split, augment=False, appendages=True)
    index_of = {str(u): k for k, u in enumerate(probe.uuids)}
    heads = {u: head_joint_mask(probe, index_of[u]) for u in uuids}
    ds = HeadCodeDataset(d["cache_dir"], d["targets_dir"], args.split, uuids=set(uuids), num_cloud=d.get("num_cloud", 2048),
                         local_points=d.get("local_points", 64), heads=heads)
    position = {u: n for n, (u, _) in enumerate(ds.items)}
    clouds, without_head = {}, []
    for n, u in enumerate(uuids):
        i = index_of[u]
        raw = ds.axl.deformed(i, np.random.default_rng(n), augment=False)
        rig = {"joints": torch.from_numpy(raw["joints"].astype(np.float32))[None], "parents": torch.from_numpy(raw["parents"].astype(np.int64))[None]}
        target = ds.targets[u]
        tensor = lambda x: torch.from_numpy(np.array(x, np.float32))[None].to(_device)
        target_codes = (tensor(target["codes"]), (tensor(target["positions"]), tensor(target["latents"])))
        if not args.skip_targets or u not in position:
            target_cloud = surface_of(ae, target_codes, rig, args.resolution)
        if not args.skip_targets:
            clouds[f"cible_{n}"] = target_cloud
        if u not in position:
            without_head.append(u)
            clouds[f"généré_{n}"] = clouds[f"sans_z_{n}"] = target_cloud
            print(f"{n + 1}/{len(uuids)} {u[:8]} no head: targets kept", flush=True)
            continue
        item = ds.item(position[u], np.random.default_rng(0))
        dev = lambda x: x[None].to(_device)
        joints, parents = dev(item["joints"]), dev(item["parents"])
        presence, mask = torch.ones(joints.shape[:2], device=_device), torch.ones(joints.shape[:2], dtype=torch.bool, device=_device)
        z = flow.encode(dev(item["points"]))
        local = flow.encode_local(dev(item["local"]), dev(item["local_count"]))
        index, head = item["index"].numpy(), item["head"].numpy()
        for name, code in (("généré", local), ("sans_z", None)):
            generated = flow.sample(joints, parents, presence, mask, z, seed=0, local=code, guidance=args.guidance if code is not None else 1.0)
            clouds[f"{name}_{n}"] = surface_of(ae, hybrid_codes(target, index, head, generated), rig, args.resolution)
        print(f"{n + 1}/{len(uuids)} {u[:8]} {int(head.sum())} head joints", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(f"{args.out}.npz", uuids=np.array(uuids), **{k: v for k, v in clouds.items() if v is not None})
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"checkpoint": path, "split": args.split, "guidance": args.guidance, "creatures": len(uuids), "without_head": without_head}, f, indent=1)
    print(f"{len(uuids)} creatures, {len(without_head)} without a head", flush=True)


if __name__ == "__main__":
    main()

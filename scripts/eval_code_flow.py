"""
Scores the bone code generator: surfaces of generated codes against the real clouds, the targets and appendage_v1, plus the
recognition score and its control without shape code. Runs on Kaggle.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from data.axl.dataset import AXLDataset
from pipeline.recognition import recognition
from scripts.eval_fields import _plate, field_surface, score_creature, summarize
from scripts.train_code_flow import build_flow, latest_checkpoint
from scripts.train_fields import build_model

_device = "cuda" if torch.cuda.is_available() else "cpu"

def surface_of(ae, codes, rig: dict, resolution: int, seed: int = 0):
    """(8192,3) cloud on the zero level of codes decoded on rig {joints, parents} (1,J,...), or None."""
    joints, parents = rig["joints"].to(_device), rig["parents"].to(_device)
    mask = torch.ones(joints.shape[:2], dtype=torch.bool, device=_device)
    fn = lambda q: ae.decode(codes, joints, parents, mask, q.to(_device)[None])[0]
    with torch.no_grad():
        return field_surface(fn, rig["joints"][0], rig["parents"][0], resolution, rng=np.random.default_rng(seed), chunk=65536 // max(ae.anchors // 4, 1))

def creature_clouds(flow, ae, rig: dict, z, seeds: list, resolution: int, guidance: float = 1.0) -> list:
    """Surface of a sample per seed, for the rig and shape code z (None: the control without shape code), with
    classifier-free guidance w on the code (BoneCodeFlow.sample)."""
    joints, parents = rig["joints"].to(_device), rig["parents"].to(_device)
    presence, mask = torch.ones(joints.shape[:2], device=_device), torch.ones(joints.shape[:2], dtype=torch.bool, device=_device)
    return [surface_of(ae, flow.sample(joints, parents, presence, mask, z, seed=s, guidance=guidance), rig, resolution, s) for s in seeds]

def target_surface(ae, target: dict, rig: dict, resolution: int):
    """Surface of a creature's stored targets, what the generator can reach at best."""
    tensor = lambda x: torch.from_numpy(np.asarray(x, np.float32))[None].to(_device)
    return surface_of(ae, (tensor(target["codes"]), (tensor(target["positions"]), tensor(target["latents"]))), rig, resolution)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="a checkpoint, or a folder to take its last one")
    parser.add_argument("--fields-config", required=True)
    parser.add_argument("--fields-checkpoint", required=True)
    parser.add_argument("--set", choices=("val", "eval", "overfit"), required=True)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--no-z", action="store_true", help="also score the control without shape code")
    parser.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance on the shape code (1: none)")
    parser.add_argument("--skip-targets", action="store_true", help="leave out the targets' surfaces (unchanged by a new generator)")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--plate-rows", type=int, default=8)
    parser.add_argument("--out", required=True, help="prefix of the .npz, .json and .png outputs")
    args = parser.parse_args()
    from data.axl.code_dataset import overfit_uuids, CodeDataset
    from data.axl.code_targets import load_targets
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.fields_config, encoding="utf-8") as f:
        fields_cfg = yaml.safe_load(f)
    d = cfg["data"]
    path = latest_checkpoint(args.checkpoint) if os.path.isdir(args.checkpoint) else args.checkpoint
    print(path, flush=True)
    state = torch.load(path, map_location="cpu", weights_only=False)
    flow = build_flow(cfg).to(_device).eval()
    flow.load_state_dict(state["model"])
    ae = build_model(fields_cfg).to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])
    split = "train" if args.set == "overfit" else "test"
    extended, main_rig = AXLDataset(d["cache_dir"], split, augment=False, appendages=True), AXLDataset(d["cache_dir"], split, num_points=8192, augment=False)
    index = {str(u): k for k, u in enumerate(extended.uuids)}
    targets = load_targets(d["targets_dir"], split)
    if args.set == "overfit":
        uuids = sorted(overfit_uuids(CodeDataset(d["cache_dir"], d["targets_dir"], "train"), d.get("overfit", 100)))
        reference = None
    else:
        reference = np.load(f"data/cache/haze/kaggle058_{args.set}_8192.npz")
        uuids = [str(u) for u in reference["uuids"]]
    rows = {name: [] for name in ("généré", "cible", "sans_z", "appendage_v1")}
    clouds, reals, groups = {name: [] for name in rows}, [], []
    plate = []
    for n, u in enumerate(uuids):
        i = index[u]
        rng = np.random.default_rng(n)
        raw = extended.deformed(i, rng, augment=False)
        rig = {"joints": torch.from_numpy(raw["joints"].astype(np.float32))[None], "parents": torch.from_numpy(raw["parents"].astype(np.int64))[None]}
        base = main_rig.deformed(i, np.random.default_rng(0), augment=False)
        joints, parents = torch.from_numpy(base["joints"].astype(np.float32)), torch.from_numpy(base["parents"].astype(np.int64))
        real = reference["real"][n].astype(np.float32) if reference is not None else base["points"][rng.choice(len(base["points"]), 8192)].astype(np.float32)
        reals.append(real); groups.append(str(extended.groups[i]))
        z = flow.encode(extended.encoder_cloud(i, d.get("num_cloud", 2048), np.random.default_rng(0))[None].to(_device))
        generated = creature_clouds(flow, ae, rig, z, list(range(args.draws)), args.resolution, args.guidance)
        row = {"réel": real, "généré": generated[0], "généré 2": generated[1] if len(generated) > 1 else None}
        rows["généré"].append(score_creature(generated[0], real, joints, parents)); clouds["généré"].append(generated[0])
        if u in targets and not args.skip_targets:
            row["cible"] = target_surface(ae, targets[u], rig, args.resolution)
            rows["cible"].append(score_creature(row["cible"], real, joints, parents)); clouds["cible"].append(row["cible"])
        if args.no_z:
            control = creature_clouds(flow, ae, rig, None, [0], args.resolution)[0]
            rows["sans_z"].append(score_creature(control, real, joints, parents)); clouds["sans_z"].append(control)
        if reference is not None:
            row["appendage_v1"] = reference["gen"][n].astype(np.float32)
            rows["appendage_v1"].append(score_creature(row["appendage_v1"], real, joints, parents)); clouds["appendage_v1"].append(row["appendage_v1"])
        if len(plate) < args.plate_rows:
            plate.append((u[:8], row))
        print(f"{n + 1}/{len(uuids)} {u[:8]}", flush=True)
    results = {"surface": {k: summarize(v) for k, v in rows.items() if v},
               "recognition": {k: recognition(v, reals, groups) for k, v in clouds.items() if len(v) == len(reals)}}
    for name, s in results["surface"].items():
        print(f"{name:12s} out>0.02 {s['out>0.02']:.4f} | out>0.05 {s['out>0.05']:.4f} | lost {s['pooled_lost']:.4f} | lost_far {s['pooled_lost_far']:.4f}", flush=True)
    for name, r in results["recognition"].items():
        print(f"{name:12s} recognition {r['top1']:.3f} | within group {r['top1_same_group']:.3f}", flush=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"uuids": uuids, "groups": groups, **results}, f, indent=1)
    np.savez(f"{args.out}.npz", uuids=np.array(uuids), **{f"{name}_{n}": c for name, part in clouds.items() for n, c in enumerate(part) if c is not None})
    _plate(plate, f"{args.out}.png", names=["réel", "appendage_v1", "cible", "généré", "généré 2"])

if __name__ == "__main__":
    main()

"""
Is the field decoder what blurs the generated heads (reports/État de l'art têtes nettes.md, §19-§20)? For creatures of a
reference (scripts/head_reference.py), the head joints' codes are sampled by the head generator, and their error to the
targets is measured in the generator's normalised space, per part (codes, positions, latents). Each creature is then
decoded under several sources, every one of them the targets with only the head joints changed:
- "cible": the targets alone; "généré": the generated head (the flow's error, as in scripts/eval_head_flow.py);
- "bruit_<s>": the targets plus gaussian noise, per dimension s times the RMS of the flow's error over all head joints;
- "gen_codes", "gen_positions", "gen_latents": the targets with that part alone taken from the generated head;
- "pas_<n>": the generated head sampled with n Euler steps instead of 50.
Clouds go to <out>.npz for scripts/head_code_flow.py (--sources), error sizes to <out>.json. Runs on CPU at a reduced
resolution, a few creatures at a time.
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
from scripts.eval_head_flow import hybrid_codes
from scripts.train_code_flow import build_flow
from scripts.train_fields import build_model

PARTS = ("codes", "positions", "latents")


def normalised_error(flow, generated: tuple, target: dict, index: np.ndarray, head: np.ndarray) -> list:
    """Per part, the (n_head, ...) error of the generated head joints to their targets, in the flow's normalised space."""
    g_codes, (g_positions, g_latents) = generated
    picked = np.flatnonzero(head)
    out = []
    for part, g, name in zip(PARTS, (g_codes, g_positions, g_latents), ("code", "position", "latent")):
        t = torch.from_numpy(np.asarray(target[part], np.float32)[index[head]])
        std = getattr(flow, f"{name}_std").cpu()
        out.append(((g[0, picked].cpu() - t) / std).numpy())
    return out


def noisy_codes(flow, target: dict, index: np.ndarray, head: np.ndarray, rms: list, scale: float, rng) -> tuple:
    """generated-like (codes, (positions, latents)) of the crop: the head joints' targets plus noise of scale x rms."""
    parts = []
    for part, r, name in zip(PARTS, rms, ("code", "position", "latent")):
        t = np.asarray(target[part], np.float32)[index]
        std = getattr(flow, f"{name}_std").cpu().numpy()
        noise = rng.standard_normal(t.shape).astype(np.float32) * r * std * scale
        parts.append(torch.from_numpy(t + noise * head.reshape((-1,) + (1,) * (t.ndim - 1)))[None].to(_device))
    return parts[0], (parts[1], parts[2])


def swapped_codes(target: dict, index: np.ndarray, generated: tuple, part: str) -> tuple:
    """the crop's targets with one part taken from the generated head (crop order, every crop joint)."""
    g_codes, (g_positions, g_latents) = generated
    crop = {p: torch.from_numpy(np.asarray(target[p], np.float32)[index])[None].to(_device) for p in PARTS}
    crop[part] = {"codes": g_codes, "positions": g_positions, "latents": g_latents}[part]
    return crop["codes"], (crop["positions"], crop["latents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fields-config", required=True)
    parser.add_argument("--fields-checkpoint", required=True)
    parser.add_argument("--reference", required=True, help="real clouds listing the creatures (scripts/head_reference.py)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--targets-dir", default=None, help="code targets (default: the config's)")
    parser.add_argument("--scales", default="0.5,1", help="noise sizes, in RMS of the flow's error")
    parser.add_argument("--steps", default="200", help="other numbers of Euler steps to sample with ('' for none)")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="first creatures only (0: all)")
    parser.add_argument("--out", required=True, help="prefix of the .npz and .json outputs")
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.dataset import AXLDataset
    from data.axl.head_code_dataset import HeadCodeDataset
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.fields_config, encoding="utf-8") as f:
        fields_cfg = yaml.safe_load(f)
    d = cfg["data"]
    flow = build_flow(cfg).to(_device).eval()
    flow.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    ae = build_model(fields_cfg).to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])
    scales = [float(s) for s in args.scales.split(",") if s]
    steps = [int(s) for s in args.steps.split(",") if s]

    reference = np.load(args.reference)
    uuids = [str(u) for u in reference["uuids"]][:args.limit or None]
    probe = AXLDataset(d["cache_dir"], args.split, augment=False, appendages=True)
    index_of = {str(u): k for k, u in enumerate(probe.uuids)}
    heads = {u: head_joint_mask(probe, index_of[u]) for u in uuids}
    ds = HeadCodeDataset(d["cache_dir"], args.targets_dir or d["targets_dir"], args.split, uuids=set(uuids),
                         num_cloud=d.get("num_cloud", 2048), local_points=d.get("local_points", 64), heads=heads)
    position = {u: n for n, (u, _) in enumerate(ds.items)}

    # pass 1: sample every head (cheap), so that the noise can match the flow's error over all of them
    sampled, errors = {}, [[] for _ in PARTS]
    for n, u in enumerate(uuids):
        if u not in position:
            continue
        item = ds.item(position[u], np.random.default_rng(0))
        dev = lambda x: x[None].to(_device)
        joints, parents = dev(item["joints"]), dev(item["parents"])
        presence, mask = torch.ones(joints.shape[:2], device=_device), torch.ones(joints.shape[:2], dtype=torch.bool, device=_device)
        z, local = flow.encode(dev(item["points"])), flow.encode_local(dev(item["local"]), dev(item["local_count"]))
        index, head = item["index"].numpy(), item["head"].numpy()
        runs = {s: flow.sample(joints, parents, presence, mask, z, seed=0, local=local, steps=s) for s in [50] + steps}
        sampled[u] = (index, head, runs)
        for k, e in enumerate(normalised_error(flow, runs[50], ds.targets[u], index, head)):
            errors[k].append(e)
        print(f"sampled {n + 1}/{len(uuids)} {u[:8]}", flush=True)
    rms = [np.sqrt((np.concatenate(e) ** 2).mean(0)) for e in errors]
    sizes = {p: {"rms": float(np.sqrt((r ** 2).mean())), "dims": int(r.size)} for p, r in zip(PARTS, rms)}
    for p, s in sizes.items():
        print(f"error of the generated {p}: RMS {s['rms']:.3f} (normalised, {s['dims']} dimensions)", flush=True)

    # pass 2: decode every source
    sources = ["cible", "généré"] + [f"bruit_{s:g}" for s in scales] + [f"gen_{p}" for p in PARTS] + [f"pas_{s}" for s in steps]
    clouds = {}
    for n, u in enumerate(uuids):
        raw = ds.axl.deformed(index_of[u], np.random.default_rng(n), augment=False)
        rig = {"joints": torch.from_numpy(raw["joints"].astype(np.float32))[None],
               "parents": torch.from_numpy(raw["parents"].astype(np.int64))[None]}
        target = ds.targets[u]
        tensor = lambda x: torch.from_numpy(np.array(x, np.float32))[None].to(_device)
        whole = (tensor(target["codes"]), (tensor(target["positions"]), tensor(target["latents"])))
        cloud = lambda codes: surface_of(ae, codes, rig, args.resolution)
        clouds[f"cible_{n}"] = cloud(whole)
        if u not in sampled:
            for s in sources[1:]:
                clouds[f"{s}_{n}"] = clouds[f"cible_{n}"]
            print(f"{n + 1}/{len(uuids)} {u[:8]} no head: targets kept", flush=True)
            continue
        index, head, runs = sampled[u]
        clouds[f"généré_{n}"] = cloud(hybrid_codes(target, index, head, runs[50]))
        rng = np.random.default_rng(n)
        for s in scales:
            clouds[f"bruit_{s:g}_{n}"] = cloud(hybrid_codes(target, index, head, noisy_codes(flow, target, index, head, rms, s, rng)))
        for p in PARTS:
            clouds[f"gen_{p}_{n}"] = cloud(hybrid_codes(target, index, head, swapped_codes(target, index, runs[50], p)))
        for s in steps:
            clouds[f"pas_{s}_{n}"] = cloud(hybrid_codes(target, index, head, runs[s]))
        print(f"{n + 1}/{len(uuids)} {u[:8]} decoded", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(f"{args.out}.npz", uuids=np.array(uuids), **{k: v for k, v in clouds.items() if v is not None})
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "split": args.split, "creatures": len(uuids), "resolution": args.resolution,
                   "sources": sources, "error": sizes}, f, indent=1, ensure_ascii=False)
    print("sources: " + ",".join(sources), flush=True)


if __name__ == "__main__":
    main()

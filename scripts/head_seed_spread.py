"""
Does the conditioning pin the head joints' codes (reports/État de l'art têtes nettes.md, §20-§21)? For creatures of a
reference (scripts/head_reference.py), the head generator samples the head several times (one seed each); per part
(codes, anchor positions, anchor latents), in the flow's normalised space, it prints and saves:
- "to_target": RMS of each sample's error to the targets (§20 measured about 1 on the anchors);
- "between": RMS of the difference between two samples of the same creature (about 1.4 if the samples were independent
  draws of the data; near 0 if the conditioning pins them);
- "mean_to_target": RMS of the error of the samples' mean;
- "target_spread": RMS of the normalised targets themselves (their distance to the data mean).
No decoding: minutes on CPU.
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from scripts.eval_code_flow import _device
from scripts.head_code_noise import PARTS, normalised_error
from scripts.train_code_flow import build_flow


def spread(errors: list) -> dict:
    """errors: per seed, an (n, ...) error to the targets of the same joints. RMS to target, between seeds, of the mean."""
    e = np.stack(errors)
    rms = lambda x: float(np.sqrt((x ** 2).mean()))
    pairs = [e[a] - e[b] for a, b in itertools.combinations(range(len(e)), 2)]
    return {"to_target": rms(e), "between": rms(np.stack(pairs)) if pairs else float("nan"), "mean_to_target": rms(e.mean(0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--targets-dir", default=None)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", required=True, help="the .json output")
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.dataset import AXLDataset
    from data.axl.head_code_dataset import HeadCodeDataset
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    flow = build_flow(cfg).to(_device).eval()
    flow.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    uuids = [str(u) for u in np.load(args.reference)["uuids"]][:args.limit or None]
    probe = AXLDataset(d["cache_dir"], args.split, augment=False, appendages=True)
    index_of = {str(u): k for k, u in enumerate(probe.uuids)}
    heads = {u: head_joint_mask(probe, index_of[u]) for u in uuids}
    ds = HeadCodeDataset(d["cache_dir"], args.targets_dir or d["targets_dir"], args.split, uuids=set(uuids),
                         num_cloud=d.get("num_cloud", 2048), local_points=d.get("local_points", 64), heads=heads)

    per_seed = [[[] for _ in PARTS] for _ in range(args.seeds)]
    targets = [[] for _ in PARTS]
    for n, (u, _) in enumerate(ds.items):
        item = ds.item(n, np.random.default_rng(0))
        dev = lambda x: x[None].to(_device)
        joints, parents = dev(item["joints"]), dev(item["parents"])
        presence, mask = torch.ones(joints.shape[:2], device=_device), torch.ones(joints.shape[:2], dtype=torch.bool, device=_device)
        z, local = flow.encode(dev(item["points"])), flow.encode_local(dev(item["local"]), dev(item["local_count"]))
        index, head = item["index"].numpy(), item["head"].numpy()
        target = ds.targets[u]
        for s in range(args.seeds):
            generated = flow.sample(joints, parents, presence, mask, z, seed=s, local=local)
            for k, e in enumerate(normalised_error(flow, generated, target, index, head)):
                per_seed[s][k].append(e)
        for k, (part, name) in enumerate(zip(PARTS, ("code", "position", "latent"))):
            t = np.asarray(target[part], np.float32)[index[head]]
            targets[k].append((t - getattr(flow, f"{name}_mean").cpu().numpy()) / getattr(flow, f"{name}_std").cpu().numpy())
        print(f"{n + 1}/{len(ds.items)} {u[:8]} {int(head.sum())} head joints", flush=True)

    results = {"creatures": len(ds.items), "seeds": args.seeds, "parts": {}}
    for k, part in enumerate(PARTS):
        r = spread([np.concatenate(per_seed[s][k]) for s in range(args.seeds)])
        r["target_spread"] = float(np.sqrt((np.concatenate(targets[k]) ** 2).mean()))
        results["parts"][part] = r
        print(f"{part:10s} to target {r['to_target']:.3f} | between seeds {r['between']:.3f} | "
              f"mean to target {r['mean_to_target']:.3f} | target spread {r['target_spread']:.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

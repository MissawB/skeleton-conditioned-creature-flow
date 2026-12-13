"""
How far does the fields encoder alone go on the head (reports/État de l'art têtes nettes.md, §21-§22)? The code targets
are the encoder's codes of a creature's surface points, then refined by Adam against its occupancy (refine_codes). Here,
for creatures of a reference (scripts/head_reference.py), the encoder's codes are rebuilt with the same seed as the
targets (so the anchors sit at the same places), not refined, and decoded under these sources:
- "cible": the stored targets; "encodeur": the encoder's codes on every joint;
- "tête_encodeur": the targets, with the head joints (as scripts/eval_head_flow.py replaces them) taken from the encoder;
- "lat_encodeur": the targets, with only the head joints' anchor latents taken from the encoder.
Clouds go to <out>.npz for scripts/head_code_flow.py (--sources). CPU, reduced resolution. --sources decodes only some
of them (a creature without a head then gets no cloud from the head sources unless "cible" is decoded too).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from scripts.eval_code_flow import _device, surface_of
from scripts.train_fields import build_model

SOURCES = ("cible", "encodeur", "tête_encodeur", "lat_encodeur")


def mixed_codes(target: tuple, encoded: tuple, rows: np.ndarray, parts: tuple) -> tuple:
    """(codes, (positions, latents)) (1,J,...): the target, with the joints rows taking the encoder's named parts."""
    out = {"codes": target[0].clone(), "positions": target[1][0].clone(), "latents": target[1][1].clone()}
    source = {"codes": encoded[0], "positions": encoded[1][0], "latents": encoded[1][1]}
    r = torch.as_tensor(rows, dtype=torch.long)
    for p in parts:
        out[p][0, r] = source[p][0, r].to(out[p].dtype)
    return out["codes"], (out["positions"], out["latents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="the head generator's config (data paths)")
    parser.add_argument("--fields-config", required=True)
    parser.add_argument("--fields-checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--targets-dir", default=None)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sources", default=",".join(SOURCES), help="sources to decode")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from data.axl.code_dataset import head_joint_mask
    from data.axl.code_targets import ENCODER_ARGS, fill_empty_anchors
    from data.axl.dataset import AXLDataset
    from data.axl.fields_dataset import FieldDataset, collate_fields
    from data.axl.head_code_dataset import HeadCodeDataset
    with open(args.config, encoding="utf-8") as f:
        d = yaml.safe_load(f)["data"]
    with open(args.fields_config, encoding="utf-8") as f:
        fields_cfg = yaml.safe_load(f)
    ae = build_model(fields_cfg).to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])
    uuids = [str(u) for u in np.load(args.reference)["uuids"]][:args.limit or None]
    probe = AXLDataset(d["cache_dir"], args.split, augment=False, appendages=True)
    index_of = {str(u): k for k, u in enumerate(probe.uuids)}
    heads = {u: head_joint_mask(probe, index_of[u]) for u in uuids}
    ds = HeadCodeDataset(d["cache_dir"], args.targets_dir or d["targets_dir"], args.split, uuids=set(uuids),
                         num_cloud=d.get("num_cloud", 2048), local_points=d.get("local_points", 64), heads=heads)
    position = {u: n for n, (u, _) in enumerate(ds.items)}
    fd = fields_cfg["data"]
    fields = FieldDataset(fd["fields_dir"], fd["cache_dir"], args.split, num_surface=fd["num_surface"], oversample=1.0)
    field_of = {fields.uuid(n): n for n in range(len(fields))}

    wanted = [s for s in args.sources.split(",") if s]
    assert set(wanted) <= set(SOURCES), f"unknown sources: {set(wanted) - set(SOURCES)}"

    def decode(name: str, codes: tuple):
        """the cloud of codes, saved as that source's cloud of the current creature n, if that source is wanted."""
        if name in wanted:
            clouds[f"{name}_{n}"] = surface_of(ae, codes, rig, args.resolution)

    clouds, checks = {}, {}
    for n, u in enumerate(uuids):
        raw = ds.axl.deformed(index_of[u], np.random.default_rng(n), augment=False)
        rig = {"joints": torch.from_numpy(raw["joints"].astype(np.float32))[None],
               "parents": torch.from_numpy(raw["parents"].astype(np.int64))[None]}
        t = ds.targets[u]
        tensor = lambda x: torch.from_numpy(np.array(x, np.float32))[None].to(_device)
        target = (tensor(t["codes"]), (tensor(t["positions"]), tensor(t["latents"])))
        # the encoder's codes, drawn as scripts/build_code_targets.py drew them (data/axl/code_targets.py, _creature)
        m = field_of[u]
        s, k, _ = fields.items[m]
        np.random.seed(int(Path(fields.shards[s]["path"]).name[2:6]) * 100000 + k)
        batch = collate_fields([fields[m]])
        with torch.no_grad():
            codes = ae.encode(*[batch[key].to(_device) for key in ENCODER_ARGS])
        filled = fill_empty_anchors(codes[1][0][0], codes[1][1][0])
        encoded = (codes[0], (filled[0][None], filled[1][None]))
        assert torch.allclose(batch["joints"][0], rig["joints"][0], atol=1e-5), "the fields rig is not the measured one"
        decode("cible", target)
        if u not in position:
            for name in wanted:
                if "cible" in wanted:
                    clouds[f"{name}_{n}"] = clouds[f"cible_{n}"]
            print(f"{n + 1}/{len(uuids)} {u[:8]} no head: targets kept", flush=True)
            continue
        item = ds.item(position[u], np.random.default_rng(0))
        rows = item["index"].numpy()[item["head"].numpy()]
        drift = float((encoded[1][0][0, rows] - target[1][0][0, rows]).abs().max())
        checks[u] = {"anchor_drift": drift, "latent_gap": float((encoded[1][1][0, rows] - target[1][1][0, rows]).pow(2).mean().sqrt())}
        decode("encodeur", encoded)
        decode("tête_encodeur", mixed_codes(target, encoded, rows, ("codes", "positions", "latents")))
        decode("lat_encodeur", mixed_codes(target, encoded, rows, ("latents",)))
        print(f"{n + 1}/{len(uuids)} {u[:8]} anchors moved {drift:.4f}, latent gap {checks[u]['latent_gap']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(f"{args.out}.npz", uuids=np.array(uuids), **{k: v for k, v in clouds.items() if v is not None})
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "creatures": len(uuids), "resolution": args.resolution, "sources": wanted,
                   "checks": checks}, f, indent=1, ensure_ascii=False)
    print("sources: " + ",".join(wanted), flush=True)


if __name__ == "__main__":
    main()

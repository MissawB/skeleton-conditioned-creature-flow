"""Evaluates the face pass on Articulation-XL test creatures (head gap against axl_v4, skeleton sensitivity, time) and draws a head plate."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from data.axl.dataset import AXLDataset, collate_skeletons, sampling_weights
from data.axl.head import HEAD_RADIUS, HeadDataset, named_head
from pipeline.face_pass import blend_head, generate_head, head_gap, head_skeleton_sensitivity
from models.head_flow import HeadFlowMatching
from scripts.evaluate_axl import load_flow
from scripts.train_head import build_head_flow

DENSE = 8192          # real clouds and axl_v4 generations are compared at the cache density
VIEWS = ((0, 1, 2, "face"), (2, 1, 0, "profil"))

def plate_indices(groups: np.ndarray, named: np.ndarray, seed: int = 42) -> list:
    """8 animals then 4 humanoids in a fixed random order, skipping creatures without a usable named head."""
    rng = np.random.default_rng(seed)
    out = []
    for group, count in (("animal", 8), ("humanoid", 4)):
        order = rng.permutation(np.where(groups == group)[0])
        out += [int(i) for i in order if named[i]][:count]
    return out

def creature(ds, i, heads=None):
    """Test creature i with its joint names and, when a dense head exists, the real head to compare against."""
    item = dict(ds[i], names=ds.joint_names(i))
    dense = heads._dense(i, {"params": None}) if heads is not None else None
    item["head_points"] = torch.from_numpy(dense[0]) if dense is not None else item["points"]
    return item

def body_code(fm, points):
    # Same input as the head model's training: a 2048-point cloud of the whole creature
    return fm.encode(points[::DENSE // 2048][None].to(fm.model.data_scale.device))

def body_cloud(fm, c, z, seed):
    b = collate_skeletons([c])
    args = [b[k].to(fm.model.data_scale.device) for k in ("joints", "parents", "presence", "joint_mask")]
    g = torch.Generator(device=fm.model.data_scale.device).manual_seed(seed)
    return fm.sample(*args, z=z, num_points=DENSE, generator=g)[1][0].float().cpu()

def uses_head_code(checkpoint: dict, body_checkpoint: str) -> bool:
    """
    Whether a head checkpoint learned its own code: the trial models (head_code false) carry the frozen axl_v4 encoder
    unchanged, under the same keys, so the config alone cannot tell them apart.
    """
    body = torch.load(body_checkpoint, map_location="cpu", weights_only=True)["ema_state"]
    keys = [k for k in body if k.startswith("shape_encoder.")]
    return not all(torch.equal(checkpoint["ema_state"][k], body[k]) for k in keys)

def head_code(head_fm, local):
    """Code of a real head given in the local unit frame, from at most 2048 of its points."""
    step = max(1, len(local) // 2048)
    head_fm.model.eval()     # fixed subsample: the same head always gets the same code
    with torch.no_grad():
        return head_fm.encode(local[::step][None].to(head_fm.model.data_scale.device))

def conditioning_code(head_fm, c, body_z, center):
    # A head model with its own code reads the real dense head; the trial models read the body code
    if isinstance(head_fm, HeadFlowMatching):
        return body_z
    cloud = c["head_points"]
    near = cloud[(cloud - center).norm(dim=1) < HEAD_RADIUS]
    return head_code(head_fm, (near - center) / HEAD_RADIUS)

def run(body_fm, head_fm, c, seed, head_points, center, steps=10):
    z = body_code(body_fm, c["points"])
    hz = conditioning_code(head_fm, c, z, center)
    g = torch.Generator(device=head_fm.model.data_scale.device).manual_seed(seed)
    began = time.time()
    with_z = generate_head(head_fm, c["joints"], c["parents"], c["presence"], c["names"], hz, head_points, num_steps=steps, generator=g)
    seconds = time.time() - began
    g = torch.Generator(device=head_fm.model.data_scale.device).manual_seed(seed)
    no_z = generate_head(head_fm, c["joints"], c["parents"], c["presence"], c["names"], None, head_points, num_steps=steps, generator=g)
    return z, hz, with_z, no_z, seconds

def draw_plate(rows, path):
    columns = ["réel", "axl_v4", "passe visage", "passe visage, squelette seul"]
    fig, axes = plt.subplots(len(rows), 2 * len(columns) + 1, figsize=(2 * (2 * len(columns) + 1), 2.1 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        center = row["center"]
        for c, name in enumerate(columns):
            cloud = row[name]
            near = cloud[(cloud - center).norm(dim=1) < HEAD_RADIUS]
            for v, (a, b, depth, view) in enumerate(VIEWS):
                ax = axes[r, 2 * c + v]
                ax.scatter(near[:, a], near[:, b], s=1, c=near[:, depth], cmap="viridis", linewidths=0)
                ax.set_xlim(center[a] - HEAD_RADIUS, center[a] + HEAD_RADIUS); ax.set_ylim(center[b] - HEAD_RADIUS, center[b] + HEAD_RADIUS)
                ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{row['title']} · {name} · {view}" if c == 0 and v == 0 else f"{name} · {view}", fontsize=6)
        ax = axes[r, -1]
        ax.scatter(row["assemblé"][:, 0], row["assemblé"][:, 1], s=0.3, c=row["assemblé"][:, 2], cmap="viridis", linewidths=0)
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("corps + tête assemblés", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/head_config.yaml")
    parser.add_argument("--body-config", default="configs/axl_config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num", type=int, default=200)
    parser.add_argument("--plate", default=None, help="output PNG of the fixed head plate")
    parser.add_argument("--steps", type=int, default=10, help="Euler steps of the head model (the body keeps 10)")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.body_config, encoding="utf-8") as f:
        body_cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    body_fm = load_flow(body_cfg, cfg["body_checkpoint"], device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg["model"]["head_code"] = uses_head_code(checkpoint, cfg["body_checkpoint"])
    print(f"Modèle de tête {'à code propre' if cfg['model']['head_code'] else 'lisant le code du corps'}", flush=True)
    head_fm = build_head_flow(cfg)
    head_fm.model.load_state_dict(checkpoint["ema_state"])
    head_fm.model.to(device).eval()
    head_points = cfg["data"]["head_points"]

    ds = AXLDataset(body_cfg["data"]["cache_dir"], "test", num_points=DENSE, augment=False)
    # The creatures the head model is meant for: a named head joint with enough real points around it (as in training)
    heads = HeadDataset(body_cfg["data"]["cache_dir"], "test", augment=False, dense_dir=cfg["data"].get("dense_dir"))
    usable = set(heads.uuids.tolist())
    named = np.array([u in usable for u in ds.uuids.tolist()])
    rng = np.random.default_rng(0)
    pool = np.where(named)[0]
    weights = sampling_weights(ds.groups[pool], body_cfg["data"]["animal_ratio"])
    chosen = rng.choice(pool, size=min(args.num, len(pool)), replace=False, p=weights / weights.sum())

    gaps = {"axl_v4": [], "passe visage": [], "passe visage, squelette seul": []}
    seconds, creatures = [], []
    for n, i in enumerate(chosen):
        c = creature(ds, i, heads)
        center = c["joints"][named_head(c["names"], c["parents"].numpy())].float()
        z, hz, with_z, no_z, s = run(body_fm, head_fm, c, n, head_points, center, args.steps)
        body = body_cloud(body_fm, c, z, n)
        seconds.append(s)
        for name, cloud in (("axl_v4", body), ("passe visage", with_z), ("passe visage, squelette seul", no_z)):
            gaps[name].append(head_gap(cloud, c["head_points"], center))
        creatures.append((c, hz))
    results = {name: float(np.nanmedian(v)) for name, v in gaps.items()}
    for name, value in results.items():
        print(f"écart médian dans la tête, {name} : {value:.4f}", flush=True)

    pairs = rng.choice(len(creatures), size=(20, 2), replace=False) if len(creatures) >= 40 else [(0, 1)]
    sens = [head_skeleton_sensitivity(head_fm, creatures[a][0], creatures[b][0], creatures[b][1], head_points) for a, b in pairs]
    results["skeleton_sensitivity"] = float(np.median(sens))
    results["seconds_per_head"] = float(np.median(seconds))
    print(f"Sensibilité au squelette local (z fixé) : médiane {results['skeleton_sensitivity']:.2f} | "
          f"{results['seconds_per_head'] * 1000:.0f} ms par tête ({head_points} points)", flush=True)

    if args.plate:
        rows = []
        for r, i in enumerate(plate_indices(ds.groups, named)):
            c = creature(ds, i, heads)
            center = c["joints"][named_head(c["names"], c["parents"].numpy())].float()
            z, _, with_z, no_z, _ = run(body_fm, head_fm, c, 7, head_points, center, args.steps)
            body = body_cloud(body_fm, c, z, 7)
            rows.append({"title": f"{ds.groups[i]} {ds.uuids[i][:8]}", "center": center, "réel": c["head_points"], "axl_v4": body,
                         "passe visage": with_z, "passe visage, squelette seul": no_z,
                         "assemblé": blend_head(body, with_z, center, generator=torch.Generator().manual_seed(r))})
        draw_plate(rows, args.plate)
        print(f"Planche : {args.plate}")
    print(json.dumps(results))

if __name__ == "__main__":
    main()

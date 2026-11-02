"""
Measures how a part fades with its presence (the hinge of chimera blending, never measured alone): on each creature of the
haze evaluation set, one part (the subtree owning the most points, at most a third of the joints, as in training) goes from
presence 1 to 0. The generated cloud, with the creature's own code and the same noise at every level, is compared with the
real cloud shrunk the same way (data/axl/augment.py): debris beyond the expected surface, the part's share of the points,
residue where the part used to be, and the jump between successive levels.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

LEVELS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0)
PLATE_LEVELS = (1.0, 0.6, 0.2, 0.1, 0.0)
RESIDUE = 0.03      # a generated point this far from the expected surface but this close to the rest-pose part is residue
_device = "cuda" if torch.cuda.is_available() else "cpu"

def subtree(parents: np.ndarray, root: int) -> np.ndarray:
    nodes = [root]
    for j in nodes:
        nodes.extend(np.where(parents == j)[0].tolist())
    return np.array(sorted(nodes))

def choose_part(parents: np.ndarray, owners: np.ndarray, max_frac: float = 1 / 3) -> int:
    """Root of the subtree owning the most points among those training can fade (not the root, at most max_frac joints)."""
    counts = np.bincount(owners, minlength=len(parents))
    best, best_count = -1, -1
    for root in np.where(parents >= 0)[0]:
        nodes = subtree(parents, root)
        if len(nodes) <= max_frac * len(parents) and counts[nodes].sum() > best_count:
            best, best_count = int(root), int(counts[nodes].sum())
    return best

def fade_params(num_joints: int, nodes: np.ndarray, level: float):
    from data.axl.augment import DeformParams
    params = DeformParams.identity(num_joints)
    params.presence[nodes] = level
    return params

def part_mask(points, owners, joints, parents, nodes) -> np.ndarray:
    """Points that fade with the part: those it owns, and those of its parent's bone nearest to it (augment's rule)."""
    from data.axl.augment import _children, _fade_anchors, _point_fade
    presence = np.ones(len(parents), np.float32)
    presence[nodes] = 0.5
    _, base = _point_fade(np.asarray(points, np.float64), owners, np.asarray(joints, np.float64), parents, presence,
                          _fade_anchors(parents, presence), _children(parents))
    return base >= 0

def _nn(a: torch.Tensor, b: torch.Tensor):
    d, i = torch.cdist(a[None].float().to(_device), b[None].float().to(_device))[0].min(dim=1)
    return d.cpu(), i.cpu()

def residue_mask(gen: torch.Tensor, expected: torch.Tensor, rest: torch.Tensor, rest_part: torch.Tensor) -> torch.Tensor:
    """
    Generated points off the expected surface whose nearest rest-pose point belongs to the part: what is left where the part
    used to be, its volume included (a hollow box head filled with points is residue too).
    """
    off = _nn(gen, expected)[0] > RESIDUE
    return off & rest_part[_nn(gen, rest)[1]]

def level_stats(gen: torch.Tensor, expected: torch.Tensor, expected_part: torch.Tensor, rest: torch.Tensor,
                rest_part: torch.Tensor, previous=None) -> dict:
    """
    out>: generated points beyond the expected (shrunk) surface. part_gen: share of generated points whose nearest expected
    point belongs to the part, against part_exp in the expected cloud. residue: see residue_mask. step: Chamfer distance to
    the previous level's cloud (same noise), a jump means a switch.
    """
    d, nearest = _nn(gen, expected)
    stats = {"out>0.02": (d > 0.02).float().mean().item(), "out>0.05": (d > 0.05).float().mean().item(),
             "part_gen": expected_part[nearest].float().mean().item(), "part_exp": expected_part.float().mean().item(),
             "residue": residue_mask(gen, expected, rest, rest_part).float().mean().item(), "step": float("nan")}
    if previous is not None:
        stats["step"] = (_nn(gen, previous)[0].mean() + _nn(previous, gen)[0].mean()).item()
    return stats

def summarize(rows: list) -> dict:
    """Per level: medians of the per-creature shares, and the pooled ratio of the part's generated to expected share."""
    out = {}
    for level in sorted({r["level"] for r in rows}, reverse=True):
        at = [r for r in rows if r["level"] == level]
        out[level] = {k: float(np.nanmedian([r[k] for r in at])) for k in ("out>0.02", "out>0.05", "residue", "step")}
        exp = sum(r["part_exp"] for r in at)
        out[level]["part_ratio"] = sum(r["part_gen"] for r in at) / exp if exp > 0 else float("nan")
    return out

def _view(ax, x, colors, title):
    ax.scatter(x[:, 2], x[:, 1], s=0.3, c=colors, linewidths=0)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/appendage_config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt")
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--num", type=int, default=60, help="first creatures of the haze evaluation set")
    parser.add_argument("--plate-rows", type=int, default=6)
    parser.add_argument("--code", choices=("full", "faded", "none"), default="full",
                        help="full: the whole creature's code (what a chimera parent gives); faded: read on the shrunk cloud, "
                             "as in training; none: skeleton alone")
    parser.add_argument("--out", default="docs/axl/presence")
    args = parser.parse_args()
    import time
    import yaml
    from data.axl.augment import resample
    from data.axl.dataset import collate_skeletons
    from scripts.evaluate_axl import load_flow
    from scripts.measure_haze import DENSE, NUM_CREATURES, select_creatures
    from data.axl.dataset import AXLDataset
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(0)
    fm = load_flow(cfg, args.checkpoint, _device)
    ds = AXLDataset(cfg["data"]["cache_dir"], "test", num_points=DENSE, augment=False,
                    appendages=cfg["data"].get("appendages", False), oversample=cfg["data"].get("oversample", 1.0))
    creatures = select_creatures(ds, NUM_CREATURES, 0)[:args.num]
    rows, plate, start = [], [], time.time()
    for n, i in enumerate(creatures):
        i = int(i)
        rest = ds.deformed(i, np.random.default_rng(n), augment=False)
        owners, parents = ds.owners(i), rest["parents"]
        root = choose_part(parents, owners)
        nodes = subtree(parents, root)
        in_part = part_mask(rest["points"], owners, rest["joints"], parents, nodes)
        rest_points, rest_part = torch.from_numpy(rest["points"]), torch.from_numpy(in_part)
        z_full = fm.encode(ds.encoder_cloud(i, 2048, np.random.default_rng(n))[None].to(_device))
        previous, gens = None, {}
        for level in LEVELS:
            raw = ds.deformed(i, np.random.default_rng(n), params=fade_params(len(parents), nodes, level))
            rng = np.random.default_rng(1000 + n)
            # Indices of the expected draw, to know which expected points belong to the part (resample's own rule)
            keep = raw["keep"] if raw["keep"].any() else np.ones(len(raw["keep"]), bool)
            chosen = np.arange(len(keep))[keep]
            weights = raw["area"][keep].astype(np.float64)
            p = weights / weights.sum() if weights.sum() > 0 else None
            chosen = rng.choice(chosen, size=args.points, p=p)
            expected = torch.from_numpy(raw["points"][chosen])
            if args.code == "full":
                z = z_full
            elif args.code == "faded":
                # The code cloud of encoder_cloud, drawn on the shrunk creature
                cloud = resample(raw["points"], ds._area(raw), raw["keep"] if raw["keep"].any() else np.ones(len(keep), bool),
                                 2048, np.random.default_rng(n))
                z = fm.encode(torch.from_numpy(np.ascontiguousarray(cloud, dtype=np.float32))[None].to(_device))
            else:
                z = None
            item = {"joints": torch.from_numpy(raw["joints"]), "parents": torch.from_numpy(parents),
                    "presence": torch.from_numpy(raw["presence"]), "points": torch.zeros(1, 3),
                    "group": torch.tensor(0), "uuid": str(ds.uuids[i])}
            b = collate_skeletons([item])
            g = torch.Generator(device=_device).manual_seed(n)
            gen = fm.sample(*(b[k].to(_device) for k in ("joints", "parents", "presence", "joint_mask")), z=z,
                            num_points=args.points, generator=g)[1][0].float().cpu()
            stats = level_stats(gen, expected, torch.from_numpy(in_part[chosen]), rest_points, rest_part, previous)
            rows.append({"index": i, "uuid": str(ds.uuids[i]), "group": str(ds.groups[i]), "root": root,
                         "part_joints": int(len(nodes)), "joints": int(len(parents)),
                         "appendage_part": bool((nodes >= ds_original_joints(ds, i)).any()),
                         "level": level, **stats})
            previous = gen
            if n < args.plate_rows and level in PLATE_LEVELS:
                d, nearest = _nn(gen, expected)
                label = np.where(in_part[chosen][nearest.numpy()], 1, 0)
                label[residue_mask(gen, expected, rest_points, rest_part).numpy()] = 2
                gens[level] = (gen.numpy(), label)
        if n < args.plate_rows:
            plate.append((i, rest["points"][::4], in_part[::4], gens))
        print(f"{n + 1}/{len(creatures)} {ds.groups[i]} {str(ds.uuids[i])[:8]}: part of {len(nodes)}/{len(parents)} joints, "
              f"{in_part.mean():.0%} of points, {time.time() - start:.0f} s", flush=True)

    summary = summarize(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "points": args.points, "code": args.code, "summary": summary, "rows": rows}, f, indent=1)
    print("presence  out>0.02  out>0.05  part gen/exp  residue  step")
    for level, s in summary.items():
        print(f"{level:8.1f}  {s['out>0.02']:8.3f}  {s['out>0.05']:8.3f}  {s['part_ratio']:12.2f}  {s['residue']:7.3f}  "
              f"{s['step']:.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = np.array([[0.6, 0.6, 0.6], [0.85, 0.2, 0.2], [1.0, 0.6, 0.0]])
    fig, axes = plt.subplots(len(plate), 1 + len(PLATE_LEVELS), figsize=(2.2 * (1 + len(PLATE_LEVELS)), 2.2 * len(plate)),
                             squeeze=False)
    for r, (i, real, part, gens) in enumerate(plate):
        _view(axes[r, 0], real, palette[part.astype(int)], f"{ds.groups[i]} {str(ds.uuids[i])[:8]} · réel")
        for c, level in enumerate(PLATE_LEVELS):
            x, label = gens[level]
            _view(axes[r, 1 + c], x, palette[label], f"présence {level:.1f}")
    fig.tight_layout(); fig.savefig(f"{args.out}.png", dpi=90); plt.close(fig)
    print(f"{args.out}.json, {args.out}.png")

def ds_original_joints(ds, i: int) -> int:
    """Joints of the original rig, before the appendage bones of the annex."""
    s, k = ds._index[i]
    return int(ds._meta[s]["joint_offsets"][k + 1] - ds._meta[s]["joint_offsets"][k])

if __name__ == "__main__":
    main()

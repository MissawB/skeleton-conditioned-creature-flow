"""
Plates of the body model that keeps the parts: parents (real against generated) and mixing (shape codes of two very
different creatures blended at 90 / 50 / 10 %, on the dominant parent's skeleton). Mixing skeletons is chimera work.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

DOSES = (0.9, 0.5, 0.1)
PART_WORDS = ("horn", "ear", "antenna", "wing")

def chamfer(a: torch.Tensor, b: torch.Tensor) -> float:
    d = torch.cdist(a[None].float(), b[None].float())[0]
    return (d.min(dim=1).values.mean() + d.min(dim=0).values.mean()).item()

def distinct_pairs(clouds: list, num_pairs: int = 6) -> list:
    """Disjoint pairs, greedily taken by decreasing Chamfer distance between the real clouds."""
    n = len(clouds)
    scored = sorted(((chamfer(clouds[i], clouds[j]), i, j) for i in range(n) for j in range(i + 1, n)), reverse=True)
    used, pairs = set(), []
    for _, i, j in scored:
        if i not in used and j not in used:
            pairs.append((i, j))
            used |= {i, j}
            if len(pairs) == num_pairs:
                break
    return pairs

def mix_codes(z_a: torch.Tensor, z_b: torch.Tensor, dose_a: float) -> torch.Tensor:
    """Token by token (or code) linear blend: the simplest mixing rule the representation allows."""
    return dose_a * z_a + (1 - dose_a) * z_b

def dominant_parent(dose_a: float) -> str:
    return "a" if dose_a >= 0.5 else "b"

def parent_indices(ds, evaluation) -> list:
    """The first 6 evaluation creatures, plus the first one with a horn, ear, antenna or wing joint not already there."""
    chosen = [int(i) for i in evaluation[:6]]
    for i in evaluation[6:]:
        if any(w in name.lower() for name in ds.joint_names(int(i)) for w in PART_WORDS):
            chosen.append(int(i))
            break
    return chosen

def _view(ax, x, title, front=False):
    a, b = (0, 1) if front else (2, 1)
    ax.scatter(x[:, a], x[:, b], s=0.3, c=x[:, 2 if front else 0], cmap="viridis", linewidths=0)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/parts_config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--points", type=int, default=8192)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml
    from data.axl.dataset import AXLDataset, collate_skeletons
    from scripts.evaluate_axl import load_flow
    from scripts.measure_haze import DENSE, NUM_CREATURES, select_creatures
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(args.config, encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(0)
    fm = load_flow(cfg, args.checkpoint, device)
    ds = AXLDataset(cfg["data"]["cache_dir"], "test", num_points=DENSE, augment=False,
                    appendages=cfg["data"].get("appendages", False), oversample=cfg["data"].get("oversample", 1.0))
    evaluation = select_creatures(ds, NUM_CREATURES, 0)
    items = {}
    for n, i in enumerate(evaluation):
        np.random.seed(n)     # the same real clouds as measure_haze
        items[int(i)] = ds[int(i)]
    # Same code clouds as measure_haze: with appendage bones, drawn with the training oversampling
    clouds = {i: ds.encoder_cloud(i, 2048, np.random.default_rng(n)) if ds._annex_file is not None else it["points"][::4]
              for n, (i, it) in enumerate(items.items())}
    codes = {i: fm.encode(c[None].to(device)) for i, c in clouds.items()}

    def generate(i, z, seed):
        b = collate_skeletons([items[i]])
        g = torch.Generator(device=device).manual_seed(seed)
        return fm.sample(*(b[k].to(device) for k in ("joints", "parents", "presence", "joint_mask")), z=z,
                         num_points=args.points, generator=g)[1][0].float().cpu().numpy()

    rows = parent_indices(ds, evaluation)
    fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)), squeeze=False)
    for r, i in enumerate(rows):
        real, gen = items[i]["points"].numpy(), generate(i, codes[i], r)
        for c, (x, name, front) in enumerate(((real, "réel", False), (gen, "généré", False), (real, "réel, face", True),
                                              (gen, "généré, face", True))):
            _view(axes[r, c], x, f"{ds.groups[i]} {ds.uuids[i][:8]} · {name}" if c == 0 else name, front)
    fig.tight_layout(); fig.savefig(f"{args.out_prefix}_parents.png", dpi=90); plt.close(fig)

    pairs = distinct_pairs([items[int(i)]["points"][::4].to(device) for i in evaluation])
    fig, axes = plt.subplots(len(pairs), 2 + len(DOSES), figsize=(2.3 * (2 + len(DOSES)), 2.3 * len(pairs)), squeeze=False)
    for r, (pa, pb) in enumerate(pairs):
        a, b = int(evaluation[pa]), int(evaluation[pb])
        _view(axes[r, 0], items[a]["points"].numpy(), f"A {ds.groups[a]} {ds.uuids[a][:8]}")
        for c, dose in enumerate(DOSES):
            skeleton = a if dominant_parent(dose) == "a" else b
            _view(axes[r, 1 + c], generate(skeleton, mix_codes(codes[a], codes[b], dose), 100 + r),
                  f"{int(dose * 100)} % A (squelette {dominant_parent(dose).upper()})")
        _view(axes[r, -1], items[b]["points"].numpy(), f"B {ds.groups[b]} {ds.uuids[b][:8]}")
    fig.tight_layout(); fig.savefig(f"{args.out_prefix}_mix.png", dpi=90); plt.close(fig)
    print(f"Planches : {args.out_prefix}_parents.png, {args.out_prefix}_mix.png")

if __name__ == "__main__":
    main()

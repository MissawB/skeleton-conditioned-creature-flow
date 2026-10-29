"""
Measures the haze around generated surfaces (protocol of the 2026-10-27 exploration): generate writes axl_v4 clouds of a
fixed creature set to an .npz, score reads them back and reports generated->real (precision) and real->generated (coverage).
"""
import argparse
import json
import os
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

NUM_CREATURES, DENSE = 60, 8192
_device = "cuda" if torch.cuda.is_available() else "cpu"

def nn_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from each point of a to its nearest point of b."""
    return torch.cdist(a[None].float().to(_device), b[None].float().to(_device))[0].min(dim=1).values.cpu()

def haze_stats(gen: torch.Tensor, real: torch.Tensor) -> dict:
    p, c = nn_dist(gen, real), nn_dist(real, gen)
    return {"prec_med": p.median().item(), "prec_p90": p.quantile(0.9).item(), "out>0.02": (p > 0.02).float().mean().item(),
            "out>0.05": (p > 0.05).float().mean().item(), "cov_med": c.median().item(), "cov_p90": c.quantile(0.9).item()}

def perfect_stats(real: torch.Tensor) -> dict:
    """Two independent draws of the same real surface: what a perfect generator would score."""
    return haze_stats(real[::2], real[1::2])

def select_creatures(ds, num: int, seed: int, exclude: Sequence[int] = ()) -> np.ndarray:
    """Weighted 70/30 draw without replacement; seed 0 with nothing excluded is the exploration's draw."""
    from data.axl.dataset import sampling_weights
    pool = np.setdiff1d(np.arange(len(ds)), np.asarray(exclude, dtype=np.int64))
    w = sampling_weights(np.asarray(ds.groups)[pool], 0.7)
    return np.random.default_rng(seed).choice(pool, num, replace=False, p=w / w.sum())

def median_stats(rows: list) -> dict:
    # nanmedian: a creature with no point far from its skeleton has no lost_far
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in rows[0]}

def pooled_lost(rows: list) -> dict:
    """Lost shares over all real points put together (every creature has the same number of real points), as in the
    2026-10-27 parts recon that the targets come from."""
    far = np.array([r["far_share"] for r in rows])
    lost_far = np.nan_to_num(np.array([r["lost_far"] for r in rows]))
    return {"lost": float(np.mean([r["lost"] for r in rows])),
            "lost_far": float((lost_far * far).sum() / far.sum()) if far.sum() > 0 else float("nan")}

def _generate(fm, ds, i: int, n: int, num_points: int, other=None, keep_joints=None):
    """
    Real dense cloud of creature i and the axl_v4 cloud for its skeleton; with other, z is the mean of both codes. keep_joints
    keeps only the first joints: the annex appends the appendage bones after the original rig.
    """
    from data.axl.dataset import collate_skeletons
    np.random.seed(n)
    item = ds[int(i)]
    real = item["points"]

    def code(index, cloud):
        # A model trained on rigs with appendage bones read its code from clouds drawn with the same oversampling
        if getattr(ds, "_annex_file", None) is not None:
            cloud = ds.encoder_cloud(int(index), 2048, np.random.default_rng(n))
        else:
            cloud = cloud[::4]
        return fm.encode(cloud[None].to(_device))
    z = code(i, real)
    if other is not None:
        np.random.seed(n)
        z = 0.5 * (z + code(other, ds[int(other)]["points"]))
    if keep_joints is not None:
        item = {**item, **{k: item[k][:keep_joints] for k in ("joints", "parents", "presence")}}
    b = collate_skeletons([item])
    args = [b[k].to(_device) for k in ("joints", "parents", "presence", "joint_mask")]
    g = torch.Generator(device=_device).manual_seed(n)
    gen = fm.sample(*args, z=z, num_points=num_points, generator=g)[1][0].float().cpu()
    return real, gen

def generate(args):
    import yaml
    from data.axl.dataset import AXLDataset
    from scripts.evaluate_axl import load_flow
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(0)
    fm = load_flow(cfg, args.checkpoint, _device)
    ds = AXLDataset(cfg["data"]["cache_dir"], "test", num_points=DENSE, augment=False,
                    appendages=cfg["data"].get("appendages", False), oversample=cfg["data"].get("oversample", 1.0))
    evaluation = select_creatures(ds, NUM_CREATURES, 0)
    if args.set == "eval":
        jobs = [(i, None) for i in evaluation]
    elif args.set == "val":
        jobs = [(i, None) for i in select_creatures(ds, NUM_CREATURES, 1, exclude=evaluation)]
    else:
        pairs = np.random.default_rng(2).choice(len(evaluation), size=(20, 2), replace=False)
        jobs = [(evaluation[a], evaluation[b]) for a, b in pairs]
    def original_joints(i):
        # Number of joints of the original rig, before the appendage bones of the annex
        s, k = ds._index[int(i)]
        return int(ds._meta[s]["joint_offsets"][k + 1] - ds._meta[s]["joint_offsets"][k])
    reals, gens = [], []
    for n, (i, other) in enumerate(jobs):
        keep = original_joints(i) if args.skeleton == "original" else None
        real, gen = _generate(fm, ds, i, n, args.points, other, keep)
        reals.append(real.half().numpy())
        gens.append(gen.half().numpy())
    indices = np.array([i for i, _ in jobs])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, real=np.stack(reals), gen=np.stack(gens), indices=indices,
             others=np.array([-1 if o is None else o for _, o in jobs]), groups=ds.groups[indices], uuids=ds.uuids[indices])
    print(f"{len(jobs)} creatures -> {args.out}")

def draw_plate(columns: dict, groups, path: str, rows: int = 6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(columns)
    rows = min(rows, len(groups))
    fig, axes = plt.subplots(rows, len(names), figsize=(3 * len(names), 3 * rows), squeeze=False)
    for r in range(rows):
        for c, name in enumerate(names):
            x = columns[name][r]
            ax = axes[r, c]
            ax.scatter(x[:, 2], x[:, 1], s=0.3, c=x[:, 0], cmap="viridis", linewidths=0)
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{groups[r]} · {name}" if c == 0 else name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)

def _skeletons(indices, axl_config: str) -> list:
    """Rest-pose (joints, parents) of the test creatures behind a generated set (same frame as its real clouds)."""
    import yaml
    from data.axl.dataset import AXLDataset
    with open(axl_config, encoding="utf-8") as f:
        ds = AXLDataset(yaml.safe_load(f)["data"]["cache_dir"], "test", num_points=DENSE, augment=False)
    out = []
    for i in indices:
        s, k = ds._index[int(i)]
        meta = ds._meta[s]
        j0, j1 = meta["joint_offsets"][k], meta["joint_offsets"][k + 1]
        out.append((torch.from_numpy(meta["joints"][j0:j1].astype(np.float32)), torch.from_numpy(meta["parents"][j0:j1].astype(np.int64))))
    return out

def score(args):
    data = np.load(args.generated)
    real, gen, groups = torch.from_numpy(data["real"]).float(), torch.from_numpy(data["gen"]).float(), data["groups"]
    rows = [haze_stats(g, r) for g, r in zip(gen, real)]
    results = {"raw": median_stats(rows), "perfect": median_stats([perfect_stats(r) for r in real])}
    columns = {"réel": real.numpy(), "brut": gen.numpy()}
    if getattr(args, "cleaner", None):
        import time
        import yaml
        from scripts.train_cleaner import load_cleaner
        with open(args.config, encoding="utf-8") as f:
            cleaner = load_cleaner(yaml.safe_load(f), args.cleaner, _device)
        cleaned, seconds = [], []
        for g in gen:
            if _device == "cuda":
                torch.cuda.synchronize()
            began = time.time()
            out = cleaner.clean(g[None].to(_device), passes=args.passes)
            if _device == "cuda":
                torch.cuda.synchronize()
            seconds.append(time.time() - began)
            cleaned.append(out[0].cpu())
        cleaned_rows = [haze_stats(c, r) for c, r in zip(cleaned, real)]
        results["cleaned"] = median_stats(cleaned_rows)
        results["ms_per_creature"] = float(np.median(seconds) * 1000)
        columns["nettoyé"] = torch.stack(cleaned).numpy()
        rows = cleaned_rows
    for name, part in results.items():
        if isinstance(part, dict):
            print(f"{name:8s}", " | ".join(f"{k} {v:.4f}" for k, v in part.items()))
    for group in ("animal", "humanoid"):
        sel = [rows[n] for n in range(len(rows)) if groups[n] == group]
        if sel:
            print(f"  {group} ({len(sel)}) {'cleaned' if 'cleaned' in results else 'raw'} out>0.05 "
                  f"{median_stats(sel)['out>0.05']:.4f}")
    # Lost parts need the creatures' skeletons: only sets written by generate carry their test indices
    if "indices" in data.files:
        from pipeline.creature_eval import lost_stats
        skeletons = _skeletons(data["indices"], getattr(args, "axl_config", "configs/axl_config.yaml"))
        lost_rows = [lost_stats(g.to(_device), r, *sk) for g, r, sk in zip(gen, real, skeletons)]
        results["lost"] = median_stats(lost_rows)
        results["lost_pooled"] = pooled_lost(lost_rows)
    if "nettoyé" in columns and "lost" in results:
        results["lost_cleaned"] = median_stats([lost_stats(torch.from_numpy(c).to(_device), r, *sk)
                                                for c, r, sk in zip(columns["nettoyé"], real, skeletons)])
    for name in ("lost", "lost_pooled", "lost_cleaned"):
        if name in results:
            print(f"{name:8s}", " | ".join(f"{k} {v:.4f}" for k, v in results[name].items()))
    if args.plate:
        draw_plate(columns, groups, args.plate)
        print(f"Planche : {args.plate}")
    print(json.dumps(results))
    return results

def perturbed(args):
    """haze_stats of the real evaluation clouds hazed at a fixed level, to compare the haze model with axl_v4's haze."""
    import dataclasses
    import yaml
    from data.surfaces import PerturbConfig, perturb
    with open(args.config, encoding="utf-8") as f:
        cfg = PerturbConfig(**yaml.safe_load(f)["perturb"])
    cfg = dataclasses.replace(cfg, sigma_min=args.sigma, sigma_max=args.sigma)
    real = torch.from_numpy(np.load(args.generated)["real"]).float()
    g = torch.Generator().manual_seed(0)
    stats = median_stats([haze_stats(perturb(r[None], r.shape[0], cfg, g)[0], r) for r in real])
    print(f"sigma {args.sigma}", " | ".join(f"{k} {v:.4f}" for k, v in stats.items()))
    return stats

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--config", default="configs/axl_config.yaml")
    g.add_argument("--checkpoint", default="checkpoints/axl_v4/model_epoch_010.pt")
    g.add_argument("--set", choices=("eval", "val", "mixed"), default="eval")
    g.add_argument("--points", type=int, choices=(8192, 2048), default=8192)
    g.add_argument("--skeleton", choices=("extended", "original"), default="extended",
                   help="original drops the appendage bones of an extended-rig model's skeletons (the code still reads them)")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--generated", required=True)
    s.add_argument("--plate", default=None)
    s.add_argument("--cleaner", default=None, help="cleaner checkpoint applied to the generated clouds")
    s.add_argument("--passes", type=int, default=2)
    s.add_argument("--config", default="configs/cleaner_config.yaml")
    s.add_argument("--axl-config", default="configs/axl_config.yaml", help="where the test skeletons are read")
    p = sub.add_parser("perturbed")
    p.add_argument("--generated", default="data/cache/haze/eval_8192.npz")
    p.add_argument("--config", default="configs/cleaner_config.yaml")
    p.add_argument("--sigma", type=float, required=True)
    args = parser.parse_args()
    {"generate": generate, "score": score, "perturbed": perturbed}[args.command](args)

if __name__ == "__main__":
    main()

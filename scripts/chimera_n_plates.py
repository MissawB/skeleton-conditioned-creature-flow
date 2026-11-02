"""
Chimeras of several parents with traits drawn at random (docs/superpowers/specs/2026-11-03-chimeres-n-parents-design.md):
chosen mixes shown over several draws, recipes drawn at random from the test set, and measures (perceived share of each
parent, spread between draws, continuity, effect of the parents' order, times). Each parent's code is read on its cloud
with its parts faded to their presence in the child, and the codes are blended with the global weights.
"""
import argparse
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from data.axl.chimera_n import DOSE

_device = "cuda" if torch.cuda.is_available() else "cpu"
DRAWS = 4
NUM_RANDOM_PLATE, NUM_RANDOM_MEASURE = 8, 30


@dataclass
class Recipe:
    uuids: list
    labels: list
    weights: list
    seed: int
    dose: float = DOSE
    names: list = field(default_factory=list)

    def __str__(self):
        parts = " + ".join(f"{round(100 * w)} % {l}" for l, w in zip(self.labels, self.weights))
        return f"{parts} · graine {self.seed} · dose {self.dose:g}"


def blend_codes_n(codes: list, w) -> torch.Tensor:
    """sum_i w_i z_i brought back to the norm sum_i w_i |z_i| (a blend of codes shrinks their norm)."""
    w = np.asarray(w, np.float64) / np.sum(w)
    z = sum(float(wi) * zi for wi, zi in zip(w, codes))
    target = sum(float(wi) * zi.norm(dim=-1, keepdim=True) for wi, zi in zip(w, codes))
    norm = z.norm(dim=-1, keepdim=True)
    return torch.where(norm > 0, z * target / norm.clamp_min(1e-12), z)


def perceived_shares(gen: torch.Tensor, parent_gens: list) -> np.ndarray:
    """p_i proportional to 1 / d_i, d_i the symmetric Chamfer distance to parent i generated on its own skeleton."""
    from scripts.parts_plates import chamfer
    d = np.array([chamfer(gen, g) for g in parent_gens])
    if (d <= 0).any():
        return (d <= 0).astype(np.float64) / (d <= 0).sum()
    inv = 1 / d
    return inv / inv.sum()


def random_recipe(ds, rng) -> Recipe:
    """2, 3 or 4 distinct parents of the test set, at most one humanoid, Dirichlet(1...1) weights, a random seed."""
    n = int(rng.integers(2, 5))
    chosen, humanoids = [], 0
    while len(chosen) < n:
        i = int(rng.integers(len(ds)))
        if i in chosen or (ds.groups[i] == "humanoid" and humanoids >= 1):
            continue
        humanoids += ds.groups[i] == "humanoid"
        chosen.append(i)
    weights = rng.dirichlet(np.ones(n))
    return Recipe([str(ds.uuids[i]) for i in chosen], [f"{str(ds.uuids[i])[:8]}" for i in chosen],
                  [float(w) for w in weights], int(rng.integers(2 ** 31)))


def child_cloud(fm, ds, recipe: Recipe, num_points: int, index: dict, union=None):
    """The recipe's child: N-parent fusion, parents' faded codes blended with the global weights, noise from the seed."""
    from data.axl.chimera_n import fuse_n
    from scripts.chimera_plates import faded_cloud, generate_child, skeleton_of
    idx = [index[u] for u in recipe.uuids]
    skels = [skeleton_of(ds, i) for i in idx]
    child = fuse_n(skels, recipe.weights, seed=recipe.seed, dose=recipe.dose, union=union)
    codes = [fm.encode(torch.from_numpy(faded_cloud(ds, i, child.parent_presence[k], 2048,
                                                    np.random.default_rng(recipe.seed)))[None].to(_device))
             for k, i in enumerate(idx)]
    gen = generate_child(fm, child.joints, child.parents, child.presence, blend_codes_n(codes, recipe.weights),
                         recipe.seed, num_points)
    return gen, child


def _labels():
    from scripts.chimera_plates import COUPLES
    out = {}
    for ua, ub, la, lb in COUPLES:
        out[la], out[lb] = ua, ub
    return out


MIX_LABELS = (("chien", "oiseau", "abeille"), ("girafe", "poisson", "crocodile"),
              ("loup", "fée ailée", "éléphant", "rat"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/appendage_config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt")
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--out", default="docs/axl/chimera")
    args = parser.parse_args()
    import json
    import time
    import yaml
    from data.axl.chimera_n import union_skeleton
    from data.axl.dataset import AXLDataset
    from scripts.chimera_plates import continuity, generate_child, skeleton_of
    from scripts.evaluate_axl import load_flow
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = AXLDataset(cfg["data"]["cache_dir"], "test", num_points=args.points, augment=False,
                    appendages=cfg["data"].get("appendages", False), oversample=cfg["data"].get("oversample", 1.0))
    torch.manual_seed(0)
    fm = load_flow(cfg, args.checkpoint, _device)
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    parent_cache = {}

    def parent_gen(uuid):
        if uuid not in parent_cache:
            i = index[uuid]
            s = skeleton_of(ds, i)
            z = fm.encode(ds.encoder_cloud(i, 2048, np.random.default_rng(0))[None].to(_device))
            parent_cache[uuid] = generate_child(fm, s.joints, s.parents, np.ones(len(s.parents)), z, 0, args.points)
        return parent_cache[uuid]

    labels = _labels()
    mixes, mix_rows, largest = [], [], (0, 0.0)
    for names in MIX_LABELS:
        uuids = [labels[n] for n in names]
        start = time.perf_counter()
        union = union_skeleton([skeleton_of(ds, index[u]) for u in uuids])
        union_s = time.perf_counter() - start
        eq = [1 / len(uuids)] * len(uuids)
        parents = [parent_gen(u) for u in uuids]
        draws, shares, gen_s = [], [], []
        for seed in list(range(DRAWS)) + [0]:
            recipe = Recipe(uuids, list(names), eq, seed, DOSE if len(draws) < DRAWS else 0.0)
            start = time.perf_counter()
            gen, child = child_cloud(fm, ds, recipe, args.points, index, union)
            gen_s.append(time.perf_counter() - start)
            draws.append((gen, child, recipe))
            shares.append(perceived_shares(gen, parents))
        # Slider at seed 0: from parent 1 to parent 2 dominant, the others fixed at half of the equal share
        slider = []
        for t in np.linspace(0, 1, 11):
            w = 0.5 * np.array(eq) + 0.5 * ((1 - t) * np.eye(len(uuids))[0] + t * np.eye(len(uuids))[1])
            slider.append(child_cloud(fm, ds, Recipe(uuids, list(names), list(w), 0), args.points, index, union)[0])
        k = len(union.parents)
        if k > largest[0]:
            largest = (k, float(np.median(gen_s)))
        # Densification: parent 1 generated on the common skeleton at weight 1, against its own skeleton
        alone = child_cloud(fm, ds, Recipe(uuids, list(names), list(np.eye(len(uuids))[0]), 0, 0.0), args.points, index,
                            union)[0]
        from scripts.parts_plates import chamfer
        densify = {"gap": chamfer(alone, parents[0]), "parents_gap": chamfer(parents[0], parents[1]),
                   "draws_gap": chamfer(draws[0][0], draws[1][0])}
        mixes.append({"labels": list(names), "uuids": uuids,
                      "joints": [len(skeleton_of(ds, index[u]).parents) for u in uuids] + [k],
                      "shares": [s.tolist() for s in shares[:DRAWS]], "share_no_chance": shares[DRAWS].tolist(),
                      "share_mean": np.mean(shares[:DRAWS], 0).tolist(), "share_spread": np.std(shares[:DRAWS], 0).tolist(),
                      "continuity": continuity(slider), "union_s": union_s, "generate_s": float(np.median(gen_s)),
                      "densify": densify})
        mix_rows.append((names, parents, draws))
        m = mixes[-1]
        print(f"{' + '.join(names)}: {k} joints, shares {np.round(m['share_mean'], 2)} ± {np.round(m['share_spread'], 2)}, "
              f"max step / median {m['continuity']['max_over_median']:.1f}, generate {m['generate_s']:.2f} s", flush=True)

    # The first mix with the parents' order reversed
    names = MIX_LABELS[0][::-1]
    uuids = [labels[n] for n in names]
    # Without chance, so that only the order differs (draws of two orders have different parts, hence different eps)
    reversed_gen, reversed_child = child_cloud(fm, ds, Recipe(uuids, list(names), [1 / 3] * 3, 0, 0.0), args.points, index)
    forward = mix_rows[0][2][DRAWS][0]
    from scripts.parts_plates import chamfer
    order = {"labels": list(names), "joints": len(reversed_child.parents), "chamfer_to_forward": chamfer(reversed_gen, forward),
             "draws_gap": mixes[0]["densify"]["draws_gap"]}

    largest = (largest[0], largest[1], float("nan"))
    rng = np.random.default_rng(2026)
    randoms, random_rows = [], []
    for r in range(NUM_RANDOM_MEASURE):
        recipe = random_recipe(ds, rng)
        if _device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        gen, child = child_cloud(fm, ds, recipe, args.points, index)
        seconds = time.perf_counter() - start
        memory = torch.cuda.max_memory_allocated() / 2 ** 20 if _device == "cuda" else float("nan")
        parents = [parent_gen(u) for u in recipe.uuids]
        shares = perceived_shares(gen, parents)
        randoms.append({"recipe": str(recipe), "uuids": recipe.uuids, "weights": recipe.weights, "seed": recipe.seed,
                        "shares": shares.tolist(), "joints": len(child.parents), "seconds": seconds, "gpu_mb": memory})
        if len(child.parents) > largest[0]:
            largest = (len(child.parents), seconds, memory)
        if r < NUM_RANDOM_PLATE:
            random_rows.append((recipe, parents, gen))
    weights_all = np.concatenate([r["weights"] for r in randoms])
    shares_all = np.concatenate([r["shares"] for r in randoms])
    correlation = float(np.corrcoef(weights_all, shares_all)[0, 1])
    print(f"random recipes: weight / share correlation {correlation:.2f}; reversed order chamfer "
          f"{order['chamfer_to_forward']:.4f}; largest common skeleton {largest[0]} joints", flush=True)

    with open(f"{args.out}_n.json", "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "points": args.points, "dose": DOSE, "mixes": mixes, "reversed_order": order,
                   "random": randoms, "random_correlation": correlation,
                   "largest_skeleton": {"joints": largest[0], "child_s": largest[1], "gpu_mb": largest[2]}}, f, indent=1, ensure_ascii=False)
    draw_plates(mix_rows, random_rows, args.out)
    print(f"{args.out}_n.json, {args.out}_n.png, {args.out}_random.png")


def draw_plates(mix_rows: list, random_rows: list, out: str):
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.chimera_plates import _side_view
    width = 4 + DRAWS + 1
    fig, axes = plt.subplots(len(mix_rows), width, figsize=(2.0 * width, 2.0 * len(mix_rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, (names, parents, draws) in enumerate(mix_rows):
        for c, (name, g) in enumerate(zip(names, parents)):
            axes[r, c].axis("on")
            _side_view(axes[r, c], g.numpy(), f"{name} (vrai squelette)")
        for c, (gen, child, recipe) in enumerate(draws):
            ax = axes[r, 4 + c]
            ax.axis("on")
            title = f"tirage {recipe.seed}" if recipe.dose > 0 else "sans hasard"
            _side_view(ax, gen.numpy(), f"{title} ({len(names)} parents égaux)")
    fig.tight_layout(); fig.savefig(f"{out}_n.png", dpi=90); plt.close(fig)

    fig, axes = plt.subplots(len(random_rows), 5, figsize=(10, 2.5 * len(random_rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, (recipe, parents, gen) in enumerate(random_rows):
        for c, (label, w, g) in enumerate(zip(recipe.labels, recipe.weights, parents)):
            axes[r, c].axis("on")
            _side_view(axes[r, c], g.numpy(), f"{label} · {round(100 * w)} %")
        axes[r, 4].axis("on")
        _side_view(axes[r, 4], gen.numpy(), textwrap.fill(str(recipe), 34))
    fig.tight_layout(); fig.savefig(f"{out}_random.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()

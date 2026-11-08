"""
Trains the head scorer of data.axl.region_model on the train rigs that name their head: one softmax over the chains of
each rig, the target being the chains at or below the named head chain on a body path (picking one keeps the whole
head), or the named head chain alone (--exact). The rig is taken as the fusion takes an unnamed rig (not rerooted). Reports, on the test rigs that name their
head, the share of rigs whose picked chain is the head chain or on its body path, against the x + y rule of
data.axl.chimera.head_chain. Writes the weights to data/axl/region_model.json.

Usage: python scripts/train_region_model.py [--exact] [--yaw-copies 1] [--humanoids 4000] [--epochs 40]
       [--cache build/region_model_features.npz]
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.axl import chimera as C  # noqa: E402
from data.axl.dataset import AXLDataset  # noqa: E402
from data.axl.region_model import WEIGHTS, chain_table  # noqa: E402
from data.axl.regions import HEAD  # noqa: E402
from scripts.chimera_plates import skeleton_of  # noqa: E402


def rig_rows(skel):
    """(table, positives, related, rule pick) of one rig naming its head: the chains at or below the named head chain
    on a body path are the positives; related adds the chains above it on its path (what the evaluation accepts)."""
    chains = C.split_chains(skel.parents)
    head = C.head_chain(skel, chains)
    below = np.array([head in C.body_path(chains, k) for k in range(len(chains))])
    related = below | np.isin(np.arange(len(chains)), C.body_path(chains, head))
    rule = C.head_chain(replace(skel, region=None), chains, learned=False)
    return chain_table(skel, chains), below, related, rule


def yawed(skel, angle: float):
    """The rig turned by angle about the vertical through its root: the same creature facing elsewhere."""
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    root = skel.joints[skel.parents < 0][0]
    return replace(skel, joints=(skel.joints - root) @ turn.T + root)


def extract(split: str, humanoids: int, seed: int, yaw_copies: int = 0) -> dict:
    ds = AXLDataset("data/cache/axl", split, num_points=2048, augment=False)
    rng = np.random.default_rng(seed)
    seen, picks = set(), {"animal": [], "humanoid": []}
    for i in range(len(ds.uuids)):
        u, g = str(ds.uuids[i]), str(ds.groups[i])
        if u not in seen and g in picks:
            seen.add(u)
            picks[g].append(i)
    if humanoids >= 0 and len(picks["humanoid"]) > humanoids:
        picks["humanoid"] = sorted(rng.choice(picks["humanoid"], humanoids, replace=False).tolist())
    rows = {"x": [], "pos": [], "rel": [], "rig": [], "rule": [], "group": [], "uuid": []}
    for g, idx in picks.items():
        for i in idx:
            skel = skeleton_of(ds, i)
            if not (skel.region == HEAD).any():
                continue
            for copy in range(1 + yaw_copies):
                x, pos, rel, rule = rig_rows(skel if copy == 0 else yawed(skel, rng.uniform(0, 2 * np.pi)))
                r = len(rows["rule"])
                rows["x"].append(x); rows["pos"].append(pos); rows["rel"].append(rel)
                rows["rig"].append(np.full(len(x), r)); rows["rule"].append(rule)
                rows["group"].append(g); rows["uuid"].append(str(ds.uuids[i]))
    return {"x": np.concatenate(rows["x"]), "pos": np.concatenate(rows["pos"]), "rel": np.concatenate(rows["rel"]),
            "rig": np.concatenate(rows["rig"]), "rule": np.array(rows["rule"]), "group": np.array(rows["group"]),
            "uuid": np.array(rows["uuid"])}


def load(cache: Path, humanoids: int, yaw_copies: int = 0) -> tuple:
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        unpack = lambda p: {k[len(p):]: z[k] for k in z.files if k.startswith(p)}
        return unpack("train_"), unpack("test_")
    train, test = extract("train", humanoids, 0, yaw_copies), extract("test", -1, 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"train_{k}": v for k, v in train.items()}, **{f"test_{k}": v for k, v in test.items()})
    return train, test


class Scorer(torch.nn.Module):
    def __init__(self, features: int, hidden: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(features, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def rig_loss(score, pos, rig, num_rigs):
    """Mean over rigs of -log(sum of the softmax over the rig's chains on its positives)."""
    m = torch.full((num_rigs,), -1e9).scatter_reduce(0, rig, score, "amax", include_self=True)
    e = torch.exp(score - m[rig])
    total = torch.zeros(num_rigs).index_add(0, rig, e)
    good = torch.zeros(num_rigs).index_add(0, rig, e * pos)
    return -(torch.log(good + 1e-12) - torch.log(total)).mean()


def picks(score: np.ndarray, rig: np.ndarray, num_rigs: int) -> np.ndarray:
    """Global chain index of the best scoring chain of each rig."""
    best = np.full(num_rigs, -1)
    top = np.full(num_rigs, -np.inf)
    for k, (s, r) in enumerate(zip(score, rig)):
        if s > top[r]:
            top[r], best[r] = s, k
    return best


def accuracy(data: dict, score: np.ndarray) -> dict:
    n = len(data["rule"])
    best = picks(score, data["rig"], n)
    starts = np.searchsorted(data["rig"], np.arange(n))
    out = {}
    for g in ("animal", "humanoid"):
        sel = np.where(data["group"] == g)[0]
        model = sum(bool(data["rel"][best[r]]) for r in sel)
        rule = sum(bool(data["rel"][starts[r] + data["rule"][r]]) for r in sel)
        out[g] = (model, rule, len(sel))
    return out


def exact_head(data: dict) -> np.ndarray:
    """The named head chain alone among the positives of each rig: the shallowest of them (all hang below it)."""
    depth = data["x"][:, DEPTH]
    out = np.zeros_like(data["pos"])
    for r in range(len(data["rule"])):
        rows = np.where((data["rig"] == r) & data["pos"])[0]
        out[rows[np.argmin(depth[rows])]] = True
    return out


DEPTH = 13                 # column of chain_table holding log1p(depth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humanoids", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--cache", default="build/region_model_features.npz")
    parser.add_argument("--out", default=str(WEIGHTS))
    parser.add_argument("--yaw-copies", type=int, default=0, help="copies of each train rig turned by a random angle "
                        "about the vertical, so the scorer does not lean on the rigs facing +x")
    parser.add_argument("--exact", action="store_true", help="the named head chain alone is the target, not the chains "
                        "below it")
    args = parser.parse_args()
    torch.manual_seed(0)
    train, test = load(Path(args.cache), args.humanoids, args.yaw_copies)
    if args.exact:
        train["pos"] = exact_head(train)
    print(f"train {len(train['rule'])} rigs ({(train['group'] == 'animal').sum()} animals), test {len(test['rule'])}")
    # Hold out a tenth of the train rigs (by rig) to pick the epoch
    rng = np.random.default_rng(0)
    held = rng.random(len(train["rule"])) < 0.1
    fit = ~held[train["rig"]]
    mean, std = train["x"][fit].mean(0), train["x"][fit].std(0) + 1e-6
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)

    def subset(mask_rows):
        rigs = np.unique(train["rig"][mask_rows])
        remap = np.full(train["rig"].max() + 1, -1)
        remap[rigs] = np.arange(len(rigs))
        return (tensor((train["x"][mask_rows] - mean) / std), tensor(train["pos"][mask_rows]),
                torch.as_tensor(remap[train["rig"][mask_rows]]), len(rigs))
    xf, pf, rf, nf = subset(fit)
    xh, ph, rh, nh = subset(~fit)
    model = Scorer(train["x"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best, best_state = np.inf, None
    order = np.arange(nf)
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(order)
        for chunk in np.array_split(order, max(1, nf // 256)):
            rows = torch.as_tensor(np.isin(rf.numpy(), chunk))
            remap = torch.full((nf,), -1, dtype=torch.long)
            remap[torch.as_tensor(chunk)] = torch.arange(len(chunk))
            loss = rig_loss(model(xf[rows]), pf[rows], remap[rf[rows]], len(chunk))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            held_loss = float(rig_loss(model(xh), ph, rh, nh))
        if held_loss < best:
            best, best_state = held_loss, {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch} held-out loss {held_loss:.4f}")
    model.load_state_dict(best_state)
    with torch.no_grad():
        score = model(tensor((test["x"] - mean) / std)).numpy()
    for g, (m, r, n) in accuracy(test, score).items():
        print(f"test {g}: head found by the model {m}/{n}, by the x + y rule {r}/{n}")
    layers = [model.net[0], model.net[2], model.net[4]]
    weights = {"mean": mean.tolist(), "std": std.tolist()}
    for k, layer in enumerate(layers, start=1):
        weights[f"w{k}"] = layer.weight.detach().numpy().T.tolist()
        weights[f"b{k}"] = layer.bias.detach().numpy().tolist()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(weights, f)
    print(f"weights written to {args.out}")


if __name__ == "__main__":
    main()

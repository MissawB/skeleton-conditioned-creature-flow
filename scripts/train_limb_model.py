"""
Trains the limb region model of data.axl.limb_model on the train rigs: each rig is seen as the fusion sees an unnamed
rig (names hidden, so the head chain and the body come from the head scorer), and each limb hanging from that body is
labelled by the region its names give (data.axl.chimera.limb_region) when it is one of data.axl.limb_model.CLASSES. A
cross-entropy over the classes, the epoch picked on a tenth of the train rigs held out. Reports the accuracy per class
on the test rigs and writes the weights to data/axl/limb_model.json.

Usage: python scripts/train_limb_model.py [--humanoids 4000] [--epochs 40] [--cache build/limb_model_features.npz]
       [--decimate] [--balance 0.5]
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
from data.axl.limb_model import CLASSES, WEIGHTS, body_limbs, limb_table  # noqa: E402
from scripts.chimera_plates import skeleton_of  # noqa: E402

NAMES = {0: "head", 1: "tail", 2: "wing", 3: "front", 4: "hind"}


def rig_rows(skel):
    """(table, labels) of one rig's limbs seen with the names hidden, labels -1 where the names give no class."""
    hidden = replace(skel, region=None)
    chains = C.split_chains(hidden.parents)
    tops = body_limbs(hidden, chains)
    labels = np.array([CLASSES.index(r) if (r := C.limb_region(skel, chains, k)) in CLASSES else -1 for k in tops])
    return limb_table(hidden, chains, tops), labels


def decimated(skel):
    """The rig with only the two ends of each chain (data.axl.chimera.split_chains) kept: the same creature drawn with
    as few bones as the simplest rigs, so the model does not lean on the joint counts."""
    kids = C._children(skel.parents)
    keep = np.array([skel.parents[j] < 0 or len(kids[j]) != 1 or len(kids[skel.parents[j]]) != 1
                     for j in range(len(skel.parents))])
    index = np.cumsum(keep) - 1
    parents = []
    for j in np.where(keep)[0]:
        q = skel.parents[j]
        while q >= 0 and not keep[q]:
            q = skel.parents[q]
        parents.append(int(index[q]) if q >= 0 else -1)
    return replace(skel, joints=skel.joints[keep], parents=np.array(parents), appendage=skel.appendage[keep],
                   region=None if skel.region is None else skel.region[keep])


def extract(split: str, humanoids: int, seed: int, decimate: bool = False) -> dict:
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
    rows = {"x": [], "y": [], "rig": [], "group": []}
    r = 0
    for g, idx in picks.items():
        for i in idx:
            skel = skeleton_of(ds, i)
            if skel.region is None:
                continue
            for copy in (skel, decimated(skel)) if decimate else (skel,):
                x, y = rig_rows(copy)
                if not (y >= 0).any():
                    continue
                rows["x"].append(x); rows["y"].append(y); rows["rig"].append(np.full(len(y), r))
                rows["group"].append(np.full(len(y), g))
                r += 1
    return {k: np.concatenate(v) for k, v in rows.items()}


def load(cache: Path, humanoids: int, decimate: bool = False) -> tuple:
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        unpack = lambda p: {k[len(p):]: z[k] for k in z.files if k.startswith(p)}
        return unpack("train_"), unpack("test_")
    train, test = extract("train", humanoids, 0, decimate), extract("test", -1, 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"train_{k}": v for k, v in train.items()}, **{f"test_{k}": v for k, v in test.items()})
    return train, test


class Classifier(torch.nn.Module):
    def __init__(self, features: int, hidden: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(features, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, len(CLASSES)))

    def forward(self, x):
        return self.net(x)


def report(data: dict, logits: np.ndarray) -> None:
    pred = logits.argmax(1)
    for g in ("animal", "humanoid"):
        sel = (data["group"] == g) & (data["y"] >= 0)
        per = " ".join(f"{NAMES[c]} {int((pred[sel & (data['y'] == c)] == c).sum())}/{int((sel & (data['y'] == c)).sum())}"
                       for c in range(len(CLASSES)))
        print(f"test {g}: {int((pred[sel] == data['y'][sel]).sum())}/{int(sel.sum())} limbs | {per}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humanoids", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--cache", default="build/limb_model_features.npz")
    parser.add_argument("--out", default=str(WEIGHTS))
    parser.add_argument("--balance", type=float, default=0.0, help="weigh each class by its frequency to the power "
                        "-balance in the loss (0.5: rare classes such as wings count more)")
    parser.add_argument("--decimate", action="store_true", help="add a copy of each train rig with only the ends of its "
                        "chains kept")
    args = parser.parse_args()
    torch.manual_seed(0)
    train, test = load(Path(args.cache), args.humanoids, args.decimate)
    keep = train["y"] >= 0
    print(f"train {len(np.unique(train['rig']))} rigs, {int(keep.sum())} labelled limbs "
          f"({np.bincount(train['y'][keep], minlength=len(CLASSES)).tolist()} per class), test {int((test['y'] >= 0).sum())}")
    rng = np.random.default_rng(0)
    held_rig = rng.random(train["rig"].max() + 1) < 0.1
    fit, held = keep & ~held_rig[train["rig"]], keep & held_rig[train["rig"]]
    mean, std = train["x"][fit].mean(0), train["x"][fit].std(0) + 1e-6
    tensor = lambda a: torch.as_tensor((a - mean) / std, dtype=torch.float32)
    xf, yf = tensor(train["x"][fit]), torch.as_tensor(train["y"][fit])
    xh, yh = tensor(train["x"][held]), torch.as_tensor(train["y"][held])
    model = Classifier(train["x"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    counts = np.bincount(train["y"][fit], minlength=len(CLASSES)).astype(np.float64)
    weight = (counts / counts.sum()) ** -args.balance
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weight / weight.mean(), dtype=torch.float32))
    best, best_state = np.inf, None
    for epoch in range(args.epochs):
        model.train()
        for chunk in torch.randperm(len(yf)).split(512):
            loss = loss_fn(model(xf[chunk]), yf[chunk])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            held_loss = float(loss_fn(model(xh), yh))
        if held_loss < best:
            best, best_state = held_loss, {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch} held-out loss {held_loss:.4f}")
    model.load_state_dict(best_state)
    with torch.no_grad():
        report(test, model(tensor(test["x"])).numpy())
    weights = {"mean": mean.tolist(), "std": std.tolist()}
    for k, layer in enumerate([model.net[0], model.net[2], model.net[4]], start=1):
        weights[f"w{k}"] = layer.weight.detach().numpy().T.tolist()
        weights[f"b{k}"] = layer.bias.detach().numpy().tolist()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(weights, f)
    print(f"weights written to {args.out}")


if __name__ == "__main__":
    main()

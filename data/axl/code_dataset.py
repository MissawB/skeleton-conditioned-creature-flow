"""Training items of the bone code generator: the extended rig, a shape cloud and the creature's code targets."""
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from data.axl.code_targets import load_targets
from data.axl.dataset import AXLDataset, collate_skeletons

class CodeDataset(Dataset):
    def __init__(self, cache_dir: str, targets_dir: str, split: str, uuids: Optional[set] = None, num_cloud: int = 2048):
        super().__init__()
        self.axl = AXLDataset(cache_dir, split, augment=False, appendages=True)
        self.num_cloud = num_cloud
        self.targets = load_targets(targets_dir, split)
        position = {str(u): i for i, u in enumerate(self.axl.uuids)}
        self.items = [(u, position[u]) for u in sorted(self.targets) if u in position and (uuids is None or u in uuids)]
        self.groups = np.array([self.axl.groups[i] for _, i in self.items])

    def __len__(self) -> int:
        return len(self.items)

    def joint_counts(self) -> np.ndarray:
        return np.array([len(self.targets[u]["codes"]) for u, _ in self.items])

    def __getitem__(self, n: int) -> dict:
        u, i = self.items[n]
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        raw = self.axl.deformed(i, rng, augment=False)
        t = self.targets[u]
        if len(raw["joints"]) != len(t["codes"]):
            raise ValueError(f"{u}: {len(raw['joints'])} joints in the rig, {len(t['codes'])} in its targets")
        joints = torch.from_numpy(raw["joints"].astype(np.float32))
        tensor = lambda x: torch.from_numpy(x.astype(np.float32))
        return {"points": self.axl.encoder_cloud(i, self.num_cloud, rng), "joints": joints,
                "parents": torch.from_numpy(raw["parents"].astype(np.int64)), "presence": torch.ones(len(joints)),
                "group": torch.tensor(int(self.axl.groups[i] == "animal")), "uuid": u,
                "codes": tensor(t["codes"]), "positions": tensor(t["positions"]), "latents": tensor(t["latents"])}

def collate_codes(batch: list) -> dict:
    """collate_skeletons plus the targets, padded with zeros like the joints."""
    out = collate_skeletons(batch)
    J = out["joints"].shape[1]
    for key in ("codes", "positions", "latents"):
        first = batch[0][key]
        padded = torch.zeros(len(batch), J, *first.shape[1:])
        for b, item in enumerate(batch):
            padded[b, :len(item[key])] = item[key]
        out[key] = padded
    return out

def overfit_uuids(dataset: CodeDataset, count: int = 100, animals: int = 50, big: int = 10, big_above: int = 75, seed: int = 0) -> set:
    """The creatures of the overfit test: big rigs first (more than big_above joints), then animals, then the others."""
    rng = np.random.default_rng(seed)
    counts, groups = dataset.joint_counts(), dataset.groups
    order = rng.permutation(len(dataset.items))
    picked = [int(n) for n in order if counts[n] > big_above][:big]
    have = int(sum(groups[n] == "animal" for n in picked))
    picked += [int(n) for n in order if groups[n] == "animal" and int(n) not in picked][:max(animals - have, 0)]
    picked += [int(n) for n in order if int(n) not in picked][:count - len(picked)]
    return {dataset.items[n][0] for n in picked[:count]}

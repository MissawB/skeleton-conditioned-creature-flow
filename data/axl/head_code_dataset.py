"""
Training items of the head code generator (models/head_code_flow.py): the head of each creature as
pipeline.head_measure finds it (own_head_top and all below) plus the neck joint above it, cut out of the extended rig with
its code targets, and for each of these joints up to K of its own dense points (AXLDataset.owners) in its frame
(models.bone_fields.joint_frames on the whole rig, as the field auto-encoder reads them).
"""
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from data.axl.code_dataset import collate_codes, head_joint_mask
from data.axl.code_targets import load_targets
from data.axl.dataset import AXLDataset

LOCAL_POINTS = 64


def head_crop(parents: np.ndarray, head: np.ndarray) -> tuple:
    """
    (index (n,) of the kept joints in the rig, parents (n,) among them, head (n,) bool): the head joints and the parent
    of its top (the neck), the neck first and as root, the others in rig order with their parents renumbered.
    """
    head = np.asarray(head, bool)
    top = [j for j in np.flatnonzero(head) if parents[j] < 0 or not head[parents[j]]]
    if len(top) != 1:
        raise ValueError(f"a head is one subtree, not {len(top)}")
    neck = int(parents[top[0]])
    index = ([neck] if neck >= 0 else []) + [int(j) for j in np.flatnonzero(head)]
    where = {j: n for n, j in enumerate(index)}
    crop_parents = np.array([where.get(int(parents[j]), -1) if n or neck < 0 else -1 for n, j in enumerate(index)], np.int64)
    return np.array(index, np.int64), crop_parents, np.array([n > 0 or neck < 0 for n in range(len(index))])


def local_clouds(points: np.ndarray, owners: np.ndarray, joints: np.ndarray, parents: np.ndarray, index: np.ndarray,
                 rng: np.random.Generator, k: int = LOCAL_POINTS) -> tuple:
    """
    (local (n,k,3), count (n,)): for each joint of index, up to k of the points it owns, without replacement, turned
    into its frame and divided by its scale (joint_frames of the whole rig); the rest zeros.
    """
    from models.bone_fields import joint_frames
    j = torch.from_numpy(joints.astype(np.float32))[None]
    origin, rot, scale = joint_frames(j, torch.from_numpy(parents.astype(np.int64))[None], torch.ones(1, len(joints), dtype=torch.bool))
    origin, rot, scale = origin[0].numpy(), rot[0].numpy(), scale[0].numpy()
    local, count = np.zeros((len(index), k, 3), np.float32), np.zeros(len(index), np.int64)
    for n, joint in enumerate(index):
        own = np.flatnonzero(owners == joint)
        if len(own) > k:
            own = rng.choice(own, k, replace=False)
        local[n, :len(own)] = (points[own] - origin[joint]) @ rot[joint].T / max(float(scale[joint]), 1e-6)
        count[n] = len(own)
    return local, count


def augment_local(local: torch.Tensor, count: torch.Tensor, rng: np.random.Generator, jitter: float, keep: float) -> tuple:
    """Joint points with gaussian noise of std jitter, each joint keeping a random share in [keep, 1] of its points (at least one)."""
    local, count = local.clone(), count.clone()
    for n in range(len(count)):
        c = int(count[n])
        if not c:
            continue
        m = max(1, int(round(c * rng.uniform(keep, 1.0))))
        pts = local[n, rng.permutation(c)[:m]]
        local[n] = 0.0
        local[n, :m] = pts + torch.from_numpy(rng.normal(0.0, jitter, pts.shape).astype(np.float32)) if jitter else pts
        count[n] = m
    return local, count


class HeadCodeDataset(Dataset):
    """The creatures of a split that have a head and code targets; heads given as {uuid: (J,) bool} replace the search."""
    def __init__(self, cache_dir: str, targets_dir: str, split: str, uuids: Optional[set] = None, num_cloud: int = 2048,
                 local_points: int = LOCAL_POINTS, heads: Optional[dict] = None, local_jitter: float = 0.0,
                 local_keep: float = 1.0):
        super().__init__()
        # training augmentation that leaves the targets as they are: noise on the joint points (in units of the joint's
        # scale) and a random share of them dropped (kept between local_keep and all); item() uses neither
        self.local_jitter, self.local_keep = local_jitter, local_keep
        self.axl = AXLDataset(cache_dir, split, augment=False, appendages=True)
        self.num_cloud, self.local_points = num_cloud, local_points
        self.targets = load_targets(targets_dir, split)
        position = {str(u): i for i, u in enumerate(self.axl.uuids)}
        items = [(u, position[u]) for u in sorted(self.targets) if u in position and (uuids is None or u in uuids)]
        # computed once here (about 30 ms a creature), before the loader's workers copy the dataset
        heads = heads if heads is not None else {u: head_joint_mask(self.axl, i) for u, i in items}
        self.items = [(u, i) for u, i in items if heads.get(u) is not None and heads[u].any()]
        self.heads = {u: heads[u] for u, _ in self.items}
        self.skipped = len(items) - len(self.items)
        self.groups = np.array([self.axl.groups[i] for _, i in self.items])

    def __len__(self) -> int:
        return len(self.items)

    def item(self, n: int, rng: np.random.Generator) -> dict:
        """The item of creature n, its joint points drawn with rng (fixed for an evaluation)."""
        u, i = self.items[n]
        raw = self.axl.deformed(i, rng, augment=False)
        t = self.targets[u]
        if len(raw["joints"]) != len(t["codes"]):
            raise ValueError(f"{u}: {len(raw['joints'])} joints in the rig, {len(t['codes'])} in its targets")
        index, parents, head = head_crop(raw["parents"], self.heads[u])
        local, count = local_clouds(raw["points"], self.axl.owners(i), raw["joints"], raw["parents"], index, rng, self.local_points)
        tensor = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        return {"points": self.axl.encoder_cloud(i, self.num_cloud, rng), "joints": tensor(raw["joints"][index]),
                "parents": torch.from_numpy(parents), "presence": torch.ones(len(index)), "head": torch.from_numpy(head),
                "index": torch.from_numpy(index), "local": tensor(local), "local_count": torch.from_numpy(count),
                "group": torch.tensor(int(self.axl.groups[i] == "animal")), "uuid": u,
                "codes": tensor(t["codes"][index]), "positions": tensor(t["positions"][index]), "latents": tensor(t["latents"][index])}

    def __getitem__(self, n: int) -> dict:
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        out = self.item(n, rng)
        if self.local_jitter or self.local_keep < 1.0:
            out["local"], out["local_count"] = augment_local(out["local"], out["local_count"], rng, self.local_jitter, self.local_keep)
        return out


def collate_heads(batch: list) -> dict:
    """collate_codes (which pads head with False) plus the joint points, padded with zeros and a count of 0."""
    out = collate_codes(batch)
    J, K = out["joints"].shape[1], batch[0]["local"].shape[1]
    out["local"] = torch.zeros(len(batch), J, K, 3)
    out["local_count"] = torch.zeros(len(batch), J, dtype=torch.long)
    for b, item in enumerate(batch):
        out["local"][b, :len(item["local"])] = item["local"]
        out["local_count"][b, :len(item["local_count"])] = item["local_count"]
    return out

"""Training dataset over the Articulation-XL shards: skeleton-driven augmentation, 70/30 sampling, padded skeletons."""
import json
import struct
import zipfile
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from data.axl.augment import AugmentConfig, DeformParams, deform, keep_mask, random_params, resample

GROUP_IDS = {"animal": 0, "humanoid": 1}
PAD_PARENT = -2

def _npz_memmap(path: Path, key: str) -> np.ndarray:
    """Memory-maps one array stored uncompressed inside an .npz (np.load ignores mmap_mode for archives)."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(key + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}: {key} is compressed")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        name_len, extra_len = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        offset = f.tell()
    if 0 in shape:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C")

def sampling_weights(groups: np.ndarray, animal_ratio: float = 0.7) -> np.ndarray:
    """Per-example weights for a WeightedRandomSampler so that animals make up animal_ratio of the draws."""
    groups = np.asarray(groups)
    animals = groups == "animal"
    if animals.all() or not animals.any():
        return np.ones(len(groups))
    return np.where(animals, animal_ratio / animals.sum(), (1 - animal_ratio) / (~animals).sum())

def collate_skeletons(batch: list) -> dict:
    """Stacks points and pads skeletons to the largest one in the batch (parents -2, presence 0, masked out)."""
    size, max_joints = len(batch), max(len(item["joints"]) for item in batch)
    joints = torch.zeros(size, max_joints, 3)
    parents = torch.full((size, max_joints), PAD_PARENT, dtype=torch.long)
    presence = torch.zeros(size, max_joints)
    mask = torch.zeros(size, max_joints, dtype=torch.bool)
    for b, item in enumerate(batch):
        j = len(item["joints"])
        joints[b, :j], parents[b, :j], presence[b, :j], mask[b, :j] = item["joints"], item["parents"], item["presence"], True
    return {
        "points": torch.stack([item["points"] for item in batch]),
        "joints": joints, "parents": parents, "presence": presence, "joint_mask": mask,
        "group": torch.stack([item["group"] for item in batch]),
        "uuid": [item["uuid"] for item in batch],
    }

class AXLDataset(Dataset):
    """Creatures from the shard cache built by scripts/build_axl_cache.py."""

    def __init__(self, cache_dir: str, split: str, num_points: int = 2048, augment: bool = True,
                 augment_cfg: Optional[AugmentConfig] = None, seed: int = 0, max_shards: Optional[int] = None,
                 max_joint_reach: Optional[float] = 1.5, appendages: bool = False, oversample: float = 1.0):
        super().__init__()
        self.num_points = num_points
        self.augment = augment
        self.augment_cfg = augment_cfg or AugmentConfig()
        self.seed = seed
        self.shards = sorted(p for p in (Path(cache_dir) / split).glob("rg*.npz") if not p.name.endswith(".tmp.npz"))[:max_shards]
        self._arrays = {}

        shard_ids, positions, uuids, groups, reach, self._meta = [], [], [], [], [], []
        for s, path in enumerate(self.shards):
            with np.load(path) as shard:
                meta = {key: shard[key] for key in ("point_offsets", "joint_offsets", "joints", "parents")}
                shard_uuids, shard_groups = shard["uuids"], shard["groups"]
            self._meta.append(meta)
            shard_ids += [s] * len(shard_uuids)
            positions += list(range(len(shard_uuids)))
            uuids += shard_uuids.tolist()
            groups += shard_groups.tolist()
            offsets = meta["joint_offsets"]
            reach += [float(np.abs(meta["joints"][offsets[k]:offsets[k + 1]]).max()) for k in range(len(shard_uuids))]
        # Meshes fit in the unit box; a few rigs place joints tens of units away, and the skinning augmentation
        # then flings points just as far: one such creature in a batch multiplies its loss by ~100
        reach = np.array(reach)
        keep = reach <= max_joint_reach if max_joint_reach is not None else np.ones(len(reach), bool)
        self.excluded = int((~keep).sum())
        self._index = np.stack([shard_ids, positions], axis=1)[keep] if shard_ids else np.zeros((0, 2), np.int64)
        self.uuids = np.array(uuids)[keep]
        self.groups = np.array(groups)[keep]
        self.joint_reach = reach[keep]
        # Joints added along the appendages (scripts/build_appendage_annex.py), and how much more often their points
        # are drawn in training clouds so that the new bones have something to dress
        self.oversample = oversample
        self._annex = None
        self._annex_file = None
        if appendages:
            from scripts.build_appendage_annex import annex_path
            self._annex_file = str(annex_path(cache_dir, split))
            self._check_annex()

    def __len__(self) -> int:
        return len(self._index)

    def __getstate__(self):
        # Memory maps are reopened in each DataLoader worker instead of being pickled with the dataset
        state = self.__dict__.copy()
        state["_arrays"] = {}
        state.pop("_names", None)
        state["_annex"] = None      # 400 MB for the train split: each worker reads it again from disk
        return state

    def _check_annex(self):
        """The annex must describe this split's creatures with the cache's own point and joint counts."""
        with np.load(self._annex_file) as annex:
            if "base_points" not in annex.files:
                raise ValueError(f"{self._annex_file} predates the layout check: rebuild it (scripts/build_appendage_annex.py)")
            uuids, base_points, base_joints = annex["uuids"], annex["base_points"], annex["base_joints"]
        if not np.array_equal(uuids, self.uuids):
            raise ValueError(f"{self._annex_file} was built for other creatures than this split: rebuild it")
        points = np.array([np.diff(self._meta[s]["point_offsets"][k:k + 2])[0] for s, k in self._index])
        joints = np.array([np.diff(self._meta[s]["joint_offsets"][k:k + 2])[0] for s, k in self._index])
        if not (np.array_equal(base_points, points) and np.array_equal(base_joints, joints)):
            raise ValueError(f"{self._annex_file} was built on another cache layout (point or joint counts differ): rebuild it")

    def _appendages(self):
        if self._annex is None and self._annex_file is not None:
            with np.load(self._annex_file) as annex:
                self._annex = {key: annex[key] for key in annex.files}
        return self._annex

    def joint_names(self, i: int) -> list:
        """Joint names of creature i (read from its shard on demand; only reports need them)."""
        s, k = self._index[i]
        with np.load(self.shards[s]) as shard:
            return json.loads(str(shard["names"]))[k]

    def _shard_arrays(self, s: int) -> dict:
        # Opened lazily, once per worker process
        if s not in self._arrays:
            self._arrays[s] = {key: _npz_memmap(self.shards[s], key) for key in ("points", "skin_idx", "skin_w")}
        return self._arrays[s]

    def shard_names(self, s: int) -> list:
        """Joint names of every creature stored in shard s (in shard order), read once."""
        if not hasattr(self, "_names"):
            self._names = {}
        if s not in self._names:
            with np.load(self.shards[s]) as shard:
                self._names[s] = json.loads(str(shard["names"]))
        return self._names[s]

    def deformed(self, i: int, rng: np.random.Generator, augment: Optional[bool] = None,
                 params: Optional[DeformParams] = None) -> dict:
        """
        Dense cloud of creature i before resampling: augmented (skinned) unless augment (default self.augment) is off, with the
        surface each point now stands for (area) and the points of removed parts masked out (keep). Given params (over the
        extended rig when there is an annex) replace the random draw, whatever augment says.
        """
        s, k = self._index[i]
        meta, arrays = self._meta[s], self._shard_arrays(s)
        p0, p1 = meta["point_offsets"][k], meta["point_offsets"][k + 1]
        j0, j1 = meta["joint_offsets"][k], meta["joint_offsets"][k + 1]
        points = np.asarray(arrays["points"][p0:p1], dtype=np.float32)
        joints = meta["joints"][j0:j1].astype(np.float32)
        parents = meta["parents"][j0:j1].astype(np.int64)
        presence = np.ones(len(joints), np.float32)
        area, keep = np.ones(len(points)), np.ones(len(points), bool)
        appendage = np.zeros(len(points), bool)
        if self._annex_file is not None:
            a = self._appendages()
            j0a, j1a = a["joint_offsets"][i], a["joint_offsets"][i + 1]
            p0a, p1a = a["point_offsets"][i], a["point_offsets"][i + 1]
            joints = np.concatenate([joints, a["joints"][j0a:j1a]])
            parents = np.concatenate([parents, a["parents"][j0a:j1a]])
            presence = np.ones(len(joints), np.float32)
            moved, owner = a["point_index"][p0a:p1a], a["point_joint"][p0a:p1a]
            appendage[moved] = True
        rest_joints, applied = joints, None

        if params is not None or (self.augment if augment is None else augment):
            skin_idx = np.asarray(arrays["skin_idx"][p0:p1]).astype(np.int64)
            skin_w = np.asarray(arrays["skin_w"][p0:p1], dtype=np.float32)
            if appendage.any():
                # A point of an appendage follows its new bone rigidly
                skin_idx[moved], skin_w[moved] = 0, 0.0
                skin_idx[moved, 0], skin_w[moved, 0] = owner, 1.0
            skin_w /= np.maximum(skin_w.sum(1, keepdims=True), 1e-6)
            if params is None:
                params = random_params(parents, rng, self.augment_cfg)
            kept = keep_mask(points, skin_idx, skin_w, joints, parents, params.presence)
            if kept.any():
                points, joints, area = deform(points, skin_idx, skin_w, joints, parents, params)
                keep, presence, applied = kept, params.presence.astype(np.float32), params
        # rest_joints and params let other points of the same creature (dense heads) follow the same deformation
        return {"points": points, "area": area, "keep": keep, "joints": joints, "parents": parents, "presence": presence,
                "rest_joints": rest_joints, "params": applied, "appendage": appendage}

    def owners(self, i: int) -> np.ndarray:
        """(N,) joint owning each dense point of creature i: its dominant skin joint, or its appendage bone from the annex."""
        s, k = self._index[i]
        meta, arrays = self._meta[s], self._shard_arrays(s)
        p0, p1 = meta["point_offsets"][k], meta["point_offsets"][k + 1]
        skin_idx = np.asarray(arrays["skin_idx"][p0:p1]).astype(np.int64)
        skin_w = np.asarray(arrays["skin_w"][p0:p1])
        owner = skin_idx[np.arange(len(skin_idx)), np.argmax(skin_w, axis=1)]
        if self._annex_file is not None:
            a = self._appendages()
            p0a, p1a = a["point_offsets"][i], a["point_offsets"][i + 1]
            owner[a["point_index"][p0a:p1a]] = a["point_joint"][p0a:p1a]
        return owner

    def _area(self, raw: dict) -> np.ndarray:
        return raw["area"] * np.where(raw["appendage"], self.oversample, 1.0)

    def encoder_cloud(self, i: int, num_points: int, rng: np.random.Generator) -> torch.Tensor:
        """Rest-pose cloud drawn with the training oversampling of the appendages: what the shape code reads at evaluation."""
        raw = self.deformed(i, rng, augment=False)
        return torch.from_numpy(np.ascontiguousarray(resample(raw["points"], self._area(raw), raw["keep"], num_points, rng),
                                                     dtype=np.float32))

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        raw = self.deformed(i, rng)
        points, joints, parents, presence = raw["points"], raw["joints"], raw["parents"], raw["presence"]
        if self.augment:
            points = resample(points, self._area(raw), raw["keep"], self.num_points, rng)
        else:
            points = points[rng.choice(len(points), self.num_points, replace=self.num_points > len(points))]

        return {
            "points": torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)),
            "joints": torch.from_numpy(joints),
            "parents": torch.from_numpy(parents),
            "presence": torch.from_numpy(presence),
            "group": torch.tensor(GROUP_IDS[self.groups[i]]),
            "uuid": str(self.uuids[i]),
        }

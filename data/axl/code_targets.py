"""
Targets of the bone code generator: per creature, the codes and anchors of the field auto-encoder refined on its own
labelled queries, one shard per field shard. Empty anchors are filled so that every joint has the same number of tokens.
"""
import os
import time
from pathlib import Path
import numpy as np
import torch
from models.bone_fields import FAR_ANCHOR, refine_codes

ENCODER_ARGS = ("surface", "owners", "joints", "parents", "joint_mask")

def fill_empty_anchors(position: torch.Tensor, latents: torch.Tensor) -> tuple:
    """(position (J,A,3), latents (J,A,D)) with empty anchors repeating the joint's filled ones; zeros for a joint without any."""
    filled = position.abs().max(dim=-1).values < FAR_ANCHOR / 2
    A = position.shape[1]
    count = filled.sum(1, keepdim=True).clamp(min=1)
    # Filled anchors first, keeping their order, then the source of each slot cycles over them
    order = (~filled).to(torch.int8).argsort(dim=1, stable=True)
    source = torch.gather(order, 1, torch.arange(A, device=position.device)[None].expand_as(order) % count)
    pick = lambda x: torch.gather(x, 1, source[..., None].expand_as(x))
    keep = filled.any(1)[:, None, None]
    return (torch.where(keep, pick(position), torch.zeros_like(position)), torch.where(keep, pick(latents), torch.zeros_like(latents)))

def load_targets(out_dir, split: str) -> dict:
    """{uuid: {codes (J,C), positions (J,A,3), latents (J,A,D), agreement}} of a split, as 16-bit arrays."""
    targets = {}
    for path in sorted((Path(out_dir) / split).glob("rg*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as shard:
            data = {k: shard[k] for k in shard.files}
        for k, u in enumerate(data["uuids"].tolist()):
            j0, j1 = data["joint_offsets"][k], data["joint_offsets"][k + 1]
            targets[u] = {"codes": data["codes"][j0:j1], "positions": data["positions"][j0:j1], "latents": data["latents"][j0:j1],
                          "agreement": float(data["agreement"][k])}
    return targets

def _creature(model, items, n: int, seed: int, steps: int, prior: float, device: str) -> dict:
    from data.axl.fields_dataset import collate_fields
    np.random.seed(seed)
    batch = collate_fields([items[n]])
    a = [batch[k].to(device) for k in ENCODER_ARGS]
    s, k, _ = items.items[n]
    query = torch.from_numpy(items._rows(s, k, "query").astype(np.float32))[None].to(device)
    occ = torch.from_numpy(items._rows(s, k, "occ").astype(bool))[None].to(device)
    with torch.no_grad():
        codes = model.encode(*a)
    refined = refine_codes(model, codes, a[2], a[3], a[4], query, occ, steps, prior=prior)
    position, latents = fill_empty_anchors(refined[1][0][0], refined[1][1][0])
    with torch.no_grad():
        # Share of queries on the same side of the surface once the empty anchors are filled
        before = model.decode(refined, a[2], a[3], a[4], query[:, ::8])
        after = model.decode((refined[0], (position[None], latents[None])), a[2], a[3], a[4], query[:, ::8])
    half = lambda x: x.cpu().numpy().astype(np.float16)
    return {"uuid": items.uuid(n), "codes": half(refined[0][0]), "positions": half(position), "latents": half(latents),
            "agreement": float(((before > 0) == (after > 0)).float().mean())}

def balanced_choice(items, count: int, **rules) -> set:
    """The uuids overfit_uuids picks among a FieldDataset, before any target exists."""
    from types import SimpleNamespace
    from data.axl.code_dataset import overfit_uuids
    rng = np.random.default_rng(0)
    counts = np.array([len(items.axl.deformed(i, rng, augment=False)["joints"]) for _, _, i in items.items])
    named = SimpleNamespace(items=[(items.uuid(n), n) for n in range(len(items))], groups=items.groups, joint_counts=lambda: counts)
    return overfit_uuids(named, count, **rules)

def build_split(model, items, out_dir, split: str, steps: int = 50, prior: float = 1.0, device: str = "cuda",
                limit: int = None, minutes: float = None, only: set = None) -> int:
    """
    Writes the missing target shards of a FieldDataset, one per field shard (.tmp then renamed, so a cut session leaves
    only finished shards); returns the number of creatures done. limit stops after that many, whole shards unwritten
    beyond them; minutes stops before starting a shard past the budget; only keeps those creatures.
    """
    folder = Path(out_dir) / split
    folder.mkdir(parents=True, exist_ok=True)
    by_shard = {}
    for n, (s, k, _) in enumerate(items.items):
        if only is None or items.uuid(n) in only:
            by_shard.setdefault(s, []).append((n, k))
    began, done = time.time(), 0
    for s, rows in sorted(by_shard.items()):
        name = Path(items.shards[s]["path"]).name
        target = folder / name
        if target.exists():
            continue
        if minutes is not None and (time.time() - began) / 60 >= minutes:
            print(f"Time budget reached before {name}", flush=True)
            break
        if limit is not None:
            rows = rows[:limit - done]
            if not rows:
                break
        kept = [_creature(model, items, n, int(name[2:6]) * 100000 + k, steps, prior, device) for n, k in rows]
        done += len(kept)
        arrays = {"uuids": np.array([c["uuid"] for c in kept], dtype=str),
                  "joint_offsets": np.concatenate([[0], np.cumsum([len(c["codes"]) for c in kept])]).astype(np.int64),
                  "agreement": np.array([c["agreement"] for c in kept], np.float32)}
        for key in ("codes", "positions", "latents"):
            arrays[key] = np.concatenate([c[key] for c in kept])
        tmp = target.with_name(target.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, target)
        print(f"{split} {name}: {len(kept)} creatures, {done} done, {(time.time() - began) / max(done, 1):.1f} s each, "
              f"agreement median {np.median(arrays['agreement']):.4f}", flush=True)
    return done

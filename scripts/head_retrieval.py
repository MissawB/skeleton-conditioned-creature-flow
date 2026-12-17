"""
A head for a creature drawn from its skeleton alone, retrieved instead of generated (reports/Chiffrage têtes nettes
squelette seul.md, option 1). Every code generator draws sharp heads that are not quite plausible (option 0): the head's
anchor latents are drawn, not read. Here the head is a real one from a library: among the library creatures whose head
subtree has the same structure as the creature's (pipeline.head_measure.own_head_top and all below, same joints in the
same branching), the one whose head joints lie closest, relative to the head's top joint. Its code targets on its head
joints are then written onto the creature's head joints, joint for joint. Each joint's field lives in that joint's own
frame (models.bone_fields.joint_frames: origin at the joint, axis towards its children, scale their mean distance), so
the donor's head stretches to the creature's own head bones, with no point to move and no encoder pass. That is the
"exact" mode. The default "rigid" mode takes the nearest head whatever its structure and poses its head joints and their
codes rigidly in place of the creature's own (merged_rig): on the 60 validation creatures it gave the more plausible heads
(reports/Chiffrage têtes nettes squelette seul.md, diagnostic of option 1). "auto" transplants only donors of the same
structure within --max-distance and poses the others. Heads are compared by their joints, the neck above them and the
creature's size (head_descriptor), so that one-joint heads are no longer drawn at random among a thousand ties.

The body keeps the creature's own targets: only the head is measured (scripts/head_code_flow.py --sources and
scripts/head_plausibility.py read the clouds this writes: "cible", and one source per mode, SOURCE_OF).

Usage: python scripts/head_retrieval.py --library-split train --out build/local_head_retrieval/val
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml

SOURCE_OF = {"rigid": "retrouvé", "auto": "retrouvé_auto", "exact": "retrouvé_exact"}   # cloud name of each mode


def canonical_head(joints: np.ndarray, parents: np.ndarray, top: int) -> tuple:
    """
    (order, signature): the joints of the subtree under top, depth first, and the number of children of each in that
    order. Children are visited largest subtree first, then by their offset from their parent along x, y, z (the cache
    faces every creature the same way, so a left and a right ear keep their sides).
    """
    children = [[] for _ in parents]
    for j, p in enumerate(parents):
        if p >= 0:
            children[int(p)].append(j)

    def size(j):
        return 1 + sum(size(c) for c in children[j])

    order, signature, stack = [], [], [int(top)]
    while stack:
        j = stack.pop()
        order.append(j)
        kids = sorted(children[j], key=lambda c: (-size(c), *np.round(joints[c] - joints[j], 4).tolist()))
        signature.append(len(kids))
        stack.extend(reversed(kids))
    return np.array(order, np.int64), tuple(signature)


NECK = 3            # joints above the head top the descriptor reads: the neck's length and bend tell the head's scale
SIZE_WEIGHT = 0.1   # a unit of difference in the creature's size (diagonal of its joints' box) counts as 0.1 of joint distance


def head_descriptor(joints: np.ndarray, parents: np.ndarray, order: np.ndarray) -> dict:
    """
    What a head is retrieved by, all relative to the head top joint, in the cache's scale (no rescaling: a big head
    should take a big head):
    - "head" (K,3): the head joints in canonical order;
    - "neck" (NECK,3): the NECK joints above the top, from the attach joint up (the last one repeated at the root);
    - "size": the diagonal of the box of all the creature's joints.
    The neck and the size tell apart heads of a single joint, whose own rows say nothing (all lie at the top).
    """
    top = int(order[0])
    chain, j = [], top
    for _ in range(NECK):
        j = int(parents[j]) if parents[j] >= 0 else j
        chain.append(j)
    return {"head": (joints[order] - joints[top]).astype(np.float32),
            "neck": (joints[chain] - joints[top]).astype(np.float32),
            "size": float(np.linalg.norm(joints.max(0) - joints.min(0)))}


def _rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def _context(a: dict, b: dict) -> float:
    return _rms(a["neck"], b["neck"]) + SIZE_WEIGHT * abs(a["size"] - b["size"])


def exact_distance(a: dict, b: dict) -> float:
    """two heads of the same structure: joint k against joint k, plus the neck and the size."""
    return _rms(a["head"], b["head"]) + _context(a, b)


def rigid_distance(a: dict, b: dict) -> float:
    """any two heads: the mean of both ways of the nearest-joint distance, plus the neck and the size."""
    gap = np.linalg.norm(a["head"][:, None] - b["head"][None], axis=-1)
    return float(0.5 * (gap.min(1).mean() + gap.min(0).mean())) + _context(a, b)


def nearest_donor(signature: tuple, descriptor: dict, library: dict, exclude: str = "", mode: str = "rigid",
                  max_distance: float = 0.1) -> tuple:
    """
    (uuid, distance, rows, mode): the library head to take, and how.
    - mode "rigid": the head nearest by rigid_distance, whatever its structure; rows is None, the donor's head joints
      being posed rigidly in place of the creature's (merged_rig). On the 60 validation creatures (2026-12-17), posing
      did better than transplanting (gap to the real head -0.002 against +0.009).
    - mode "exact": a head of the same structure nearest by exact_distance, joint k taking joint k (rows = 0..K-1);
      "rigid" when no library head has the structure.
    - mode "auto": "exact" when its head joints lie within max_distance (root mean square), else "rigid" (far exact donors made the worst
      heads: gap +0.018 beyond 0.1).
    (None, inf, None, None) for an empty library.
    """
    assert mode in ("rigid", "exact", "auto"), mode
    if mode in ("exact", "auto"):
        best, head_gap = (None, np.inf, None, None), np.inf
        for u, (sig, desc, _) in library.items():
            if sig == signature and u != exclude:
                d = exact_distance(descriptor, desc)
                if d < best[1]:
                    best, head_gap = (u, d, np.arange(len(descriptor["head"])), "exact"), _rms(descriptor["head"], desc["head"])
        # max_distance was calibrated on the head joints alone (the first retrieval had no neck and size terms)
        if best[0] is not None and (mode == "exact" or head_gap <= max_distance):
            return best
    best = (None, np.inf, None, None)
    for u, (_, desc, _) in library.items():
        if u != exclude:
            d = rigid_distance(descriptor, desc)
            if d < best[1]:
                best = (u, d, None, "rigid")
    return best


def transplant(target: dict, donor: dict, rows: np.ndarray, donor_rows: np.ndarray) -> dict:
    """target's codes, positions and latents with rows taken from donor's donor_rows, in order."""
    out = {k: np.array(target[k], np.float32, copy=True) for k in ("codes", "positions", "latents")}
    for k in out:
        out[k][rows] = np.asarray(donor[k], np.float32)[donor_rows]
    return out


def merged_rig(joints: np.ndarray, parents: np.ndarray, head: np.ndarray, donor_joints: np.ndarray,
               donor_parents: np.ndarray, donor_order: np.ndarray) -> tuple:
    """
    (joints, parents, rows, donor_rows): the creature's rig without its head joints (head, canonical order, top first),
    and the donor's head joints (donor_order) posed rigidly so that the donor's top lands on the creature's top and its
    neck bone (attach -> top) turns to the creature's. rows are the kept joints of the creature, donor_rows the donor's
    head joints, in the order of the new rig: codes are gathered from both in that order.
    """
    from pipeline.head_measure import segment_rotation
    top, d_top = int(head[0]), int(donor_order[0])
    attach, d_attach = int(parents[top]), int(donor_parents[d_top])
    rot = np.eye(3) if attach < 0 or d_attach < 0 else segment_rotation(donor_joints[d_attach], donor_joints[d_top], joints[attach], joints[top])
    posed = (donor_joints[donor_order] - donor_joints[d_top]) @ rot.T + joints[top]
    in_head = np.zeros(len(parents), bool)
    in_head[head] = True
    rows = np.flatnonzero(~in_head)
    new_of = {int(j): k for k, j in enumerate(rows)}
    d_new = {int(j): len(rows) + k for k, j in enumerate(donor_order)}
    new_parents = [new_of[int(parents[j])] if parents[j] >= 0 else -1 for j in rows]
    for j in donor_order:
        p = int(donor_parents[j])
        new_parents.append(d_new[p] if p in d_new else (new_of[attach] if attach >= 0 else -1))
    new_joints = np.concatenate([joints[rows], posed]).astype(np.float32)
    return new_joints, np.array(new_parents, np.int64), rows, np.asarray(donor_order, np.int64)


def gather_codes(target: dict, donor: dict, rows: np.ndarray, donor_rows: np.ndarray) -> dict:
    """codes, positions and latents of target's rows followed by donor's donor_rows (the order of merged_rig)."""
    return {k: np.concatenate([np.asarray(target[k], np.float32)[rows], np.asarray(donor[k], np.float32)[donor_rows]])
            for k in ("codes", "positions", "latents")}


def _heads(ds, uuids) -> dict:
    """{uuid: (signature, descriptor, order)} of the creatures of ds among uuids with a head (head_joint_mask)."""
    from data.axl.code_dataset import head_joint_mask
    from pipeline.head_measure import own_head_top
    from scripts.chimera_plates import skeleton_of
    index_of = {str(u): k for k, u in enumerate(ds.uuids)}
    out = {}
    for u in uuids:
        if u not in index_of:
            continue
        i = index_of[u]
        if not head_joint_mask(ds, i).any():
            continue
        skel = skeleton_of(ds, i)
        order, signature = canonical_head(skel.joints, skel.parents, own_head_top(skel))
        out[u] = (signature, head_descriptor(skel.joints, skel.parents, order), order)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/axl")
    parser.add_argument("--targets-dir", default="data/cache/axl_code_targets_t15_full")
    parser.add_argument("--fields-config", default="configs/fields_trial15.yaml")
    parser.add_argument("--fields-checkpoint", default="checkpoints/fields_trial15/model_epoch_080.pt")
    parser.add_argument("--reference", default="data/cache/haze/kaggle058_val_8192.npz", help="the creatures to give a head")
    parser.add_argument("--split", default="test", help="split of the reference creatures")
    parser.add_argument("--library-split", default="train", help="split the heads are retrieved from")
    parser.add_argument("--library-limit", type=int, default=0, help="first library creatures only (a dry run)")
    parser.add_argument("--modes", default="rigid,auto", help="retrieval modes to decode (nearest_donor), each its own source")
    parser.add_argument("--max-distance", type=float, default=0.1, help="farthest exact donor the auto mode takes")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from data.axl.code_targets import load_targets
    from data.axl.dataset import AXLDataset
    from scripts.eval_code_flow import surface_of
    from scripts.train_fields import build_model

    with open(args.fields_config, encoding="utf-8") as f:
        ae = build_model(yaml.safe_load(f))
    from scripts.eval_code_flow import _device
    ae = ae.to(_device).eval()
    ae.load_state_dict(torch.load(args.fields_checkpoint, map_location="cpu", weights_only=False)["model"])

    uuids = [str(u) for u in np.load(args.reference)["uuids"]][:args.limit or None]
    ds = AXLDataset(args.cache_dir, args.split, augment=False, appendages=True)
    targets = load_targets(args.targets_dir, args.split)
    if args.library_split == args.split:
        lib_ds, lib_targets = ds, targets
    else:
        lib_ds = AXLDataset(args.cache_dir, args.library_split, augment=False, appendages=True)
        lib_targets = load_targets(args.targets_dir, args.library_split)
    pool = sorted(lib_targets)[:args.library_limit or None]
    library = _heads(lib_ds, pool)
    print(f"library: {len(library)} heads of {len(pool)} {args.library_split} creatures with targets, "
          f"{len(set(s for s, _, _ in library.values()))} head structures", flush=True)

    lib_index = {str(u): k for k, u in enumerate(lib_ds.uuids)}
    modes = [m for m in args.modes.split(",") if m]
    mine = _heads(ds, uuids)
    index_of = {str(u): k for k, u in enumerate(ds.uuids)}
    clouds, donors = {}, {}
    for n, u in enumerate(uuids):
        raw = ds.deformed(index_of[u], np.random.default_rng(n), augment=False)
        rig = {"joints": torch.from_numpy(raw["joints"].astype(np.float32))[None],
               "parents": torch.from_numpy(raw["parents"].astype(np.int64))[None]}
        as_codes = lambda t: (torch.from_numpy(np.asarray(t["codes"], np.float32))[None].to(_device),
                              (torch.from_numpy(np.asarray(t["positions"], np.float32))[None].to(_device),
                               torch.from_numpy(np.asarray(t["latents"], np.float32))[None].to(_device)))
        clouds[f"cible_{n}"] = surface_of(ae, as_codes(targets[u]), rig, args.resolution)
        if u not in mine:
            donors[u] = {"reason": "no head"}
            for m in modes:
                clouds[f"{SOURCE_OF[m]}_{n}"] = clouds[f"cible_{n}"]
            print(f"{n + 1}/{len(uuids)} {u[:8]} no head: targets kept", flush=True)
            continue
        signature, descriptor, order = mine[u]
        donors[u] = {"joints": len(order)}
        for m in modes:
            name = SOURCE_OF[m]
            donor, dist, picks, how = nearest_donor(signature, descriptor, library, exclude=u, mode=m, max_distance=args.max_distance)
            if donor is None:
                clouds[f"{name}_{n}"] = np.zeros((1, 3), np.float32)   # measured as no head at all
                donors[u][m] = {"donor": None}
                continue
            if how == "exact":
                mixed = transplant(targets[u], lib_targets[donor], order, library[donor][2][picks])
                clouds[f"{name}_{n}"] = surface_of(ae, as_codes(mixed), rig, args.resolution)
            else:
                d_raw = lib_ds.deformed(lib_index[donor], np.random.default_rng(0), augment=False)
                j, p, rows, d_rows = merged_rig(raw["joints"], raw["parents"], order, d_raw["joints"], d_raw["parents"], library[donor][2])
                merged = {"joints": torch.from_numpy(j)[None], "parents": torch.from_numpy(p)[None]}
                clouds[f"{name}_{n}"] = surface_of(ae, as_codes(gather_codes(targets[u], lib_targets[donor], rows, d_rows)), merged, args.resolution)
            donors[u][m] = {"donor": donor, "distance": dist, "how": how,
                            "same_structure": sum(1 for v, (s, _, _) in library.items() if s == signature and v != u)}
        print(f"{n + 1}/{len(uuids)} {u[:8]} {len(order)} head joints, " + ", ".join(
            f"{m}: {d['donor'][:8]} ({d['how']}, {d['distance']:.4f})" for m, d in donors[u].items() if m != "joints" and d.get("donor")), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(f"{args.out}.npz", uuids=np.array(uuids), **{k: v for k, v in clouds.items() if v is not None})
    summary = {}
    for m in modes:
        found = [d[m] for d in donors.values() if isinstance(d.get(m), dict) and d[m].get("donor")]
        summary[m] = {"with_donor": len(found), "exact": sum(d["how"] == "exact" for d in found),
                      "rigid": sum(d["how"] == "rigid" for d in found),
                      "distance_median": float(np.median([d["distance"] for d in found])) if found else None}
        print(f"{m} ({SOURCE_OF[m]}): {summary[m]}", flush=True)
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"library_split": args.library_split, "library_heads": len(library), "resolution": args.resolution,
                   "creatures": len(uuids), "max_distance": args.max_distance, "summary": summary, "donors": donors},
                  f, indent=1, ensure_ascii=False)
    print(f"-> {args.out}.npz", flush=True)

if __name__ == "__main__":
    main()

"""
Head of the chimeras alone (reports/État de l'art fusion des têtes.md, option M), on the recipes of the direct blend plate
(scripts/field_blend_plates.py): for each couple and weight, the points of the child nearest to its head bones are
compared with the head of each parent brought rigidly onto the child's head bone. Writes the perceived head share of each
parent, the number of lumps of the head, the share of its surface standing where the parents firmly disagree (threshold
surface of the blend), and a zoomed plate of the heads seen from the side and from the front.

Usage: python scripts/head_plates.py --out build/local_heads/heads [--regenerate 0.3] [--regenerate-head 0.1,0.3 --neck-band 0,0.03]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml

_device = "cuda" if torch.cuda.is_available() else "cpu"
VARIANTS = {             # options of pipeline.head_blend.child_head_codes for each --anchor-variants name
    "base": {},
    "keep": {"latents": "keep"},
    "balanced": {"pairing": "balanced"},
    "heavier": {"codes_from": "heavier"},
    "all": {"latents": "keep", "pairing": "balanced", "codes_from": "heavier"},
    "weighted": {"counts": "weighted"},
    "weighted_balanced": {"counts": "weighted", "pairing": "balanced"},
}
EXCLUDED = {             # couples whose head zone (pipeline.head_measure) is wrong for a parent, with the reason
    # reviewed on scripts/head_zone_sheet.py, 2026-11-12
    ("ad497d63-d42a-5ebf-bf68-0d02273ca768", "60d8d0b6-0d9b-5609-996c-a258fec972f0"): "fish rig without a skull bone: its head is the jaw alone, the giraffe's zone takes half its neck",
    ("cd9dfd37-6ce2-55dd-91b3-51cf989a3b6c", "9845fc9f-e153-52fd-aaf5-ce034e21022a"): "head zone is the whole of both parents",
    ("054774fa-50db-55de-bf93-a77fa2fe302d", "12456bf3-91a2-52b5-9237-a5a5ecb7078c"): "ghost: its head bones cover a sliver of a body that is all head",
    ("a7752c05-8d54-5b40-85b9-5a6712426edd", "9845fc9f-e153-52fd-aaf5-ce034e21022a"): "head zone is the whole of both parents",
    ("9f522fea-cd29-5f6d-9e32-4c0246f10794", "bf56efa4-714d-50f4-9b76-f34a88baf269"): "fish: the zone falls on the tail fin",
    ("091d77cc-9999-5fe7-be9f-9f78a7f2d430", "b7540e85-fcd2-5491-8619-1a425df5c7eb"): "head zone is the whole of both parents (one is a door)",
    ("2957e37e7f6a40809717f79033d824d3", "cd9dfd37-6ce2-55dd-91b3-51cf989a3b6c"): "slender fish: the zone is a patch in the middle of the body",
    ("56d8e388-0adc-5b3f-ad88-d5872601ab46", "12456bf3-91a2-52b5-9237-a5a5ecb7078c"): "bird with spread wings: the zone takes the spine and both wings",
    ("6da289b9-b4b1-5d82-adee-dad7feb06ae6", "6e6920f4-4291-5bd6-9259-dbab3e770683"): "head zone is the whole of both parents",
    ("15c0af15-d8ff-5473-97d0-ce9b3bb42da9", "00a334ed-f9cb-53e0-914e-e8766bc9a924"): "upright body: the zone is a patch at its bottom",
    ("9e47c14f-ea6a-56d7-a051-3b6082012ec1", "8afe1744-2a6e-5996-a199-2d522ad40236"): "the zone of the second parent is a speck inside its body",
    ("4cc793bb-bc2e-5907-a890-3d4272d13d9f", "965a5617-b104-598c-8397-7044e3e7b06d"): "head zone is the whole of both parents",
    ("6c305cf7-54f3-561d-93de-3fe5ef85259c", "756c18bd-dbaf-5c90-af80-8f863c93866a"): "the zone of the standing parent runs down its whole front",
    ("fceab35a-0cec-5641-acc0-c75c9d3f869e", "bf56efa4-714d-50f4-9b76-f34a88baf269"): "first parent: head zone holds no point",
    ("a07d4829-8c2c-5c33-9660-81bc82de18bc", "e9ecb290-7f3c-5ef5-93fb-531c341d79bc"): "head zone is the whole of both parents",
    ("cc2b1f62-15c8-5df6-a31a-4f47ad988e04", "a1056611-f246-5b76-ba83-db41c8f365fc"): "second parent: the zone is a speck under a head that is most of the body",
    ("d4b2996f-77c2-55de-bf7d-6bb1e1b5a554", "6c305cf7-54f3-561d-93de-3fe5ef85259c"): "second parent: the zone is the tip of a spike, not a head",
    ("6c305cf7-54f3-561d-93de-3fe5ef85259c", "8afe1744-2a6e-5996-a199-2d522ad40236"): "neither parent has a readable head zone (a spike tip, a speck inside the body)",
    ("d4b2996f-77c2-55de-bf7d-6bb1e1b5a554", "12456bf3-91a2-52b5-9237-a5a5ecb7078c"): "ghost: its head bones cover a sliver of a body that is all head",
    ("8afe1744-2a6e-5996-a199-2d522ad40236", "667683c9-eb91-5a3f-a602-63487d3c5518"): "head zone is the whole of both parents",
    ("4cc793bb-bc2e-5907-a890-3d4272d13d9f", "8ee96c8c-0b7c-557f-862b-13438b38618f"): "the zone takes the whole upper body of the first parent and one wing of the bird",
    ("a1d247a6-d2a0-5761-b12e-a63e5b26c352", "92be5615-82a0-5424-b4c0-6cd522a5d8a7"): "head zone is the whole of both parents",
    ("b7540e85-fcd2-5491-8619-1a425df5c7eb", "60d8d0b6-0d9b-5609-996c-a258fec972f0"): "head zone is the whole of both parents (one is a door)",
    ("d9affcfc-5ae3-5e93-a476-8e461c13eb27", "606d4e1580fe44a78beb7e9d7fbeae59"): "elephant: the zone holds almost none of its head",
    ("12456bf3-91a2-52b5-9237-a5a5ecb7078c", "0c593bb7-8bef-5172-b23b-4fba58d408b3"): "ghost: its head bones cover a sliver of a body that is all head",
    ("cc2b1f62-15c8-5df6-a31a-4f47ad988e04", "6da289b9-b4b1-5d82-adee-dad7feb06ae6"): "head zone is the whole of both parents",
}

REVIEWED_EXTRA = 9       # the random couples kept after the review of their head zones (seed 0)


def head_couples(known: list, groups: dict, hand: list, extra: int = 0, excluded: dict = None, seed: int = 0) -> list:
    """
    Couples measured: the hand-picked ones (hand: (uuid, uuid, ...)) whose two parents have fields, then extra random
    animal x animal couples, each pair once, none of them excluded (excluded: {(uuid, uuid): reason}, either order).
    """
    excluded = EXCLUDED if excluded is None else excluded
    banned = {frozenset(c) for c in excluded}
    picked = [(a, b) for a, b, *_ in hand if a in known and b in known and frozenset((a, b)) not in banned]
    animals = sorted(u for u in known if groups[u] == "animal")
    rng = np.random.default_rng(seed)
    seen = {frozenset(c) for c in picked}
    target = len(picked) + extra
    for _ in range(100 * max(extra, 1)):
        if len(picked) >= target or len(animals) < 2:
            break
        a, b = (str(u) for u in rng.choice(animals, 2, replace=False))
        if frozenset((a, b)) not in seen | banned:
            seen.add(frozenset((a, b)))
            picked.append((a, b))
    return picked


SHARE_POINTS = 4096          # head points kept for the Chamfer distances
PIECE_POINTS = 1024          # head points the lumps are counted on: the count must not depend on how dense a cloud is
NECK_MEASURE = 0.05          # neck band (data units) joined to the head when its lumps are counted with the neck
NECK_CONTEXT = 0.15          # band (data units) of the neck counted with the head, through which the surface may join their lumps
CONTEXT_POINTS = 4096        # points of that band the lumps are joined on


def _subsample(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(points) <= n:
        return points
    return points[np.random.default_rng(seed).choice(len(points), n, replace=False)]


def head_row(child_cloud, child, union, head, segment, parent_heads, parent_fns):
    """Measures of one child's head: perceived shares, Chamfer distances, lumps, threshold share; None without a head."""
    from pipeline.field_blend import warp_to_parent
    from pipeline.head_measure import head_points, pieces, segment_transform, threshold_share
    from scripts.chimera_n_plates import perceived_shares
    from scripts.parts_plates import chamfer
    if child_cloud is None:
        return None, None
    pts = head_points(child_cloud, child.joints, child.parents, head)
    if len(pts) < 10:
        return None, pts
    attach, tip = segment
    moved = [segment_transform(ph, union.pos[i][attach], union.pos[i][tip], child.joints[attach], child.joints[tip])
             for i, ph in enumerate(parent_heads)]
    gen = torch.from_numpy(_subsample(pts, SHARE_POINTS)).to(_device)
    refs = [torch.from_numpy(_subsample(m, SHARE_POINTS)).float().to(_device) for m in moved]
    row = {"head_points": int(len(pts)), "shares": perceived_shares(gen, refs).round(3).tolist(),
           "chamfer": [round(chamfer(gen, r), 4) for r in refs], "pieces": pieces(_subsample(pts, PIECE_POINTS))}
    if parent_fns is not None:
        q = torch.from_numpy(pts).float().to(_device)
        joints = torch.as_tensor(child.joints, dtype=torch.float32, device=_device)
        parents = torch.as_tensor(child.parents, dtype=torch.long, device=_device)
        logits = []
        for i, fn in enumerate(parent_fns):
            warped, bone = warp_to_parent(q, joints, parents, torch.as_tensor(union.pos[i], dtype=torch.float32, device=_device))
            active = torch.as_tensor(union.role[i] != 0, device=_device)[bone]
            with torch.no_grad():
                value = fn(warped).float()
            logits.append(torch.where(active, value, torch.zeros_like(value)).cpu().numpy())
        row["threshold_share"] = round(threshold_share(np.stack(logits)), 4)
    return row, pts


def neck_pieces(cloud: np.ndarray, child, head: np.ndarray) -> int:
    """
    Lumps of the head with its neck, a head torn from its neck counting apart (report on sharp heads, §40). The neck is
    the points of the bone the head hangs from closer than NECK_CONTEXT to the head: points of other bones near the head
    (a jaw against a leg) are the body, not the neck, and which ones the old band caught depended on the union rig.
    Two lumps are one when the surface joins them within NECK_CONTEXT of the head, whatever its bones: a narrow band
    sliced a whole neck into strips.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from pipeline.field_blend import _nearest_bone
    from pipeline.head_measure import LINK, MIN_PIECE
    head = np.asarray(head, bool)
    if not head.any() or len(cloud) < 10:
        return 0
    bone = _nearest_bone(torch.as_tensor(cloud, dtype=torch.float32), torch.as_tensor(child.joints, dtype=torch.float32),
                         torch.as_tensor(child.parents, dtype=torch.long))[0].numpy()
    on_head = head[bone]
    if not on_head.any():
        return 0
    distance = np.full(len(cloud), np.inf)
    distance[~on_head] = cKDTree(cloud[on_head]).query(cloud[~on_head], distance_upper_bound=NECK_CONTEXT)[0]
    distance[on_head] = 0.0
    attach = int(child.parents[int(np.flatnonzero(head)[0])])
    counted = on_head | ((bone == attach) & (distance < NECK_CONTEXT)) if attach >= 0 else on_head
    context = np.flatnonzero(distance < NECK_CONTEXT)
    context = _subsample(context, CONTEXT_POINTS)
    pts, mine = cloud[context], counted[context]
    if mine.sum() < 10:
        return int(mine.sum() > 0)
    tree = cKDTree(pts)
    spacing = max(float(np.median(tree.query(pts, k=2)[0][:, 1])), 1e-9)
    pairs = tree.query_pairs(LINK * spacing, output_type="ndarray")
    labels = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2),
                                  directed=False)[1]
    sizes = np.bincount(labels[mine])
    return int((sizes >= MIN_PIECE * mine.sum()).sum())


from pipeline.face_pass import dominant_parent    # noqa: E402  (kept importable from here)


def anchor_set(field, skel, union, i: int, head: np.ndarray) -> dict:
    """The anchors of parent i's head (pipeline.head_blend.head_anchor_set), with the child joint holding each of its
    joints; the field's rig must be the parent's skeleton, joint for joint."""
    from data.axl.chimera import MEMBER
    from pipeline.head_blend import head_anchor_set
    from pipeline.head_measure import parent_head_joints
    _, _, codes, a = field
    joints = a[2][0].cpu().numpy()
    assert len(joints) == len(skel.joints) and np.allclose(joints, skel.joints, atol=1e-4), "field rig differs from the skeleton"
    found = head_anchor_set(codes, a[2], a[3], a[4], parent_head_joints(union, i, head, skel.parents))
    holder = np.full(len(skel.joints), -1)
    for k in np.flatnonzero((union.origin[i] >= 0) & (union.role[i] == MEMBER)):
        holder[union.origin[i][k]] = k
    found["holder"] = holder
    return found


def anchor_logit(model, sets: list, child, union, head: np.ndarray, segment: tuple, blend_fn, parent_fields: list,
                 parent_heads: list, variant: dict = None):
    """
    Logit function of the child: queries whose nearest bone is a head bone read the soft maximum (the decoder's own
    rule over neighbour joints) of the head decoded from the matched anchors (pipeline.head_blend.child_head_codes) and
    the direct blend of the parents' fields without their head joints (a neck shapes the head too); the other queries
    read the direct blend blend_fn.
    """
    from pipeline.field_blend import _nearest_bone, blended_logit
    from pipeline.head_blend import child_head_codes
    attach, tip = segment
    top = int(np.flatnonzero(head)[0])
    w = np.asarray(child.weights[child.part[top]], np.float64)
    w = w / w.sum()
    from data.axl.chimera import MEMBER
    member = ((union.role == MEMBER) & (w[:, None] > 0)).any(0)          # carriers only stand where a member hangs
    present = (child.presence > 0) & member
    mask = head & present
    codes, head_frames = child_head_codes(sets, w, [(union.pos[i][attach], union.pos[i][tip]) for i in range(len(sets))],
                             (child.joints[attach], child.joints[tip]), child.joints, child.parents, mask,
                             [s["holder"] for s in sets], empty_code=model.empty_code, frame_mask=present, with_frames=True,
                                          **(variant or {}))
    joints = torch.as_tensor(child.joints, dtype=torch.float32, device=_device)
    parents = torch.as_tensor(child.parents, dtype=torch.long, device=_device)
    head_mask = torch.as_tensor(mask, device=_device)
    frames = torch.as_tensor(present, device=_device)
    in_head = torch.as_tensor(head, device=_device)
    headless = []
    t = model.temperature

    def soft_max_over(near, logit, keep):
        """t logsumexp(logit / t) over the neighbours keep (near (B,Q,k) -> bool), MASKED-like where none is kept."""
        logit = torch.where(keep(near), logit, torch.full_like(logit, -1e4))
        return t * torch.logsumexp(logit / t, dim=-1)

    for (_, _, c, a), ph in zip(parent_fields, parent_heads):
        out_head = ~torch.as_tensor(ph, device=_device)
        headless.append(lambda q, c=c, a=a, out_head=out_head: soft_max_over(
            *model.neighbour_logits(c, a[2], a[3], a[4], q.to(_device)[None]), lambda n: out_head[n])[0])

    def fn(q):
        q = q.to(_device)
        out = blend_fn(q)
        bone, _ = _nearest_bone(q, joints, parents)
        on = in_head[bone]
        if on.any():
            near, logit = model.neighbour_logits(codes, joints[None], parents[None], frames[None], q[on][None],
                                                 frames=head_frames)
            inner = soft_max_over(near, logit, lambda n: head_mask[n])[0].to(out.dtype)
            outer = blended_logit(headless, q[on], child, union).to(out.dtype)
            out[on] = t * torch.logaddexp(inner / t, outer / t)
        return out
    return fn


def regenerated_head(fm, body_ds, indices: list, child, weights, start: np.ndarray, head: np.ndarray, t0: float,
                     neck_band: float, device: str) -> tuple:
    """
    The direct blend start (N,3) whose head alone (pipeline.head_measure.head_mask, with its neck band) is noised to t0
    and redrawn by the body model on the fused rig, the body staying the start's: (child cloud, mask, body_moved), the
    largest move of an unmasked point, 0.0 when the body is untouched. Without head points, the start, unsampled.
    """
    from pipeline.head_measure import head_mask
    from scripts.field_blend_plates import regenerated_child
    mask = head_mask(start, child.joints, child.parents, head, neck_band=neck_band)
    if not mask.any():
        return start, mask, 0.0
    regen = regenerated_child(fm, body_ds, indices, child, weights, start, t0, 0, device, regenerate=mask)
    moved = float(np.abs(regen[~mask] - start[~mask]).max()) if (~mask).any() else 0.0
    return regen, mask, moved


def _draw_heads(rows: list, path: str) -> None:
    """Two lines per couple, side (x, y) then front (z, y): the parents' heads, then the children's."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    width = max(len(r) for r in rows)
    fig, axes = plt.subplots(2 * len(rows), width, figsize=(2.0 * width, 2.0 * 2 * len(rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, row in enumerate(rows):
        for c, (title, pts) in enumerate(row):
            for v, (a, b) in enumerate(((0, 1), (2, 1))):
                ax = axes[2 * r + v, c]
                if v == 0:
                    ax.set_title(title, fontsize=7)
                if pts is not None and len(pts):
                    ax.scatter(pts[:, a], pts[:, b], s=0.3 * max(1.0, 4000 / len(pts)), c="k", linewidths=0)
                    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fields_trial14.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fields_trial14/model_epoch_080.pt")
    parser.add_argument("--couples-fields", default="data/cache/axl_fields_couples")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--points", type=int, default=32768, help="surface points of each parent and child")
    parser.add_argument("--refine", type=int, default=50)
    parser.add_argument("--refine-prior", type=float, default=1.0)
    parser.add_argument("--regenerate", default=None, help="t0 values, comma separated: also measures the children "
                        "regenerated by the body model from t0 (SDEdit)")
    parser.add_argument("--regenerate-head", default=None, help="t0 values, comma separated: also measures the children "
                        "whose head alone is redrawn by the body model from t0, the body kept (masked SDEdit)")
    parser.add_argument("--neck-band", default="0,0.03", help="neck bands of --regenerate-head, comma separated (data units)")
    parser.add_argument("--body-config", default="configs/appendage_config.yaml")
    parser.add_argument("--body-checkpoint", default="checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt")
    parser.add_argument("--extra-couples", type=int, default=REVIEWED_EXTRA, help="random animal couples added to the "
                        "hand-picked ones (the default: those whose head zones were reviewed)")
    parser.add_argument("--seed", type=int, default=0, help="draw of the extra couples")
    parser.add_argument("--only", default=None, help="comma separated uuid prefixes of first parents: only these couples")
    parser.add_argument("--couples", type=int, default=None, help="only the first couples (a quick check)")
    parser.add_argument("--anchors", action="store_true", help="also measures the children whose head is decoded from "
                        "the matched anchors of the parents' heads (pipeline.head_blend)")
    parser.add_argument("--face-pass", default=None, help="neck bands (data units), comma separated: also measures the "
                        "children whose head is the dominant parent's, pasted on the direct blend (pipeline.face_pass.paste_head)")
    parser.add_argument("--face-field", default=None, help="field, own or both, comma separated: also measures the children "
                        "whose head bones read the dominant parent's field alone, the rest the direct blend "
                        "(pipeline.face_pass.face_logit), on the child's head bones (field), the dominant parent's (own), or "
                        "the dominant parent's without the head bones it lacks (detached, pipeline.face_pass.detach_other_head)")
    parser.add_argument("--face-cut", default="child", help="cuts of --face-pass, comma separated: child (the parent's "
                        "points in the child's head zone, after the move) or parent (its own head zone, before the move)")
    parser.add_argument("--anchor-variants", default="base", help="comma separated names of VARIANTS measured with --anchors")
    parser.add_argument("--anchor-reencode", action="store_true", help="with --anchors, also measures each anchor child "
                        "read back by the fields encoder on the child's rig (pipeline.field_blend.reprojected_logit): the "
                        "encoder only knows real surfaces, which may bring mixed anchor latents back to ones the decoder knows")
    parser.add_argument("--weights", default=None, help="weights of the first parent, comma separated (default: the plates')")
    parser.add_argument("--out", required=True, help="prefix of the .png and .json outputs")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    from data.axl.chimera import ABSENT
    from data.axl.chimera_n import fuse_n, union_skeleton
    from data.axl.fields_dataset import FieldDataset, collate_fields
    from models.bone_fields import refine_codes
    from pipeline.field_blend import blended_logit
    from pipeline.head_measure import head_points, head_segment, head_zone, parent_head_joints, pieces
    from scripts.chimera_plates import COUPLES, skeleton_of
    from scripts.eval_fields import field_surface
    from scripts.field_blend_plates import PLATE_WEIGHTS, regenerated_child
    from scripts.train_fields import build_model
    model = build_model(cfg).to(_device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    sets = [FieldDataset(folder, d["cache_dir"], "test", num_surface=d["num_surface"]) for folder in (d["fields_dir"], args.couples_fields)]
    ds = sets[0].axl
    position = {items.uuid(n): (items, n) for items in sets for n in range(len(items))}
    index = {str(u): k for k, u in enumerate(ds.uuids)}
    groups = {u: str(ds.groups[index[u]]) for u in position}
    couples = head_couples(sorted(position), groups, COUPLES, extra=args.extra_couples, seed=args.seed)
    couples = couples[:args.couples] if args.couples else couples
    if args.only:
        couples = [c for c in couples if any(c[0].startswith(p) for p in args.only.split(","))]
    chunk = 65536 // max(model.anchors // 4, 1)
    starts = [float(x) for x in args.regenerate.split(",")] if args.regenerate else []
    head_starts = [float(x) for x in args.regenerate_head.split(",")] if args.regenerate_head else []
    bands = [float(x) for x in args.neck_band.split(",")]
    head_settings = [(t0, b) for t0 in head_starts for b in bands]
    face_bands = [(cut, float(x)) for cut in args.face_cut.split(",") for x in args.face_pass.split(",")] if args.face_pass else []
    if starts or head_settings:
        from data.axl.dataset import AXLDataset
        from scripts.evaluate_axl import load_flow
        with open(args.body_config, encoding="utf-8") as f:
            body_cfg = yaml.safe_load(f)
        b = body_cfg["data"]
        body_ds = AXLDataset(b["cache_dir"], "test", num_points=8192, augment=False, appendages=b.get("appendages", False),
                             oversample=b.get("oversample", 1.0))
        body_index = {str(u): k for k, u in enumerate(body_ds.uuids)}
        fm = load_flow(body_cfg, args.body_checkpoint, _device)
    fields = {}

    def field_of(uuid):
        """(logit function of the parent, its surface cloud, its codes, its batch (surface, owners, joints, parents, mask))."""
        if uuid not in fields:
            items, n = position[uuid]
            np.random.seed(n)
            batch = collate_fields([items[n]])
            a = [batch[k].to(_device) for k in ("surface", "owners", "joints", "parents", "joint_mask")]
            s, k, _ = items.items[n]
            query = torch.from_numpy(items._rows(s, k, "query").astype(np.float32))[None].to(_device)
            occ = torch.from_numpy(items._rows(s, k, "occ").astype(bool))[None].to(_device)
            with torch.no_grad():
                codes = refine_codes(model, model.encode(*a), a[2], a[3], a[4], query, occ, args.refine, prior=args.refine_prior)
            fn = lambda q, c=codes, a=a: model.decode(c, a[2], a[3], a[4], q.to(_device)[None])[0]
            with torch.no_grad():
                cloud = field_surface(fn, a[2][0].cpu(), a[3][0].cpu(), args.resolution, num_points=args.points,
                                      rng=np.random.default_rng(n), chunk=chunk)
            fields[uuid] = (fn, cloud, codes, a)
        return fields[uuid]

    plate, measures, saved = [], [], {}
    plate_weights = [float(x) for x in args.weights.split(",")] if args.weights else PLATE_WEIGHTS
    for uuids in couples:
        key = "-".join(u[:8] for u in uuids)       # npz keys: two couples may share a first parent (report §41)
        skeletons = [skeleton_of(ds, index[u]) for u in uuids]
        union = union_skeleton(skeletons)
        head = head_zone(union, skeletons)
        segment = head_segment(union, head)
        parent_fields = [field_of(u) for u in uuids]
        if segment is None or any(f[1] is None for f in parent_fields):
            print(uuids[0][:8], "skipped: head is the root or a parent has no surface", flush=True)
            continue
        paired = all(union.role[i][segment[0]] != ABSENT and union.role[i][segment[1]] != ABSENT for i in range(len(uuids)))
        parent_heads = [head_points(f[1], s.joints, s.parents, parent_head_joints(union, i, head, s.parents))
                        for i, (f, s) in enumerate(zip(parent_fields, skeletons))]
        row = [(f"parent {u[:8]}", ph) for u, ph in zip(uuids, parent_heads)]
        saved.update({f"{key}_parent{i}": ph for i, ph in enumerate(parent_heads)})
        regen_rows = {t0: [("", None) for _ in uuids] for t0 in starts}
        head_rows = {hs: [("", None) for _ in uuids] for hs in head_settings}
        variants = args.anchor_variants.split(",") if args.anchors else []
        variants = variants + [f"{v} reencoded" for v in variants] if args.anchor_reencode else variants
        anchor_rows = {v: [("", None) for _ in uuids] for v in variants}
        face_rows = {fb: [("", None) for _ in uuids] for fb in face_bands}
        field_rows = {name: [("", None) for _ in uuids] for name in ("face field", "face field own", "face field detached")}
        own_heads = [parent_head_joints(union, i, head, s.parents) for i, s in enumerate(skeletons)]
        if args.anchors:
            anchor_sets = [anchor_set(f, s, union, i, head) for i, (f, s) in enumerate(zip(parent_fields, skeletons))]
            head_masks = [parent_head_joints(union, i, head, s.parents) for i, s in enumerate(skeletons)]
        base = {"uuids": list(uuids), "head_paired": bool(paired), "parent_pieces": [pieces(_subsample(ph, PIECE_POINTS)) for ph in parent_heads],
                "parent_head_points": [int(len(ph)) for ph in parent_heads]}
        for w in [(x, 1 - x) for x in plate_weights]:
            child = fuse_n(skeletons, w, seed=0, union=union)
            fn = lambda q, child=child: blended_logit([f[0] for f in parent_fields], q.to(_device), child, union)
            with torch.no_grad():
                cloud = field_surface(fn, torch.from_numpy(child.joints.astype(np.float32)),
                                      torch.from_numpy(child.parents.astype(np.int64)), args.resolution,
                                      num_points=args.points, rng=np.random.default_rng(0), chunk=chunk)
            label = " / ".join(f"{round(100 * x)}" for x in w)
            found, pts = head_row(cloud, child, union, head, segment, parent_heads, [f[0] for f in parent_fields])
            row.append((label, pts))
            if pts is not None:
                saved[f"{key}_{label.replace(' / ', '-')}_direct"] = pts
            if found:
                found["neck_pieces"] = neck_pieces(cloud, child, head)
            measures.append(dict(base, weights=list(w), method="direct", **(found or {"missing": True})))
            print(uuids[0][:8], label, found, flush=True)
            for cut, fb in face_bands:
                from pipeline.face_pass import paste_head
                i = dominant_parent(child, head)
                pasted = None
                if cloud is not None:
                    s = skeletons[i]
                    pasted = paste_head(cloud, child.joints, child.parents, head, parent_fields[i][1], s.joints, s.parents,
                                        own_heads[i], (union.pos[i][segment[0]], union.pos[i][segment[1]]),
                                        (child.joints[segment[0]], child.joints[segment[1]]), neck_band=fb, cut=cut)
                found, pts = head_row(pasted, child, union, head, segment, parent_heads, None)
                if found:
                    found["neck_pieces"] = neck_pieces(pasted, child, head)
                face_rows[(cut, fb)].append((f"{label} face {cut} {fb:g}", pts))
                if pts is not None:
                    saved[f"{key}_{label.replace(' / ', '-')}_face_{cut}{fb:g}"] = pts
                measures.append(dict(base, weights=list(w), method=f"face pass {cut} {fb:g}", dominant=i, **(found or {"missing": True})))
                print(uuids[0][:8], label, f"face pass {cut} {fb:g}", found, flush=True)
            for v in (v for v in variants if not v.endswith(" reencoded")):
                head_fn = anchor_logit(model, anchor_sets, child, union, head, segment, fn, parent_fields, head_masks, VARIANTS[v])
                with torch.no_grad():
                    mixed = field_surface(head_fn, torch.from_numpy(child.joints.astype(np.float32)),
                                          torch.from_numpy(child.parents.astype(np.int64)), args.resolution,
                                          num_points=args.points, rng=np.random.default_rng(0), chunk=chunk)
                found, pts = head_row(mixed, child, union, head, segment, parent_heads, None)
                if found:
                    found["neck_pieces"] = neck_pieces(mixed, child, head)
                anchor_rows[v].append((f"{label} {v}", pts))
                if pts is not None:
                    saved[f"{key}_{label.replace(' / ', '-')}_anchors_{v}"] = pts
                measures.append(dict(base, weights=list(w), method=f"anchors {v}", **(found or {"missing": True})))
                print(uuids[0][:8], label, "anchors", v, found, flush=True)
                if args.anchor_reencode:
                    from pipeline.field_blend import reprojected_logit
                    read = None
                    if mixed is not None:
                        cj = torch.from_numpy(child.joints.astype(np.float32))
                        cp = torch.from_numpy(child.parents.astype(np.int64))
                        with torch.no_grad():
                            back = reprojected_logit(model, torch.from_numpy(np.asarray(mixed, np.float32)).to(_device),
                                                     cj.to(_device), cp.to(_device))
                            read = field_surface(back, cj, cp, args.resolution, num_points=args.points,
                                                 rng=np.random.default_rng(0), chunk=chunk)
                    found, pts = head_row(read, child, union, head, segment, parent_heads, None)
                    if found:
                        found["neck_pieces"] = neck_pieces(read, child, head)
                    anchor_rows[f"{v} reencoded"].append((f"{label} {v} reencoded", pts))
                    if pts is not None:
                        saved[f"{key}_{label.replace(' / ', '-')}_anchors_{v}_reencoded"] = pts
                    measures.append(dict(base, weights=list(w), method=f"anchors {v} reencoded", **(found or {"missing": True})))
                    print(uuids[0][:8], label, "anchors", v, "reencoded", found, flush=True)
            if args.face_field:
                from pipeline.face_pass import detach_other_head, face_logit, own_head_skeleton
                i = dominant_parent(child, head)
                kids = {"field": ("face field", lambda: child),
                        "own": ("face field own", lambda: own_head_skeleton(child, union, head, i, segment)),
                        "detached": ("face field detached", lambda: detach_other_head(
                            own_head_skeleton(child, union, head, i, segment), union, head, i))}
                for name, make in (kids[v] for v in args.face_field.split(",")):
                    kid = make()
                    kid_blend = lambda q, kid=kid: blended_logit([f[0] for f in parent_fields], q.to(_device), kid, union)
                    head_fn = face_logit([f[0] for f in parent_fields], kid, union, head, i, kid_blend)
                    with torch.no_grad():
                        faced = field_surface(head_fn, torch.from_numpy(kid.joints.astype(np.float32)),
                                              torch.from_numpy(kid.parents.astype(np.int64)), args.resolution,
                                              num_points=args.points, rng=np.random.default_rng(0), chunk=chunk)
                    found, pts = head_row(faced, kid, union, head, segment, parent_heads, None)
                    if found:
                        found["neck_pieces"] = neck_pieces(faced, kid, head)
                    field_rows[name].append((f"{label} {name}", pts))
                    if pts is not None:
                        saved[f"{key}_{label.replace(' / ', '-')}_{name.replace(' ', '_')}"] = pts
                    measures.append(dict(base, weights=list(w), method=name, dominant=i, **(found or {"missing": True})))
                    print(uuids[0][:8], label, name, found, flush=True)
            for t0 in starts:
                regen = None
                if cloud is not None:
                    with torch.no_grad():
                        regen = regenerated_child(fm, body_ds, [body_index[u] for u in uuids], child, w,
                                                  cloud[np.random.default_rng(0).choice(len(cloud), 8192, replace=False)],
                                                  t0, 0, _device)
                found, pts = head_row(regen, child, union, head, segment, parent_heads, None)
                regen_rows[t0].append((f"{label} t0 {t0:g}", pts))
                if pts is not None:
                    saved[f"{key}_{label.replace(' / ', '-')}_sdedit{t0:g}"] = pts
                measures.append(dict(base, weights=list(w), method=f"sdedit {t0:g}", **(found or {"missing": True})))
                print(uuids[0][:8], label, f"t0 {t0:g}", found, flush=True)
            if head_settings:
                small = None if cloud is None else cloud[np.random.default_rng(0).choice(len(cloud), 8192, replace=False)]
            for t0, b in head_settings:
                regen, moved = None, None
                if small is not None:
                    with torch.no_grad():
                        regen, _, moved = regenerated_head(fm, body_ds, [body_index[u] for u in uuids], child, w, small,
                                                           head, t0, b, _device)
                found, pts = head_row(regen, child, union, head, segment, parent_heads, None)
                head_rows[(t0, b)].append((f"{label} head t0 {t0:g} band {b:g}", pts))
                if pts is not None:
                    saved[f"{key}_{label.replace(' / ', '-')}_sdeditHead{t0:g}b{b:g}"] = pts
                measures.append(dict(base, weights=list(w), method=f"sdedit-head {t0:g} band {b:g}", body_moved=moved,
                                     **(found or {"missing": True})))
                print(uuids[0][:8], label, f"head t0 {t0:g} band {b:g}", found, f"body moved {moved}", flush=True)
        plate.append(row)
        plate.extend(anchor_rows[v] for v in variants)
        plate.extend(face_rows[fb] for fb in face_bands)
        if args.face_field:
            plate.extend(r for r in field_rows.values() if len(r) > len(uuids))
        plate.extend(regen_rows[t0] for t0 in starts)
        plate.extend(head_rows[hs] for hs in head_settings)
        _draw_heads(plate, f"{args.out}.png")
    np.savez_compressed(f"{args.out}_heads.npz", **saved)
    summary = {}
    for method in sorted({m["method"] for m in measures}):
        rows = [m for m in measures if m["method"] == method and "shares" in m]
        weights = np.array([x for m in rows for x in m["weights"]])
        shares = np.array([x for m in rows for x in m["shares"]])
        ends = [m for m in rows if max(m["weights"]) == 1.0]
        summary[method] = {
            "children": len(rows),
            "missing": sum(1 for m in measures if m["method"] == method and "shares" not in m),
            "head_share_correlation": float(np.corrcoef(weights, shares)[0, 1]) if len(rows) > 1 else None,
            "control_share": float(np.mean([m["shares"][int(np.argmax(m["weights"]))] for m in ends])) if ends else None,
            "one_piece": f"{sum(m['pieces'] == 1 for m in rows)}/{len(rows)}",
            "mean_pieces": float(np.mean([m["pieces"] for m in rows])) if rows else None,
            "mixed_threshold_share": float(np.mean([m["threshold_share"] for m in rows if "threshold_share" in m and max(m["weights"]) < 1]))
            if any("threshold_share" in m for m in rows) else None,
            "max_body_moved": max((m["body_moved"] for m in measures if m["method"] == method and m.get("body_moved") is not None),
                                  default=None),
            "mean_neck_pieces": float(np.mean([m["neck_pieces"] for m in rows if "neck_pieces" in m]))
            if any("neck_pieces" in m for m in rows) else None,
            "parent_mean_pieces": float(np.mean([x for m in rows for x in m["parent_pieces"]])) if rows else None,
        }
    with open(f"{args.out}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "measures": measures}, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()

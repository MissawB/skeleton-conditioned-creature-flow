"""
Head of a two-parent chimera decoded from matched anchors (reports/État de l'art fusion des têtes.md, option A): the
surface-anchored latents of each parent's head joints (models.bone_fields) are brought rigidly onto the child's head
bone, every anchor is paired with the nearest anchor of the other head, and the child reads one set of anchors
interpolated between the pairs instead of the mean of two fields. A feature of one head moves towards its partner as
its parent's weight falls, rather than standing at a threshold of the mean; a small head is matched against the big
one rather than drowned inside it. Outside the head the direct blend (pipeline.field_blend) is kept.
"""
import numpy as np
import torch

from models.bone_fields import FAR_ANCHOR, joint_frames
from pipeline.head_measure import segment_rotation, segment_transform


def anchors_to_world(position: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor, joint_mask: torch.Tensor):
    """(J,A,3) anchor positions in each joint's frame (models.bone_fields) -> (J,A,3) world positions, NaN where missing."""
    origin, rot, scale = joint_frames(joints[None], parents[None], joint_mask[None])
    world = origin[0][:, None] + torch.einsum("jia,jki->jka", rot[0], position * scale[0][:, None, None])
    return torch.where((position.abs() < FAR_ANCHOR / 2).all(-1, keepdim=True), world, torch.full_like(world, float("nan")))


def world_to_anchors(world: torch.Tensor, owner: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor,
                     joint_mask: torch.Tensor, slots: int = None, frames: tuple = None) -> tuple:
    """
    (positions (J,S,3), slot index of each anchor (M,)) of anchors at world positions (M,3) owned by joints owner (M,):
    each joint's anchors in its frame (frames: (origin (J,3), rotation (J,3,3), scale (J,)), by default the rig's own),
    missing slots at FAR_ANCHOR (never among a query's nearest).
    """
    J = len(joints)
    if frames is None:
        origin, rot, scale = (f[0] for f in joint_frames(joints[None], parents[None], joint_mask[None]))
    else:
        origin, rot, scale = frames
    local = torch.einsum("mij,mj->mi", rot[owner], world - origin[owner]) / scale[owner][:, None]
    counts = torch.bincount(owner, minlength=J)
    S = int(counts.max()) if slots is None else slots
    positions = torch.full((J, max(S, 1), 3), FAR_ANCHOR, dtype=world.dtype, device=world.device)
    slot = torch.zeros(len(owner), dtype=torch.long, device=world.device)
    seen = torch.zeros(J, dtype=torch.long, device=world.device)
    for m, j in enumerate(owner.tolist()):
        slot[m] = seen[j]
        seen[j] += 1
    positions[owner, slot] = local
    return positions, slot


def nearest_pairs(xa: np.ndarray, xb: np.ndarray) -> tuple:
    """Pairs (index in a, index in b): every anchor of a with its nearest in b, then every anchor of b with its nearest
    in a, so that neither head loses a feature whatever its size."""
    d = np.linalg.norm(xa[:, None] - xb[None], axis=-1)
    ia = np.concatenate([np.arange(len(xa)), d.argmin(0)])
    ib = np.concatenate([d.argmin(1), np.arange(len(xb))])
    side = np.concatenate([np.zeros(len(xa), int), np.ones(len(xb), int)])       # which head the pair comes from
    return ia, ib, side


def balanced_pairs(xa: np.ndarray, xb: np.ndarray) -> tuple:
    """
    Pairs as nearest_pairs, but balanced: the anchors of a are assigned to those of b at the least total distance,
    each anchor of b taking at most ceil(len(a) / len(b)) of them, and likewise from b to a. A small head's anchors
    share the big head out instead of all falling on its nearest anchors.
    """
    from scipy.optimize import linear_sum_assignment
    d = np.linalg.norm(xa[:, None] - xb[None], axis=-1)

    def assign(cost):
        reps = int(np.ceil(cost.shape[0] / cost.shape[1]))
        rows, cols = linear_sum_assignment(np.tile(cost, (1, reps)))
        partner = np.empty(cost.shape[0], int)
        partner[rows] = cols % cost.shape[1]
        return partner
    ia = np.concatenate([np.arange(len(xa)), assign(d.T)])
    ib = np.concatenate([assign(d), np.arange(len(xb))])
    side = np.concatenate([np.zeros(len(xa), int), np.ones(len(xb), int)])
    return ia, ib, side


def weighted_pick(x: np.ndarray, side: np.ndarray, w: np.ndarray, sizes: tuple) -> np.ndarray:
    """
    Indices of the pairs the child keeps (x: (P,3) interpolated positions, side: (P,) head each pair comes from):
    one head's worth of anchors, round(w0 * size0 + w1 * size1), taken from each side by its weight, each side's
    share spread over its pairs by farthest point sampling. Without it the bigger head brings most of the pairs
    whatever its weight, and a small head loses even as the heavier parent.
    """
    total = int(round(float(w[0]) * sizes[0] + float(w[1]) * sizes[1]))
    want = [int(round(float(w[0]) * total))]
    want.append(total - want[0])
    keep = []
    for s in (0, 1):
        idx = np.flatnonzero(side == s)
        n = min(want[s], len(idx))
        if n == len(idx):
            keep.append(idx)
            continue
        if n <= 0:
            continue
        chosen = [0]
        d = np.linalg.norm(x[idx] - x[idx[0]], axis=-1)
        for _ in range(n - 1):
            chosen.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(x[idx] - x[idx[chosen[-1]]], axis=-1))
        keep.append(idx[chosen])
    return np.concatenate(keep) if keep else np.zeros(0, int)


def head_anchor_set(codes, joints, parents, joint_mask, head: np.ndarray) -> dict:
    """The anchors of the head joints of one parent (codes: the model's (codes (1,J,C), (positions, latents))):
    world positions (M,3), latents (M,D), source joint (M,), and the joints' codes."""
    c, (position, latents) = codes
    world = anchors_to_world(position[0], joints[0], parents[0], joint_mask[0])
    keep = torch.as_tensor(head, device=world.device)[:, None] & torch.isfinite(world).all(-1)
    joint, slot = torch.nonzero(keep, as_tuple=True)
    frames = tuple(f[0] for f in joint_frames(joints, parents, joint_mask))
    return {"world": world[joint, slot], "latent": latents[0][joint, slot], "joint": joint, "code": c[0], "frames": frames}


def child_head_codes(sets: list, w: np.ndarray, segments: list, child_segment: tuple, child_joints: np.ndarray,
                     child_parents: np.ndarray, child_mask: np.ndarray, holder: list, empty_code=None,
                     frame_mask: np.ndarray = None, with_frames: bool = False, pairing: str = "nearest",
                     latents: str = "mix", codes_from: str = "mix", counts: str = "pairs") -> tuple:
    """
    (codes (1,K,C), (positions (1,K,S,3), latents (1,K,S,D))) of the child's head: the anchors of the two parents' heads
    (sets, from head_anchor_set) brought onto the child's head bone (segments: each parent's (attach, tip) positions,
    child_segment the child's), paired by nearest_pairs and interpolated with the weights w (2,). An anchor goes to the
    child joint holding its source joint (holder[i]: (J_i,) child joint of each joint of parent i, -1 if none), else to
    the nearest head joint; a parent at weight 0 brings no anchors, so the child at 100/0 reads its parent's anchors. A
    head joint holding no anchor gets empty_code (the model's code of a joint without points), when given. The anchors
    are put in the frames built from frame_mask (default child_mask), except that a head joint holding parents' joints
    takes their frames, turned as the head bone and mixed by the weights: a joint the fusion inserted above it must not
    change the head's scale. with_frames also returns these frames (batched), for the decoder's frames argument.
    Variants: pairing "balanced" (balanced_pairs) instead of "nearest"; latents "keep" (each anchor keeps the latent of
    its own head, only its position moves) instead of "mix"; codes_from "heavier" (each joint takes the code of the
    heavier parent holding anchors there) instead of "mix"; counts "weighted" (weighted_pick: one head's worth of
    anchors, each side by its weight) instead of "pairs" (one pair per anchor of each head).
    """
    device = sets[0]["world"].device
    moved = []
    for s, (a, b) in zip(sets, segments):
        x = segment_transform(s["world"].double().cpu().numpy(), a, b, *child_segment)
        moved.append(torch.as_tensor(x, dtype=torch.float32, device=device))
    ia, ib, side = (balanced_pairs if pairing == "balanced" else nearest_pairs)(moved[0].cpu().numpy(), moved[1].cpu().numpy())
    keep = np.isin(side, np.flatnonzero(np.asarray(w) > 0))
    ia, ib, side = ia[keep], ib[keep], side[keep]
    w0, w1 = float(w[0]), float(w[1])
    if counts == "weighted":
        x = (w0 * moved[0][ia] + w1 * moved[1][ib]).cpu().numpy()
        pick = weighted_pick(x, side, w, (len(moved[0]), len(moved[1])))
        ia, ib, side = ia[pick], ib[pick], side[pick]
    world = w0 * moved[0][ia] + w1 * moved[1][ib]
    if latents == "keep":
        own = torch.as_tensor(side, device=device)[:, None] == 0
        latent = torch.where(own, sets[0]["latent"][ia], sets[1]["latent"][ib])
    else:
        latent = w0 * sets[0]["latent"][ia] + w1 * sets[1]["latent"][ib]
    joints = torch.as_tensor(child_joints, dtype=torch.float32, device=device)
    parents = torch.as_tensor(child_parents, dtype=torch.long, device=device)
    mask = torch.as_tensor(child_mask, device=device)
    src = [torch.as_tensor(holder[0], device=device)[sets[0]["joint"][ia]], torch.as_tensor(holder[1], device=device)[sets[1]["joint"][ib]]]
    owner = torch.where(torch.as_tensor(side, device=device) == 0, src[0], src[1])
    owner = torch.where(owner >= 0, owner, -1)
    owner = torch.where(mask[owner.clamp(min=0)] & (owner >= 0), owner, -1)
    if (owner < 0).any():                      # no holder in the child's head: the nearest present head joint
        present = torch.nonzero(mask).flatten()
        lost = owner < 0
        owner[lost] = present[torch.cdist(world[lost], joints[present]).argmin(1)]
    built = mask if frame_mask is None else torch.as_tensor(frame_mask, device=device)
    origin, rot, scale = (f[0].clone() for f in joint_frames(joints[None], parents[None], built[None]))
    turns = [torch.as_tensor(segment_rotation(a, b, *child_segment), dtype=torch.float32, device=device) for a, b in segments]
    for k in torch.nonzero(mask).flatten().tolist():
        r, sc, total = torch.zeros(3, 3, device=device), 0.0, 0.0
        for i, s in enumerate(sets):
            held = np.flatnonzero(np.asarray(holder[i]) == k)
            if float(w[i]) > 0 and len(held):
                j = int(held[0])
                r = r + float(w[i]) * (s["frames"][1][j].float() @ turns[i].T)
                sc, total = sc + float(w[i]) * float(s["frames"][2][j]), total + float(w[i])
        if total > 0:
            x = torch.nn.functional.normalize(r[0], dim=0)
            y = torch.nn.functional.normalize(r[1] - (r[1] @ x) * x, dim=0)
            rot[k], scale[k] = torch.stack([x, y, torch.linalg.cross(x, y)]), sc / total
    positions, slot = world_to_anchors(world, owner, joints, parents, built, frames=(origin, rot, scale))
    latents = torch.zeros(len(joints), positions.shape[1], latent.shape[-1], dtype=latent.dtype, device=device)
    latents[owner, slot] = latent
    # Codes: each head joint mixes the codes of the source joints of the anchors it holds, by the weights
    code_dim = sets[0]["code"].shape[-1]
    codes = torch.zeros(len(joints), code_dim, dtype=sets[0]["code"].dtype, device=device)
    for k in torch.nonzero(mask).flatten().tolist():
        rows = (owner == k)
        if empty_code is not None and not rows.any():
            codes[k] = empty_code
            continue
        parts = []
        for i, (s, idx) in enumerate(((sets[0], ia), (sets[1], ib))):
            if float(w[i]) > 0:
                held = s["joint"][idx][rows] if rows.any() else s["joint"][idx]
                parts.append((float(w[i]), s["code"][torch.mode(held).values]))
        if codes_from == "heavier":
            codes[k] = max(parts, key=lambda p: p[0])[1]
        else:
            codes[k] = sum(x * c for x, c in parts) / sum(x for x, _ in parts)
    out = (codes[None], (positions[None], latents[None]))
    return (out, (origin[None], rot[None], scale[None])) if with_frames else out


def anchor_set(field, skel, union, i: int, head: np.ndarray) -> dict:
    """The anchors of parent i's head (pipeline.head_blend.head_anchor_set), with the child joint holding each of its
    joints; the field's rig must be the parent's skeleton, joint for joint."""
    from data.axl.chimera import MEMBER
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
    _device = model.empty_code.device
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


def intermediate_chimera_field(model, parent_fields: list, child, union, skeletons: list) -> tuple:
    """
    (logit function of the chimera, child whose rig to extract its surface on) whose head lies between the two parents'
    (report on sharp heads §44): queries on the head bones read the head decoded from the parents' matched anchors
    (anchor_logit), the others the direct blend of the parents' fields. parent_fields: each parent's (logit function,
    cloud, codes, batch (surface, owners, joints, parents, mask)), its rig being its skeleton. Three parents or more, a
    head that is the root and no head keep pipeline.face_pass.chimera_field, the dominant parent's head (§35). Reading
    the surface of this field back by the encoder (pipeline.field_blend.reprojected_logit) closes its tears (§44).
    """
    from pipeline.face_pass import chimera_field
    from pipeline.field_blend import blended_logit
    from pipeline.head_measure import head_segment, head_zone, parent_head_joints
    fns = [f[0] for f in parent_fields]
    head = head_zone(union, skeletons)
    segment = head_segment(union, head) if head.any() else None
    if len(parent_fields) != 2 or segment is None:
        return chimera_field(fns, child, union, skeletons)
    sets = [anchor_set(f, s, union, i, head) for i, (f, s) in enumerate(zip(parent_fields, skeletons))]
    masks = [parent_head_joints(union, i, head, s.parents) for i, s in enumerate(skeletons)]
    blend = lambda q: blended_logit(fns, q, child, union)
    return anchor_logit(model, sets, child, union, head, segment, blend, parent_fields, masks), child


def head_read_back(model, cloud: torch.Tensor, child, head: np.ndarray, fn):
    """
    Logit function where queries whose nearest bone is a head bone read the surface cloud (N,3) of fn read back by the
    fields encoder on the child's rig (pipeline.field_blend.reprojected_logit), which closes the tears of a mixed head
    (report on sharp heads §44); the other queries keep fn. The whole body read back could tear elsewhere (§45).
    """
    from pipeline.field_blend import _nearest_bone, reprojected_logit
    device = cloud.device
    joints = torch.as_tensor(np.asarray(child.joints), dtype=torch.float32, device=device)
    parents = torch.as_tensor(np.asarray(child.parents), dtype=torch.long, device=device)
    in_head = torch.as_tensor(np.asarray(head, bool), device=device)
    back = reprojected_logit(model, cloud, joints, parents)

    def read(q):
        q = q.to(device)
        out = fn(q)
        bone, _ = _nearest_bone(q, joints, parents)
        on = in_head[bone]
        if on.any():
            out[on] = back(q[on]).to(out.dtype)
        return out
    return read

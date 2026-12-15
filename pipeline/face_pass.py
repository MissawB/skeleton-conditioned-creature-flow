"""Face pass: a dense head from the head model, placed on the body cloud with a radial fade at the neck."""
from typing import Optional
import torch
from data.axl.dataset import collate_skeletons
from data.axl.head import HEAD_RADIUS, local_skeleton, named_head
from pipeline.metrics import compute_chamfer_distance

@torch.no_grad()
def generate_head(head_fm, joints: torch.Tensor, parents: torch.Tensor, presence: torch.Tensor, names: list,
                  body_z: Optional[torch.Tensor], num_points: int = 2048, num_steps: int = 10,
                  generator: Optional[torch.Generator] = None, radius: float = HEAD_RADIUS) -> Optional[torch.Tensor]:
    """Head cloud of one creature in its own frame, or None when no joint is named like a head."""
    head = named_head(names, parents.cpu().numpy())
    if head is None:
        return None
    j, p, w = local_skeleton(joints.cpu().numpy(), parents.cpu().numpy(), presence.cpu().numpy(), head, radius)
    device = head_fm.model.data_scale.device
    batch = collate_skeletons([{"points": torch.zeros(1, 3), "joints": torch.from_numpy(j), "parents": torch.from_numpy(p),
                               "presence": torch.from_numpy(w), "group": torch.tensor(0), "uuid": ""}])
    args = [batch[k].to(device) for k in ("joints", "parents", "presence", "joint_mask")]
    z = body_z.to(device) if body_z is not None else None
    local = head_fm.sample(*args, z=z, num_points=num_points, num_steps=num_steps, generator=generator)[1][0]
    return local.float().cpu() * radius + joints[head].float().cpu()

def blend_head(body: torch.Tensor, head: torch.Tensor, center: torch.Tensor, radius: float = HEAD_RADIUS,
               inner: float = 0.6, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Body points fade out and head points fade in across the neck band [inner, 1] * radius (smoothstep): a body
    point is kept with probability s(d), a head point with 1 - s(d); head points beyond the radius are dropped.
    rand() < 0 never holds and rand() < 1 always does, so both ends of the band are exact.
    """
    def fade(points):
        x = (((points - center).norm(dim=1) / radius - inner) / (1 - inner)).clamp(0, 1)
        return x * x * (3 - 2 * x)
    keep_body = torch.rand(len(body), generator=generator) < fade(body) if len(body) else torch.zeros(0, dtype=torch.bool)
    s_head = fade(head)
    keep_head = (torch.rand(len(head), generator=generator) < 1 - s_head) & ((head - center).norm(dim=1) < radius)
    return torch.cat([body[keep_body], head[keep_head]])

def head_gap(generated_head: torch.Tensor, real: torch.Tensor, center: torch.Tensor, radius: float = HEAD_RADIUS) -> float:
    """Median distance (creature units) from generated points within the radius to real points within the radius."""
    gen = generated_head[(generated_head - center).norm(dim=1) < radius]
    ref = real[(real - center).norm(dim=1) < radius]
    if not len(gen) or not len(ref):
        return float("nan")
    return torch.cdist(gen.float(), ref.float()).min(dim=1).values.median().item()

def head_skeleton_sensitivity(head_fm, a: dict, b: dict, z_b: torch.Tensor, num_points: int = 2048, seed: int = 0,
                              radius: float = HEAD_RADIUS) -> float:
    """
    CD(head(skeleton A, z_B), head(skeleton B, z_B)) / CD(real head A, real head B), both in local frames: with the
    code fixed, does the local skeleton still change the head? Near 0 means z bypasses it. a and b hold joints,
    parents, presence, names and points (real cloud; head_points, a denser real head, is used when given),
    as tensors in the creature frame.
    """
    gens, reals = [], []
    for c in (a, b):
        head = named_head(c["names"], c["parents"].numpy())
        center = c["joints"][head].float()
        g = torch.Generator(device=head_fm.model.data_scale.device).manual_seed(seed)
        gens.append(generate_head(head_fm, c["joints"], c["parents"], c["presence"], c["names"], z_b, num_points, generator=g) - center)
        cloud = c.get("head_points", c["points"])
        real = cloud[(cloud - center).norm(dim=1) < radius] - center
        reals.append(real)
    return (compute_chamfer_distance(gens[0], gens[1]) / compute_chamfer_distance(reals[0], reals[1]).clamp_min(1e-12)).item()

def paste_head(child_cloud, child_joints, child_parents, head, parent_cloud, parent_joints, parent_parents, parent_head,
               parent_ends: tuple, child_ends: tuple, neck_band: float = 0.0, cut: str = "child"):
    """
    (N,3) child cloud whose head is a parent's, numpy throughout: the child's points nearest to its head bones
    (pipeline.head_measure.head_mask) are dropped, and the parent's points are moved rigidly (no scaling) so that the
    parent's segment parent_ends = (attach, tip) positions lands on the child's child_ends. With cut "child", the whole
    parent cloud is moved and the points the child's own head zone holds are taken, the two cuts following one rule;
    with cut "parent", the parent's head points on its own skeleton (parent_head) are taken before the move. neck_band
    also takes the points closer than neck_band to the head, so that it reaches into the child's neck.
    """
    import numpy as np
    from pipeline.head_measure import head_mask, segment_transform
    body = child_cloud[~head_mask(child_cloud, child_joints, child_parents, head)]
    ends = [np.asarray(p, np.float64) for p in (*parent_ends, *child_ends)]
    if cut == "child":
        moved = segment_transform(parent_cloud, *ends)
        taken = moved[head_mask(moved, child_joints, child_parents, head, neck_band=neck_band)]
    elif cut == "parent":
        taken = segment_transform(parent_cloud[head_mask(parent_cloud, parent_joints, parent_parents, parent_head,
                                                         neck_band=neck_band)], *ends)
    else:
        raise ValueError(f"unknown cut {cut!r}")
    return np.concatenate([body, taken.astype(child_cloud.dtype)])


def face_logit(logit_fns: list, child, union, head, dominant: int, blend_fn):
    """
    Logit function of the child whose head is one parent's, read on the field rather than pasted from a cloud: a
    query whose nearest bone is a head joint the dominant parent holds reads that parent's field alone, moved into its
    skeleton as the direct blend does (pipeline.field_blend.warp_to_parent); every other query reads blend_fn. With all
    the weight on the dominant parent, this is the direct blend itself.
    """
    import numpy as np
    from pipeline.field_blend import _nearest_bone, warp_to_parent
    def fn(q):
        device = q.device
        joints = torch.as_tensor(np.asarray(child.joints), dtype=q.dtype, device=device)
        parents = torch.as_tensor(np.asarray(child.parents), dtype=torch.long, device=device)
        held = torch.as_tensor(np.asarray(head, bool) & (np.asarray(union.role[dominant]) != 0), device=device)
        out = blend_fn(q).clone()
        bone, _ = _nearest_bone(q, joints, parents)
        on = held[bone]
        if on.any():
            pos = torch.as_tensor(np.asarray(union.pos[dominant]), dtype=q.dtype, device=device)
            warped, _ = warp_to_parent(q[on], joints, parents, pos)
            out[on] = logit_fns[dominant](warped).to(out.dtype)
        return out
    return fn


def own_head_skeleton(child, union, head, dominant: int, segment: tuple):
    """
    Copy of the child whose head joints stand where the dominant parent's do, moved rigidly (no scaling) so that its
    attach joint is the child's and its attach -> tip direction the child's: the head keeps that parent's shape
    instead of a blend of the parents' head bones.
    """
    import dataclasses
    import numpy as np
    from pipeline.head_measure import segment_transform
    attach, tip = segment
    pos = np.asarray(union.pos[dominant], np.float64)
    joints = np.array(child.joints, copy=True)
    mask = np.asarray(head, bool) & (np.asarray(union.role[dominant]) != 0)
    joints[mask] = segment_transform(pos[mask], pos[attach], pos[tip], joints[attach], joints[tip]).astype(joints.dtype)
    return dataclasses.replace(child, joints=joints)


def detach_other_head(child, union, head, dominant: int):
    """
    Copy of the child whose head joints the dominant parent does not hold (absent from it) lose their bone: their
    parent becomes -1, so that no query takes them as its nearest bone, in the face pass as in the direct blend, and
    the head is the dominant parent's alone instead of its head added to the other parents' shrunk ones.
    """
    import dataclasses
    import numpy as np
    other = np.asarray(head, bool) & (np.asarray(union.role[dominant]) == 0)
    parents = np.where(other, -1, np.asarray(child.parents)).astype(np.asarray(child.parents).dtype)
    return dataclasses.replace(child, parents=parents)


def dominant_parent(child, head) -> int:
    """The parent weighing most in the part of the child's first head joint (the first one on a tie)."""
    import numpy as np
    top = int(np.flatnonzero(head)[0])
    return int(np.argmax(np.asarray(child.weights[child.part[top]], np.float64)))


def chimera_field(logit_fns: list, child, union, skeletons: list, sharp_head: bool = True) -> tuple:
    """
    (logit function of the chimera, child whose rig to extract its surface on): the direct blend of the parents'
    fields (pipeline.field_blend.blended_logit), with by default the head of the dominant parent alone (report on sharp
    heads, §35): its head joints stand where its own do (own_head_skeleton), the head joints it lacks lose their bone
    (detach_other_head), and queries on its head bones read its field alone (face_logit). A child whose head is the
    root, or with no head, keeps the direct blend; so does sharp_head=False.
    """
    from pipeline.field_blend import blended_logit
    from pipeline.head_measure import head_segment, head_zone
    plain = lambda q: blended_logit(logit_fns, q, child, union)
    if not sharp_head:
        return plain, child
    head = head_zone(union, skeletons)
    segment = head_segment(union, head) if head.any() else None
    if segment is None:
        return plain, child
    i = dominant_parent(child, head)
    kid = detach_other_head(own_head_skeleton(child, union, head, i, segment), union, head, i)
    kid_blend = lambda q: blended_logit(logit_fns, q, kid, union)
    return face_logit(logit_fns, kid, union, head, i, kid_blend), kid

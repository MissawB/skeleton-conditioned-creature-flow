"""
Direct blend of parent fields into a chimera, without any generator (as CharacterMixer does for SDFs): a query takes the
nearest bone of the child and is read in each parent taking part in that bone, moved along the bone into the parent's own
skeleton; the field is the mean of their logits weighted by the child's part weights. Each parent keeps the thickness of
its own limbs (offsets are turned, not scaled), and the virtual joints of the fusion need no code.
"""
from typing import Callable
import numpy as np
import torch

OUTSIDE = -10.0                 # logit of a query whose nearest bone no parent holds
MIN_OWNED_POINTS = 16           # points a joint must own for the read back to keep it

def _rotate(offset: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """offset turned by the smallest rotation taking unit u to unit v (reflected through the bone when they oppose)."""
    c = (u * v).sum(-1, keepdim=True)
    w = torch.cross(u, v, dim=-1)
    turned = offset + torch.cross(w, offset, dim=-1) + torch.cross(w, torch.cross(w, offset, dim=-1), dim=-1) / (1 + c).clamp(min=1e-6)
    return torch.where(c < -0.9999, -offset, turned)

def _nearest_bone(query: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor, chunk: int = 16384) -> tuple:
    """(bone: child joint index (Q,), t in [0,1] along parent(bone) -> bone (Q,)); a rig without bones gives joint 0."""
    bones = torch.nonzero(parents >= 0).flatten()
    if not len(bones):
        return torch.zeros(len(query), dtype=torch.long, device=query.device), torch.zeros(len(query), device=query.device)
    a, ab = joints[parents[bones]], joints[bones] - joints[parents[bones]]
    length2 = ab.pow(2).sum(-1).clamp(min=1e-12)
    picked, params = [], []
    for q in query.split(chunk):
        rel = q[:, None] - a[None]
        t = ((rel * ab[None]).sum(-1) / length2[None]).clamp(0, 1)
        best = (rel - t[..., None] * ab[None]).norm(dim=-1).argmin(dim=1)
        picked.append(bones[best])
        params.append(t[torch.arange(len(q), device=q.device), best])
    return torch.cat(picked), torch.cat(params)

def warp_to_parent(query: torch.Tensor, child_joints: torch.Tensor, child_parents: torch.Tensor, parent_pos: torch.Tensor) -> tuple:
    """(query moved into the parent's skeleton (Q,3), nearest bone of the child (Q,)); parent_pos (K,3) lists the child's joints in the parent."""
    bone, t = _nearest_bone(query, child_joints, child_parents)
    above = child_parents[bone].clamp(min=0)
    a, b = child_joints[above], child_joints[bone]
    pa, pb = parent_pos[above], parent_pos[bone]
    foot, parent_foot = a + t[:, None] * (b - a), pa + t[:, None] * (pb - pa)
    def unit(d, fallback):
        n = d.norm(dim=-1, keepdim=True)
        return torch.where(n > 1e-8, d / n.clamp(min=1e-8), fallback)
    u = unit(b - a, torch.tensor([0., 1., 0.], device=query.device).expand_as(a))
    v = unit(pb - pa, u)
    return parent_foot + _rotate(query - foot, u, v), bone

def reprojected_logit(model, cloud: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor, min_points: int = MIN_OWNED_POINTS) -> Callable:
    """
    Logit function of a cloud (P,3) read back by the auto-encoder on the rig (J,3) / (J,): each point goes to the nearest
    bone, as nothing skins a chimera. The encoder only knows surfaces of real creatures, which should close the tears of a blend.
    Joints with fewer than min_points points are masked: a fused rig holds many that carry nothing, and their empty codes cut the field.
    """
    owners = _nearest_bone(cloud, joints, parents)[0]
    kept = torch.bincount(owners, minlength=len(joints)) >= min_points
    if kept.any():
        owners = _nearest_bone(cloud, joints, torch.where(kept, parents, torch.full_like(parents, -1)))[0]
    else:
        kept = torch.ones(len(joints), dtype=torch.bool, device=joints.device)
    mask = kept[None]
    codes = model.encode(cloud[None], owners[None], joints[None], parents[None], mask)
    return lambda q: model.decode(codes, joints[None], parents[None], mask, q.to(joints.device)[None])[0]

def blended_logit(logit_fns: list, query: torch.Tensor, child, union) -> torch.Tensor:
    """(Q,) logits of the child (fuse_n's ChildN, with its Union); logit_fns[i](points (P,3)) -> (P,) is the field of parent i."""
    device, dtype = query.device, query.dtype
    joints = torch.as_tensor(np.asarray(child.joints), dtype=dtype, device=device)
    parents = torch.as_tensor(np.asarray(child.parents), dtype=torch.long, device=device)
    part = torch.as_tensor(np.asarray(child.part), dtype=torch.long, device=device)
    weights = torch.as_tensor(np.asarray(child.weights), dtype=dtype, device=device)                 # (parts, N)
    active = torch.as_tensor(np.asarray(union.role) != 0, device=device)                             # (N, K), 0 = ABSENT
    total = torch.zeros(len(query), dtype=dtype, device=device)
    held = torch.zeros(len(query), dtype=dtype, device=device)
    for i, fn in enumerate(logit_fns):
        warped, bone = warp_to_parent(query, joints, parents, torch.as_tensor(np.asarray(union.pos[i]), dtype=dtype, device=device))
        w = weights[part[bone], i] * active[i, bone]
        on = w > 0
        if on.any():
            total[on] += w[on] * fn(warped[on]).to(dtype)
            held[on] += w[on]
    return torch.where(held > 0, total / held.clamp(min=1e-8), torch.full_like(total, OUTSIDE))

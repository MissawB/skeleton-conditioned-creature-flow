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
               parent_ends: tuple, child_ends: tuple, neck_band: float = 0.0):
    """
    (N,3) child cloud whose head is a parent's, numpy throughout: the child's points nearest to its head bones
    (pipeline.head_measure.head_mask) are dropped, and the parent's head points, with those of its neck closer than
    neck_band to them so that the head reaches into the child's neck, are moved rigidly (no scaling) so that the
    parent's segment parent_ends = (attach, tip) positions lands on the child's child_ends.
    """
    import numpy as np
    from pipeline.head_measure import head_mask, segment_transform
    body = child_cloud[~head_mask(child_cloud, child_joints, child_parents, head)]
    taken = parent_cloud[head_mask(parent_cloud, parent_joints, parent_parents, parent_head, neck_band=neck_band)]
    moved = segment_transform(taken, *(np.asarray(p, np.float64) for p in (*parent_ends, *child_ends)))
    return np.concatenate([body, moved.astype(child_cloud.dtype)])

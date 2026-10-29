"""Evaluation helpers for free-skeleton creatures (stage 2a)."""
from typing import Optional
import numpy as np
import torch
from data.axl.normalize import HEAD_WORDS
from pipeline.metrics import compute_chamfer_distance

def head_joint(names, joints: np.ndarray, parents: np.ndarray) -> int:
    """A joint named like a head (shallowest one), otherwise the highest leaf."""
    named = [i for i, n in enumerate(names) if any(w in n.lower() for w in HEAD_WORDS) and "forehead" not in n.lower()]
    if named:
        depth = np.zeros(len(parents), int)
        for i in range(len(parents)):
            k = i
            while parents[k] >= 0:
                k, depth[i] = parents[k], depth[i] + 1
        return min(named, key=lambda i: depth[i])
    leaves = [i for i in range(len(parents)) if i not in set(parents.tolist())]
    return max(leaves, key=lambda i: joints[i][1])

def surface_gap(generated: torch.Tensor, reference: torch.Tensor) -> float:
    """Median distance from each generated point to the nearest reference point (dense cloud as a stand-in for the mesh)."""
    return torch.cdist(generated.float(), reference.float()).min(dim=1).values.median().item()

def distance_to_skeleton(points: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor,
                         mask: Optional[torch.Tensor] = None, chunk: int = 4096) -> torch.Tensor:
    """
    Distance (N,) from each point to the nearest bone segment (joint, parent) among the joints of mask; a skeleton
    without any segment falls back to the distance to its nearest joint.
    """
    mask = torch.ones(len(joints), dtype=torch.bool, device=joints.device) if mask is None else mask.to(joints.device)
    parents = parents.to(joints.device).long()
    child = torch.nonzero(mask & (parents >= 0)).flatten()
    child = child[mask[parents[child]]]
    if len(child):
        a, b = joints[child], joints[parents[child]]
    else:
        a = b = joints[mask]
    ab = b - a
    length2 = (ab * ab).sum(-1).clamp_min(1e-12)
    out = []
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk].to(joints.device)
        t = (((p[:, None] - a[None]) * ab[None]).sum(-1) / length2[None]).clamp(0, 1)
        out.append((p[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1).min(dim=1).values)
    return torch.cat(out)

def lost_stats(gen: torch.Tensor, real: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor,
               threshold: float = 0.03, far: float = 0.25) -> dict:
    """Share of real points with no generated point within threshold: overall, and among the points far from the skeleton."""
    device = gen.device
    lost = torch.cdist(real[None].float().to(device), gen[None].float())[0].min(dim=1).values > threshold
    is_far = distance_to_skeleton(real.float().to(device), joints.float().to(device), parents) > far
    return {"lost": lost.float().mean().item(),
            "lost_far": lost[is_far].float().mean().item() if is_far.any() else float("nan"),
            "far_share": is_far.float().mean().item()}

def skeleton_sensitivity(flow, a: dict, b: dict, num_points: int = 2048, seed: int = 0) -> float:
    """
    CD(gen(skeleton A, z_B), gen(skeleton B, z_B)) / CD(A, B): with the shape code fixed, does the skeleton still
    change the creature? Near 0 means z bypasses the skeleton.
    """
    z_b = flow.encode(b["points"])
    clouds = []
    for creature in (a, b):
        g = torch.Generator(device=creature["joints"].device).manual_seed(seed)
        _, pts = flow.sample(creature["joints"], creature["parents"], creature["presence"], creature["joint_mask"],
                             z=z_b, num_points=num_points, generator=g)
        clouds.append(pts[0])
    return (compute_chamfer_distance(clouds[0], clouds[1]) / compute_chamfer_distance(a["points"][0], b["points"][0])).item()

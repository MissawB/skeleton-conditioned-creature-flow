"""
Per-joint occupancy fields: each joint encodes the surface points it owns, seen in its local frame, into a code, and a
shared decoder turns (local query, code) into an occupancy logit. A query takes the soft maximum over its nearest
joints, so two parts on two joints stay two fields: the space between them is not filled. No code describes the whole
creature: the skeleton carries the shape.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MIN_SCALE = 0.05
FAR, FAR_WIDTH = 0.35, 0.02     # beyond FAR from its nearest segments a query is pushed outside
MASKED = -1e4                   # logit of a missing neighbour (finite: logsumexp never sees only -inf)

def joint_frames(joints: torch.Tensor, parents: torch.Tensor, joint_mask: torch.Tensor):
    """
    (origin (B,J,3), rotation (B,J,3,3) whose rows are the local axes, scale (B,J)). Origin at the joint, x towards the
    mean of its children (from its parent for a leaf, (0,1,0) when that direction is null), scale the mean distance to
    the children (or the parent), at least MIN_SCALE.
    """
    B, J, _ = joints.shape
    valid_child = joint_mask & (parents >= 0)
    idx = parents.clamp(min=0)
    child_sum = torch.zeros_like(joints).scatter_add_(1, idx[..., None].expand(-1, -1, 3), joints * valid_child[..., None])
    child_len = torch.zeros(B, J, device=joints.device, dtype=joints.dtype)
    parent_pos = torch.gather(joints, 1, idx[..., None].expand(-1, -1, 3))
    child_len.scatter_add_(1, idx, (joints - parent_pos).norm(dim=-1) * valid_child)
    count = torch.zeros(B, J, device=joints.device, dtype=joints.dtype).scatter_add_(1, idx, valid_child.to(joints.dtype))
    has_child = count > 0
    to_children = child_sum / count.clamp(min=1)[..., None] - joints
    from_parent = joints - parent_pos
    direction = torch.where(has_child[..., None], to_children, torch.where(valid_child[..., None], from_parent, torch.zeros_like(joints)))
    length = direction.norm(dim=-1)
    fallback = torch.tensor([0., 1., 0.], device=joints.device, dtype=joints.dtype).expand_as(direction)
    x = torch.where((length > 1e-8)[..., None], direction / length.clamp(min=1e-8)[..., None], fallback)
    helper = torch.where((x[..., 2].abs() < 0.9)[..., None], torch.tensor([0., 0., 1.], device=joints.device, dtype=joints.dtype).expand_as(x),
                         torch.tensor([1., 0., 0.], device=joints.device, dtype=joints.dtype).expand_as(x))
    y = F.normalize(torch.cross(helper, x, dim=-1), dim=-1)
    z = torch.cross(x, y, dim=-1)
    scale = torch.where(has_child, child_len / count.clamp(min=1), torch.where(valid_child, from_parent.norm(dim=-1), torch.zeros_like(length)))
    return joints, torch.stack([x, y, z], dim=-2), scale.clamp(min=MIN_SCALE)

def _segment_distance(query: torch.Tensor, origin: torch.Tensor, axis: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """(B,Q,J) distance from each query to each joint's segment [origin, origin + axis * scale]."""
    rel = query[:, :, None, :] - origin[:, None]
    t = (rel * axis[:, None]).sum(-1).clamp(min=0) .minimum(scale[:, None])
    return (rel - t[..., None] * axis[:, None]).norm(dim=-1)

def _mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])

class BoneFieldAE(nn.Module):
    def __init__(self, code_dim: int = 64, hidden: int = 128, enc_layers: int = 3, dec_layers: int = 4, fourier: int = 6,
                 k_nearest: int = 8, temperature: float = 0.05):
        super().__init__()
        self.k, self.temperature, self.fourier = k_nearest, temperature, fourier
        self.point_mlp = _mlp([3] + [hidden] * enc_layers)
        self.to_code = nn.Linear(hidden, code_dim)
        self.empty_code = nn.Parameter(torch.randn(code_dim) * 0.02)
        local_dim = 3 + 6 * fourier + 1
        self.decoder = _mlp([local_dim + code_dim] + [hidden] * dec_layers + [1])

    def encode(self, surface, owners, joints, parents, joint_mask) -> torch.Tensor:
        """(B,J,C): max-pooled features of the points each joint owns, in its frame; joints without points get empty_code."""
        origin, rot, scale = joint_frames(joints, parents, joint_mask)
        B, J = joints.shape[:2]
        o = torch.gather(origin, 1, owners[..., None].expand(-1, -1, 3))
        R = torch.gather(rot, 1, owners[..., None, None].expand(-1, -1, 3, 3))
        s = torch.gather(scale, 1, owners)
        local = torch.einsum("bnij,bnj->bni", R, surface - o) / s[..., None]
        h = self.point_mlp(local)
        pooled = torch.full((B, J, h.shape[-1]), float("-inf"), device=h.device, dtype=h.dtype)
        pooled = pooled.scatter_reduce(1, owners[..., None].expand_as(h), h, reduce="amax", include_self=True)
        has_points = torch.isfinite(pooled[..., 0])
        codes = self.to_code(torch.where(has_points[..., None], pooled, torch.zeros_like(pooled)))
        return torch.where(has_points[..., None], codes, self.empty_code.to(codes.dtype).expand_as(codes))

    def decode(self, codes, joints, parents, joint_mask, query) -> torch.Tensor:
        """(B,Q) occupancy logits: soft maximum over the k nearest joint segments of each query."""
        origin, rot, scale = joint_frames(joints, parents, joint_mask)
        dist = _segment_distance(query, origin, rot[..., 0, :], scale)
        dist = dist.masked_fill(~joint_mask[:, None], float("inf"))
        k = min(self.k, joints.shape[1])
        near_dist, near = dist.topk(k, dim=-1, largest=False)                       # (B,Q,k)
        B, Q = query.shape[:2]
        flat = near.reshape(B, Q * k)
        o = torch.gather(origin, 1, flat[..., None].expand(-1, -1, 3)).view(B, Q, k, 3)
        R = torch.gather(rot, 1, flat[..., None, None].expand(-1, -1, 3, 3)).view(B, Q, k, 3, 3)
        s = torch.gather(scale, 1, flat).view(B, Q, k)
        c = torch.gather(codes, 1, flat[..., None].expand(-1, -1, codes.shape[-1])).view(B, Q, k, -1)
        local = torch.einsum("bqkij,bqkj->bqki", R, query[:, :, None] - o) / s[..., None]
        freqs = (2.0 ** torch.arange(self.fourier, device=query.device, dtype=query.dtype)) * math.pi
        angles = local[..., None] * freqs                                             # (B,Q,k,3,F)
        valid = torch.isfinite(near_dist)
        d = torch.where(valid, near_dist, torch.zeros_like(near_dist))
        features = torch.cat([local, angles.sin().flatten(-2), angles.cos().flatten(-2), d[..., None], c], dim=-1)
        logit = self.decoder(features)[..., 0] - FAR_WIDTH * F.softplus((d - FAR) / FAR_WIDTH) * 50
        logit = torch.where(valid, logit, torch.full_like(logit, MASKED))
        return self.temperature * torch.logsumexp(logit / self.temperature, dim=-1)

    def forward(self, surface, owners, joints, parents, joint_mask, query) -> torch.Tensor:
        return self.decode(self.encode(surface, owners, joints, parents, joint_mask), joints, parents, joint_mask, query)

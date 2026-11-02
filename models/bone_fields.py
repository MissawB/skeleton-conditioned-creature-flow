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
    """
    tokens=0: each joint is one code, max-pooled from its points. tokens=M: each joint is M codes, M learned queries
    attending to the joint's points (seen with Fourier features), and a query reads its neighbours' codes by attention.
    neighbours (tokens=0 only): a joint also pools the points of its parent and children, seen in its own frame and
    flagged as not its own (COAP-like), so parts across two bones are seen by both codes.
    """
    def __init__(self, code_dim: int = 64, hidden: int = 128, enc_layers: int = 3, dec_layers: int = 4, fourier: int = 6,
                 k_nearest: int = 8, temperature: float = 0.05, tokens: int = 0, heads: int = 4, neighbours: bool = False):
        super().__init__()
        assert not (neighbours and tokens), "neighbours is only implemented for one code per joint"
        self.k, self.temperature, self.fourier, self.tokens, self.heads = k_nearest, temperature, fourier, tokens, heads
        self.neighbours = neighbours
        local_dim = 3 + 6 * fourier + 1
        self.point_mlp = _mlp([3 + (6 * fourier if tokens else 0) + int(neighbours)] + [hidden] * enc_layers)
        self.to_code = nn.Linear(hidden, code_dim)
        self.empty_code = nn.Parameter(torch.randn(max(tokens, 1), code_dim).squeeze(0) * 0.02)
        if tokens:
            self.token_queries = nn.Parameter(torch.randn(tokens, hidden) * 0.02)
            self.to_kv = nn.Linear(hidden, 2 * hidden)
            self.token_mlp = _mlp([hidden, hidden, hidden])
            self.read = nn.Linear(local_dim, code_dim)
        self.decoder = _mlp([local_dim + code_dim] + [hidden] * dec_layers + [1])

    def _fourier(self, local: torch.Tensor) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(self.fourier, device=local.device, dtype=local.dtype)) * math.pi
        angles = local[..., None] * freqs
        return torch.cat([local, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)

    def encode(self, surface, owners, joints, parents, joint_mask) -> torch.Tensor:
        """
        (B,J,C), or (B,J,M,C) with tokens: features of the points each joint owns, in its frame; joints without points
        get empty_code.
        """
        origin, rot, scale = joint_frames(joints, parents, joint_mask)
        B, J = joints.shape[:2]
        if self.neighbours:
            return self._encode_with_neighbours(surface, owners, parents, joint_mask, origin, rot, scale)
        o = torch.gather(origin, 1, owners[..., None].expand(-1, -1, 3))
        R = torch.gather(rot, 1, owners[..., None, None].expand(-1, -1, 3, 3))
        s = torch.gather(scale, 1, owners)
        local = torch.einsum("bnij,bnj->bni", R, surface - o) / s[..., None]
        h = self.point_mlp(self._fourier(local) if self.tokens else local)
        counts = torch.zeros(B, J, device=h.device).scatter_add_(1, owners, torch.ones_like(owners, dtype=torch.float))
        has_points = counts > 0
        if self.tokens:
            return self._attend(h, owners, has_points)
        pooled = torch.full((B, J, h.shape[-1]), float("-inf"), device=h.device, dtype=h.dtype)
        pooled = pooled.scatter_reduce(1, owners[..., None].expand_as(h), h, reduce="amax", include_self=True)
        codes = self.to_code(torch.where(has_points[..., None], pooled, torch.zeros_like(pooled)))
        return torch.where(has_points[..., None], codes, self.empty_code.to(codes.dtype).expand_as(codes))

    def _encode_with_neighbours(self, surface, owners, parents, joint_mask, origin, rot, scale) -> torch.Tensor:
        """(B,J,C): each joint max-pools its own points and those of its parent and children, all in its own frame."""
        B, N = owners.shape
        J = parents.shape[1]
        eye = torch.eye(J, dtype=torch.bool, device=parents.device)
        is_parent = parents[:, None, :] == torch.arange(J, device=parents.device)[None, :, None]     # [b,j,o]: j parent of o
        adjacent = (eye | is_parent | is_parent.transpose(1, 2)) & joint_mask[:, :, None] & joint_mask[:, None, :]
        D = int(adjacent.sum(-1).max())
        # For each owner o, the joints that pool its points (any order: they are max-pooled), padded with invalid entries
        order = torch.sort((~adjacent).to(torch.int8), dim=-1, stable=True).indices[..., :D]          # (B,J,D)
        takers_valid = torch.gather(adjacent, 2, order)
        cand = torch.gather(order, 1, owners[..., None].expand(-1, -1, D))                           # (B,N,D)
        valid = torch.gather(takers_valid, 1, owners[..., None].expand(-1, -1, D))
        # Only the valid (point, joint) pairs go through the network: a point has 3.4 takers on average, D is the batch max
        b, n, _ = valid.nonzero(as_tuple=True)
        j = cand[valid]
        local = torch.einsum("pij,pj->pi", rot[b, j], surface[b, n] - origin[b, j]) / scale[b, j][:, None]
        own = (j == owners[b, n]).to(local.dtype)
        h = self.point_mlp(torch.cat([local, own[:, None]], dim=-1))
        pooled = torch.full((B * J, h.shape[-1]), float("-inf"), device=h.device, dtype=h.dtype)
        pooled = pooled.scatter_reduce(0, (b * J + j)[:, None].expand_as(h), h, reduce="amax", include_self=True).view(B, J, -1)
        has_points = torch.isfinite(pooled[..., 0])
        codes = self.to_code(torch.where(has_points[..., None], pooled, torch.zeros_like(pooled)))
        return torch.where(has_points[..., None], codes, self.empty_code.to(codes.dtype).expand_as(codes))

    def _attend(self, h, owners, has_points) -> torch.Tensor:
        """(B,J,M,C): the M queries of each joint attend only to that joint's points."""
        B, N, H = h.shape
        J, M, nh = has_points.shape[1], self.tokens, self.heads
        row_joint = torch.arange(J, device=h.device).repeat_interleave(M)                  # (J*M,)
        allowed = owners[:, None, :] == row_joint[None, :, None]                            # (B,J*M,N)
        allowed = allowed | ~has_points.repeat_interleave(M, 1)[..., None]                  # empty joints: any row, replaced below
        k, v = self.to_kv(h).view(B, N, 2, nh, H // nh).permute(2, 0, 3, 1, 4)
        q = self.token_queries.to(h.dtype).repeat(J, 1).view(1, J * M, nh, H // nh).transpose(1, 2).expand(B, -1, -1, -1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
        out = out.transpose(1, 2).reshape(B, J, M, H)
        codes = self.to_code(out + self.token_mlp(out))
        return torch.where(has_points[..., None, None], codes, self.empty_code.to(codes.dtype).expand_as(codes))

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
        local = torch.einsum("bqkij,bqkj->bqki", R, query[:, :, None] - o) / s[..., None]
        valid = torch.isfinite(near_dist)
        d = torch.where(valid, near_dist, torch.zeros_like(near_dist))
        position = torch.cat([self._fourier(local), d[..., None]], dim=-1)
        width = codes[0, 0].numel()
        c = torch.gather(codes.reshape(B, codes.shape[1], width), 1, flat[..., None].expand(-1, -1, width))
        if self.tokens:
            c = c.view(B, Q, k, self.tokens, -1)                                     # read the neighbour's M codes
            w = torch.einsum("bqkc,bqkmc->bqkm", self.read(position), c) / math.sqrt(c.shape[-1])
            c = torch.einsum("bqkm,bqkmc->bqkc", w.softmax(-1), c)
        else:
            c = c.view(B, Q, k, -1)
        features = torch.cat([position, c], dim=-1)
        logit = self.decoder(features)[..., 0] - FAR_WIDTH * F.softplus((d - FAR) / FAR_WIDTH) * 50
        logit = torch.where(valid, logit, torch.full_like(logit, MASKED))
        return self.temperature * torch.logsumexp(logit / self.temperature, dim=-1)

    def forward(self, surface, owners, joints, parents, joint_mask, query) -> torch.Tensor:
        return self.decode(self.encode(surface, owners, joints, parents, joint_mask), joints, parents, joint_mask, query)

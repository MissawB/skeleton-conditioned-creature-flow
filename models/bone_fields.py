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

def _group_max(h: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
    """(n_groups, F) max of the rows of h (P, F) in each group (P,); groups without rows hold -inf."""
    out = torch.full((n_groups, h.shape[-1]), float("-inf"), device=h.device, dtype=h.dtype)
    return out.scatter_reduce(0, group[:, None].expand_as(h), h, reduce="amax", include_self=True)

@torch.no_grad()
def farthest_points(local: torch.Tensor, group: torch.Tensor, n_groups: int, m: int) -> torch.Tensor:
    """
    (n_groups, m) indices into the rows of local (P,3): farthest point sampling within each group, seeded by its row
    farthest from the joint (the origin). Groups with fewer rows repeat some; groups without rows hold -1.
    """
    local = local.float()
    rows = torch.arange(len(local), device=local.device)
    dist, picks = local.norm(dim=-1), []
    for i in range(m):
        best = torch.full((n_groups,), -1.0, device=local.device).scatter_reduce(0, group, dist, "amax", include_self=True)
        hit = dist == best[group]
        idx = torch.full((n_groups,), -1, device=local.device, dtype=torch.long).scatter_reduce(
            0, group[hit], rows[hit], "amax", include_self=True)
        picks.append(idx)
        new = (local - local[idx.clamp(min=0)][group]).norm(dim=-1)
        dist = new if i == 0 else torch.minimum(dist, new)
    return torch.stack(picks, dim=1)

FAR_ANCHOR = 1e4                # local position of a missing anchor: never among a query's nearest

class _ResBlock(nn.Module):
    def __init__(self, size_in: int, size_out: int):
        super().__init__()
        self.fc0, self.fc1 = nn.Linear(size_in, size_out), nn.Linear(size_out, size_out)
        self.shortcut = nn.Linear(size_in, size_out, bias=False) if size_in != size_out else nn.Identity()
        nn.init.zeros_(self.fc1.weight)

    def forward(self, x):
        return self.shortcut(x) + self.fc1(F.silu(self.fc0(F.silu(x))))

class _GroupResEncoder(nn.Module):
    """
    ResnetPointnet of Occupancy Networks with the pooling done per group (one joint): after each block, every point
    also sees the max over the points of its group, so a code is built from local context, not from isolated points.
    """
    def __init__(self, size_in: int, hidden: int, blocks: int):
        super().__init__()
        self.inp = nn.Linear(size_in, 2 * hidden)
        self.blocks = nn.ModuleList([_ResBlock(2 * hidden, hidden) for _ in range(blocks)])

    def forward(self, x: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
        h = self.inp(x)
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i < len(self.blocks) - 1:
                h = torch.cat([h, _group_max(h, group, n_groups)[group]], dim=-1)
        return F.silu(h)

class BoneFieldAE(nn.Module):
    """
    tokens=0: each joint is one code, max-pooled from its points. tokens=M: each joint is M codes, M learned queries
    attending to the joint's points (seen with Fourier features), and a query reads its neighbours' codes by attention.
    neighbours (tokens=0 only): a joint also pools the points of its parent and children, seen in its own frame and
    flagged as not its own (COAP-like), so parts across two bones are seen by both codes.
    encoder (tokens=0 only): "mlp" is a point MLP then one max per joint; "resnet" reads Fourier features of the local
    points with enc_layers residual blocks of width enc_hidden (default hidden) pooled per joint in between
    (Occupancy Networks' ResnetPointnet).
    anchors (resnet only): each joint also carries that many latents anchored on its points by farthest point sampling,
    each max-pooled from the points nearer to it than to the joint's other anchors; a query reads the anchor_read
    nearest anchors of each neighbour joint, weighted by distance, with its offset to them (3DILG, 3DShape2VecSet):
    parts far from their bone are described near their surface, not only by one code at the joint.
    """
    def __init__(self, code_dim: int = 64, hidden: int = 128, enc_layers: int = 3, dec_layers: int = 4, fourier: int = 6,
                 k_nearest: int = 8, temperature: float = 0.05, tokens: int = 0, heads: int = 4, neighbours: bool = False,
                 encoder: str = "mlp", enc_hidden: int = 0, anchors: int = 0, anchor_dim: int = 64, anchor_read: int = 3):
        super().__init__()
        assert not (neighbours and tokens), "neighbours is only implemented for one code per joint"
        assert encoder in ("mlp", "resnet") and not (encoder == "resnet" and tokens), "resnet is only implemented for one code per joint"
        self.k, self.temperature, self.fourier, self.tokens, self.heads = k_nearest, temperature, fourier, tokens, heads
        self.neighbours, self.encoder = neighbours, encoder
        assert not anchors or encoder == "resnet", "anchors are only implemented with the resnet encoder"
        self.anchors, self.anchor_read = anchors, anchor_read
        local_dim = 3 + 6 * fourier + 1
        if encoder == "resnet":
            self.point_net = _GroupResEncoder(3 + 6 * fourier + int(neighbours), enc_hidden or hidden, enc_layers)
        else:
            self.point_mlp = _mlp([3 + (6 * fourier if tokens else 0) + int(neighbours)] + [hidden] * enc_layers)
        self.to_code = nn.Linear((enc_hidden or hidden) if encoder == "resnet" else hidden, code_dim)
        self.empty_code = nn.Parameter(torch.randn(max(tokens, 1), code_dim).squeeze(0) * 0.02)
        if tokens:
            self.token_queries = nn.Parameter(torch.randn(tokens, hidden) * 0.02)
            self.to_kv = nn.Linear(hidden, 2 * hidden)
            self.token_mlp = _mlp([hidden, hidden, hidden])
            self.read = nn.Linear(local_dim, code_dim)
        if anchors:
            self.to_anchor = nn.Linear(enc_hidden or hidden, anchor_dim)
            self.anchor_log_width = nn.Parameter(torch.tensor(math.log(0.1)))
        self.decoder = _mlp([local_dim + code_dim + (anchor_dim + 4 if anchors else 0)] + [hidden] * dec_layers + [1])

    def _fourier(self, local: torch.Tensor) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(self.fourier, device=local.device, dtype=local.dtype)) * math.pi
        angles = local[..., None] * freqs
        return torch.cat([local, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)

    def encode(self, surface, owners, joints, parents, joint_mask) -> torch.Tensor:
        """
        (B,J,C), or (B,J,M,C) with tokens: features of the points each joint owns, in its frame; joints without points
        get empty_code. With anchors: (codes, (positions (B,J,A,3) in each joint's frame, latents (B,J,A,anchor_dim))).
        """
        origin, rot, scale = joint_frames(joints, parents, joint_mask)
        B, J = joints.shape[:2]
        if self.neighbours:
            return self._encode_with_neighbours(surface, owners, parents, joint_mask, origin, rot, scale)
        o = torch.gather(origin, 1, owners[..., None].expand(-1, -1, 3))
        R = torch.gather(rot, 1, owners[..., None, None].expand(-1, -1, 3, 3))
        s = torch.gather(scale, 1, owners)
        local = torch.einsum("bnij,bnj->bni", R, surface - o) / s[..., None]
        if self.encoder == "resnet":
            group = (torch.arange(B, device=owners.device)[:, None] * J + owners).reshape(-1)
            local = local.reshape(B * owners.shape[1], 3)
            h = self.point_net(self._fourier(local), group, B * J)
            return self._with_anchors(self._codes(_group_max(h, group, B * J).view(B, J, -1)), h, local, group, B, J)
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
        group = b * J + j
        if self.encoder == "resnet":
            h = self.point_net(torch.cat([self._fourier(local), own[:, None]], dim=-1), group, B * J)
        else:
            h = self.point_mlp(torch.cat([local, own[:, None]], dim=-1))
        return self._with_anchors(self._codes(_group_max(h, group, B * J).view(B, J, -1)), h, local, group, B, J)

    def _with_anchors(self, codes, h, local, group, B, J):
        """codes alone, or (codes, (positions, latents)) of the anchors cut from the per-point features h."""
        if not self.anchors:
            return codes
        A = self.anchors
        picks = farthest_points(local, group, B * J, A)                                     # (B*J,A)
        position = torch.where((picks >= 0)[..., None], local.float()[picks.clamp(min=0)], torch.full((), FAR_ANCHOR, device=local.device))
        with torch.no_grad():
            cell = (local.float()[:, None] - position[group]).norm(dim=-1).argmin(dim=-1)  # nearest anchor of its joint
        pooled = _group_max(h, group * A + cell, B * J * A)
        filled = torch.isfinite(pooled[:, 0])                                                 # repeated anchors own no row
        latents = torch.where(filled[:, None], self.to_anchor(torch.where(filled[:, None], pooled, torch.zeros_like(pooled))), 0)
        position = torch.where(filled.view(B * J, A)[..., None], position, torch.full((), FAR_ANCHOR, device=local.device))
        return codes, (position.view(B, J, A, 3), latents.view(B, J, A, -1))

    def _codes(self, pooled: torch.Tensor) -> torch.Tensor:
        """(B,J,C) codes from per-joint pooled features (-inf for joints without points, which get empty_code)."""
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

    def decode(self, codes, joints, parents, joint_mask, query, frame_mask=None, frames=None) -> torch.Tensor:
        """
        (B,Q) occupancy logits: soft maximum over the k nearest joint segments of each query. frame_mask (default
        joint_mask) names the joints the frames are built from, when only some joints (joint_mask) are to be read;
        frames (origin (B,J,3), rotation (B,J,3,3), scale (B,J)) replaces them altogether.
        """
        _, logit = self.neighbour_logits(codes, joints, parents, joint_mask, query, frame_mask, frames)
        return self.temperature * torch.logsumexp(logit / self.temperature, dim=-1)

    def neighbour_logits(self, codes, joints, parents, joint_mask, query, frame_mask=None, frames=None) -> tuple:
        """(near (B,Q,k) the k nearest joints of each query, logit (B,Q,k) each one's logit), whose soft maximum decode is."""
        codes, anchors = codes if isinstance(codes, tuple) else (codes, None)
        origin, rot, scale = frames if frames is not None else joint_frames(joints, parents, joint_mask if frame_mask is None else frame_mask)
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
        features = torch.cat([position, c] + ([] if anchors is None else self._read_anchors(anchors, flat, local)), dim=-1)
        logit = self.decoder(features)[..., 0] - FAR_WIDTH * F.softplus((d - FAR) / FAR_WIDTH) * 50
        return near, torch.where(valid, logit, torch.full_like(logit, MASKED))

    def _read_anchors(self, anchors, flat, local) -> list:
        """[(B,Q,k,anchor_dim) distance-weighted latents of the nearest anchors of each neighbour, (B,Q,k,4) offset and its norm]."""
        position, latents = anchors
        B, J, A, _ = position.shape
        Q, k = local.shape[1], local.shape[2]
        p = torch.gather(position.reshape(B, J, A * 3), 1, flat[..., None].expand(-1, -1, A * 3)).view(B, Q, k, A, 3)
        d2 = ((p - local.float()[..., None, :]) ** 2).sum(-1)                                # (B,Q,k,A)
        near_d2, near = d2.topk(min(self.anchor_read, A), dim=-1, largest=False)
        w = torch.softmax(-near_d2 / self.anchor_log_width.exp(), dim=-1)
        index = (flat.view(B, Q, k, 1) * A + near).reshape(B, -1)
        z = torch.gather(latents.reshape(B, J * A, -1), 1, index[..., None].expand(-1, -1, latents.shape[-1]))
        z = (w[..., None].to(z.dtype) * z.view(B, Q, k, near.shape[-1], -1)).sum(-2)
        centre = (w[..., None] * torch.gather(p, 3, near[..., None].expand(-1, -1, -1, -1, 3))).sum(-2)
        offset = torch.where((near_d2[..., :1] < FAR_ANCHOR), local.float() - centre, torch.zeros_like(centre))
        return [z.to(local.dtype), offset.to(local.dtype), offset.norm(dim=-1, keepdim=True).to(local.dtype)]

    def forward(self, surface, owners, joints, parents, joint_mask, query) -> torch.Tensor:
        return self.decode(self.encode(surface, owners, joints, parents, joint_mask), joints, parents, joint_mask, query)


def refine_codes(model: BoneFieldAE, codes, joints, parents, joint_mask, query, occ, steps: int = 50, lr: float = 1e-2,
                 prior: float = 0.0):
    """
    The encoder's codes (and anchor latents; anchor positions stay) optimised by Adam on labelled queries (B,Q,3) /
    occ (B,Q) with the model frozen, prior * the mean squared step from the encoder's codes pulling them back
    (DeepSDF's auto-decoding started from the encoder, as in Mending). The encoder alone leaves a large amortization
    gap on held-out queries (trial 12: near-query accuracy 83% -> 91.5% after 200 steps).
    """
    start = [codes] if not isinstance(codes, tuple) else [codes[0], codes[1][1]]
    free = [c.detach().clone().requires_grad_(True) for c in start]
    pack = lambda f: f[0] if len(f) == 1 else (f[0], (codes[1][0], f[1]))
    opt = torch.optim.Adam(free, lr=lr)
    target = occ.float()
    with torch.enable_grad():
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(model.decode(pack(free), joints, parents, joint_mask, query).float(), target)
            if prior:
                loss = loss + prior * sum(((f - s.detach()) ** 2).mean() for f, s in zip(free, start))
            grads = torch.autograd.grad(loss, free)
            for f, g in zip(free, grads):
                f.grad = g
            opt.step()
    return pack([f.detach() for f in free])

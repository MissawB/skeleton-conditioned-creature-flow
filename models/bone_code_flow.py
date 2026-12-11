"""
Flow matching of the field auto-encoder's codes: from a skeleton and a shape code, each joint's code and anchors (position
and latent). Tokens have fixed places (joint, then anchor rank), so noise and target pair up independently, with no optimal
transport. A block attends within each joint's tokens, then between joints through their code token. The noise depends on
the seed and the joint index only: one seed gives one creature, whatever else is in the batch.
"""
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.point_dit import TimestepEmbedder
from models.shape_encoder import ShapeEncoder
from models.skeleton_graph import SkeletonGraphEncoder

def normalize_stats(targets: dict) -> dict:
    """Per-dimension mean and std over all joints of {uuid: {codes, positions, latents}}, as float32 arrays."""
    out = {}
    for key in ("codes", "positions", "latents"):
        values = np.concatenate([t[key].reshape(-1, t[key].shape[-1]).astype(np.float64) for t in targets.values()])
        out[f"{key}_mean"] = values.mean(0).astype(np.float32)
        out[f"{key}_std"] = np.maximum(values.std(0), 1e-3).astype(np.float32)
    return out

class _Block(nn.Module):
    """AdaLN attention over the tokens of each joint, then over the joints' code tokens, then a feed-forward."""
    def __init__(self, hidden: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.within = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.between = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden))
        self.drop = nn.Dropout(dropout)    # on the feed-forward's output: no weight renamed, old checkpoints still load
        self.norms = nn.ModuleList([nn.LayerNorm(hidden, elementwise_affine=False) for _ in range(3)])
        self.modulation = nn.Linear(hidden, 6 * hidden)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, joint_mask: torch.Tensor) -> torch.Tensor:
        """x (V,T,H) tokens of the V valid joints of the batch; cond (B,H); joint_mask (B,J)."""
        B, J = joint_mask.shape
        m = self.modulation(cond).chunk(6, dim=-1)                                 # (B,H) each
        batch = torch.arange(B, device=x.device)[:, None].expand(B, J)[joint_mask]  # (V,)
        scale = lambda i: (1 + m[i][batch])[:, None]
        shift = lambda i: m[i + 1][batch][:, None]
        h = self.norms[0](x) * scale(0) + shift(0)
        x = x + self.within(h, h, h, need_weights=False)[0]
        codes = self.norms[1](x[:, 0]) * scale(2)[:, 0] + shift(2)[:, 0]
        padded = torch.zeros(B, J, x.shape[-1], device=x.device, dtype=x.dtype)
        padded[joint_mask] = codes
        attended = self.between(padded, padded, padded, key_padding_mask=~joint_mask, need_weights=False)[0]
        x = torch.cat([x[:, :1] + attended[joint_mask][:, None], x[:, 1:]], dim=1)
        return x + self.drop(self.ffn(self.norms[2](x) * scale(4) + shift(4)))

class BoneCodeDenoiser(nn.Module):
    def __init__(self, hidden: int = 256, layers: int = 6, heads: int = 8, anchors: int = 16, code_dim: int = 128,
                 anchor_dim: int = 64, z_dim: int = 64, skeleton_layers: int = 2, local_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        self.anchors, self.code_dim, self.anchor_dim, self.z_dim, self.local_dim = anchors, code_dim, anchor_dim, z_dim, local_dim
        self.code_in = nn.Linear(code_dim, hidden)
        self.anchor_in = nn.Linear(3 + anchor_dim, hidden)
        self.rank = nn.Parameter(torch.randn(anchors + 1, hidden) * 0.02)
        self.skeleton = SkeletonGraphEncoder(hidden, num_layers=skeleton_layers, num_heads=4)
        self.time = TimestepEmbedder(hidden)
        self.z_proj = nn.Linear(z_dim, hidden)
        if local_dim:            # a code per joint, added to that joint's tokens; zero at first, so that weights of a model
            self.local_in = nn.Linear(local_dim, hidden)     # without it start the same
            nn.init.zeros_(self.local_in.weight)
            nn.init.zeros_(self.local_in.bias)
        self.cond_norm = nn.LayerNorm(hidden)       # unnormalised AdaLN conditions wrecked the step 2a runs around epoch 6
        self.blocks = nn.ModuleList([_Block(hidden, heads, dropout) for _ in range(layers)])   # dropout: inside the blocks, no new weights
        self.final = nn.LayerNorm(hidden)
        self.code_out = nn.Linear(hidden, code_dim)
        self.anchor_out = nn.Linear(hidden, 3 + anchor_dim)
        nn.init.zeros_(self.code_out.weight)
        nn.init.zeros_(self.code_out.bias)
        nn.init.zeros_(self.anchor_out.weight)
        nn.init.zeros_(self.anchor_out.bias)

    def forward(self, codes_t, positions_t, latents_t, t, joints, parents, presence, joint_mask, z, local=None) -> tuple:
        """Velocities (B,J,C), (B,J,A,3), (B,J,A,D); padded joints get zero. local (B,J,local_dim): a code per joint."""
        tokens, whole = self.skeleton(joints, parents, presence, joint_mask)
        cond = self.cond_norm(self.time(t) + self.z_proj(z) + whole)
        x = torch.cat([self.code_in(codes_t)[joint_mask][:, None],
                       self.anchor_in(torch.cat([positions_t, latents_t], dim=-1))[joint_mask]], dim=1)
        x = x + self.rank + tokens[joint_mask][:, None]
        if local is not None:
            x = x + self.local_in(local.to(x.dtype))[joint_mask][:, None]
        for block in self.blocks:
            x = block(x, cond, joint_mask)
        x = self.final(x)
        v_codes = torch.zeros_like(codes_t)
        v_anchors = torch.zeros(*positions_t.shape[:3], 3 + self.anchor_dim, device=x.device, dtype=codes_t.dtype)
        v_codes[joint_mask] = self.code_out(x[:, 0]).to(codes_t.dtype)
        v_anchors[joint_mask] = self.anchor_out(x[:, 1:]).to(codes_t.dtype)
        return v_codes, v_anchors[..., :3], v_anchors[..., 3:]

class BoneCodeFlow(nn.Module):
    def __init__(self, denoiser: BoneCodeDenoiser, shape_encoder: ShapeEncoder, z_dropout: float = 0.1):
        super().__init__()
        self.denoiser, self.shape_encoder, self.z_dropout = denoiser, shape_encoder, z_dropout
        self.null_z = nn.Parameter(torch.zeros(denoiser.z_dim))
        for name, size in (("code", denoiser.code_dim), ("position", 3), ("latent", denoiser.anchor_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def set_stats(self, stats: dict) -> None:
        """Normalization from normalize_stats, saved with the checkpoint."""
        for name, key in (("code", "codes"), ("position", "positions"), ("latent", "latents")):
            getattr(self, f"{name}_mean").copy_(torch.as_tensor(stats[f"{key}_mean"]))
            getattr(self, f"{name}_std").copy_(torch.as_tensor(stats[f"{key}_std"]))

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """Deterministic shape code (the mean only: a stochastic z collapsed in step 2a)."""
        return self.shape_encoder(points)[0]

    def loss(self, batch: dict, head_weight: float = 1.0) -> torch.Tensor:
        """
        Flow matching loss over the real joints. With head_weight != 1 and a (B,J) bool batch["head"], each joint's mean
        squared error counts head_weight times for head joints: a weighted mean of per-joint errors, equal to the plain
        loss at head_weight 1 since every joint holds as many values.
        """
        def conditions():
            z = self.encode(batch["points"])
            if self.z_dropout:
                z = torch.where((torch.rand(len(z), device=z.device) < self.z_dropout)[:, None], self.null_z.to(z.dtype), z)
            return {"z": z}
        return self._flow_loss(batch, conditions, head_weight)

    def _flow_loss(self, batch: dict, conditions, head_weight: float = 1.0) -> torch.Tensor:
        """The loss of loss, the denoiser's conditions given by conditions(), called once the noise and times are drawn."""
        mask = batch["joint_mask"]
        x1 = ((batch["codes"] - self.code_mean) / self.code_std,
              (batch["positions"] - self.position_mean) / self.position_std,
              (batch["latents"] - self.latent_mean) / self.latent_std)
        x0 = tuple(torch.randn_like(x) for x in x1)
        t = torch.rand(len(mask), device=mask.device)
        at = lambda a, b: torch.lerp(a, b, t.view(-1, *[1] * (a.dim() - 1)))
        x_t = tuple(at(a, b) for a, b in zip(x0, x1))
        v = self.denoiser(*x_t, t, batch["joints"], batch["parents"], batch["presence"], mask, **conditions())
        if head_weight == 1.0 or "head" not in batch:
            return sum(F.mse_loss(p[mask], (b - a)[mask]) for p, a, b in zip(v, x0, x1)) / 3
        w = (1.0 + (head_weight - 1.0) * batch["head"].float())[mask]
        per_joint = lambda p, a, b: ((p - (b - a)) ** 2).float().flatten(2).mean(-1)[mask]
        return sum((w * per_joint(p, a, b)).sum() / w.sum() for p, a, b in zip(v, x0, x1)) / 3

    def _noise(self, seed: int, J: int, device) -> tuple:
        """Noise (J,C), (J,A,3), (J,A,D) drawn joint by joint, so that it depends on neither the padding nor the batch."""
        d = self.denoiser
        draws = []
        for j in range(J):
            g = torch.Generator().manual_seed(seed * 1000003 + j)
            draws.append(torch.randn(d.code_dim + d.anchors * (3 + d.anchor_dim), generator=g))
        n = torch.stack(draws).to(device)
        anchors = n[:, d.code_dim:].view(J, d.anchors, 3 + d.anchor_dim)
        return n[:, :d.code_dim], anchors[..., :3], anchors[..., 3:]

    @torch.no_grad()
    def sample(self, joints, parents, presence, joint_mask, z: Optional[torch.Tensor], seed: int, steps: int = 50,
               guidance: float = 1.0) -> tuple:
        """
        (codes, (positions, latents)), readable by BoneFieldAE.decode; z=None samples without shape code. Euler steps.
        guidance w != 1 with a code z: classifier-free guidance on the code, v = v_null + w (v_z - v_null), the null code
        being the one the training drops to (z_dropout); w = 0 is the sample without code, w > 1 pushes toward z.
        """
        B = joint_mask.shape[0]
        null = self.null_z[None].expand(B, -1)
        guided = z is not None and guidance != 1.0
        if z is None:
            z = null
        return self._euler(joints, parents, presence, joint_mask, {"z": z}, {"z": null.to(z.dtype)} if guided else None,
                           seed, steps, guidance)

    def _euler(self, joints, parents, presence, joint_mask, cond: dict, null: Optional[dict], seed: int, steps: int,
               guidance: float) -> tuple:
        """Euler integration from the seed's noise under the denoiser's conditions cond, guided away from null if given."""
        B, J = joint_mask.shape
        x = tuple(n[None].expand(B, *n.shape).clone() for n in self._noise(seed, J, joints.device))
        for i in range(steps):
            t = torch.full((B,), i / steps, device=joints.device)
            v = self.denoiser(*x, t, joints, parents, presence, joint_mask, **cond)
            if null is not None:
                v_null = self.denoiser(*x, t, joints, parents, presence, joint_mask, **null)
                v = tuple(n + guidance * (c - n) for c, n in zip(v, v_null))
            x = tuple(a + b / steps for a, b in zip(x, v))
        return (x[0] * self.code_std + self.code_mean,
                (x[1] * self.position_std + self.position_mean, x[2] * self.latent_std + self.latent_mean))

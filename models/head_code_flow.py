"""
Head code generator with a code per bone (reports/État de l'art têtes nettes.md, §10): the bone code flow on the head
alone (its subtree plus the neck joint above), each joint conditioned by a small code read from its own points in its own
frame instead of a single shape code for the whole creature. The global shape code stays, as in code_flow, so that the
weights of code_flow are a starting point; the joint codes are dropped together to a learned null code (local_dropout),
for the control without them and for guidance on them.
"""
from typing import Optional
import torch
import torch.nn as nn
from models.bone_code_flow import BoneCodeDenoiser, BoneCodeFlow
from models.shape_encoder import ShapeEncoder


class LocalBoneEncoder(nn.Module):
    """A code per joint from up to K points of that joint, given in its frame (a PointNet with max and mean pooling)."""
    def __init__(self, local_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.local_dim = local_dim
        self.point_mlp = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 2 * hidden))
        self.head = nn.Sequential(nn.Linear(4 * hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, local_dim))
        self.empty = nn.Parameter(torch.zeros(local_dim))

    def forward(self, local: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """local (B,J,K,3) the joint's points, the first count (B,J) real; (B,J,local_dim), a learned code for no point."""
        K = local.shape[2]
        valid = torch.arange(K, device=local.device) < count[..., None]                    # (B,J,K)
        feat = self.point_mlp(local)
        has = (count > 0)[..., None]
        top = torch.where(has, feat.masked_fill(~valid[..., None], float("-inf")).max(2).values, torch.zeros_like(feat[:, :, 0]))
        mean = (feat * valid[..., None]).sum(2) / count.clamp(min=1)[..., None].to(feat.dtype)
        code = self.head(torch.cat([top, mean], dim=-1))
        return torch.where(has, code, self.empty.to(code.dtype).expand_as(code))


class HeadCodeFlow(BoneCodeFlow):
    def __init__(self, denoiser: BoneCodeDenoiser, shape_encoder: ShapeEncoder, local_encoder: LocalBoneEncoder,
                 z_dropout: float = 0.1, local_dropout: float = 0.1):
        assert denoiser.local_dim == local_encoder.local_dim, "the denoiser reads codes of another size"
        super().__init__(denoiser, shape_encoder, z_dropout)
        self.local_encoder, self.local_dropout = local_encoder, local_dropout
        self.null_local = nn.Parameter(torch.zeros(local_encoder.local_dim))

    def encode_local(self, local: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        return self.local_encoder(local, count)

    def loss(self, batch: dict, head_weight: float = 1.0) -> torch.Tensor:
        """Flow matching loss over the joints of the head crop; batch["local"], batch["local_count"] give their points."""
        def conditions():
            z = self.encode(batch["points"])
            if self.z_dropout:
                z = torch.where((torch.rand(len(z), device=z.device) < self.z_dropout)[:, None], self.null_z.to(z.dtype), z)
            local = self.encode_local(batch["local"], batch["local_count"])
            if self.local_dropout:
                drop = torch.rand(len(local), device=local.device) < self.local_dropout
                local = torch.where(drop[:, None, None], self.null_local.to(local.dtype), local)
            return {"z": z, "local": local}
        return self._flow_loss(batch, conditions, head_weight)

    @torch.no_grad()
    def sample(self, joints, parents, presence, joint_mask, z: Optional[torch.Tensor], seed: int, steps: int = 50,
               guidance: float = 1.0, local: Optional[torch.Tensor] = None) -> tuple:
        """
        (codes, (positions, latents)) of the crop's joints. local (B,J,local_dim) from encode_local, None for the null
        joint codes; z None for the null shape code. guidance w != 1 with joint codes: v = v_null + w (v_local - v_null),
        the null side keeping z and taking the null joint codes.
        """
        B, J = joint_mask.shape
        z = self.null_z[None].expand(B, -1) if z is None else z
        null_local = self.null_local.to(z.dtype).expand(B, J, -1)
        guided = local is not None and guidance != 1.0
        local = null_local if local is None else local
        return self._euler(joints, parents, presence, joint_mask, {"z": z, "local": local},
                           {"z": z, "local": null_local} if guided else None, seed, steps, guidance)

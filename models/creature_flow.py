"""Flow matching for creatures: free skeletons, online per-shape OT and a KL-regularised shape code z."""
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from models.creature_dit import CreatureDiT
from models.ot_gpu import ot_match
from models.shape_encoder import ShapeEncoder, kl_divergence, reparameterize

BATCH_TENSORS = ("points", "joints", "parents", "presence", "joint_mask")

def point_weights(points: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor, joint_mask: torch.Tensor,
                  far_weight: float, reach: float = 0.25, normalize: bool = True) -> torch.Tensor:
    """
    (B, N) loss weights, 1 + far_weight * clamp(d / reach, 0, 1) with d the distance to the skeleton (creature units):
    the parts without bones (wings, antennae, cubic corners) are what the single code lost. Normalised to a mean of 1
    per cloud so the loss keeps its scale.
    """
    from pipeline.creature_eval import distance_to_skeleton
    with torch.no_grad():
        d = torch.stack([distance_to_skeleton(p.float(), j.float(), par, m) for p, j, par, m in zip(points, joints, parents, joint_mask)])
        w = 1 + far_weight * (d / reach).clamp(0, 1)
        return w / w.mean(dim=1, keepdim=True) if normalize else w

class CreatureModel(nn.Module):
    """Velocity network and shape encoder trained together (one optimizer, one EMA, one checkpoint)."""

    def __init__(self, dit: CreatureDiT, shape_encoder: ShapeEncoder):
        super().__init__()
        self.dit = dit
        self.shape_encoder = shape_encoder

    @property
    def data_scale(self) -> torch.Tensor:
        return self.dit.data_scale

class CreatureFlowMatching:
    def __init__(self, model: CreatureDiT, shape_encoder: ShapeEncoder, kl_weight: float = 1e-3,
                 z_drop_prob: float = 0.3, cond_drop_prob: float = 0.0, ot_iters: int = 20, online_ot: bool = True,
                 stochastic_z: bool = True, far_weight: float = 0.0):
        self.model = CreatureModel(model, shape_encoder)
        self.kl_weight = kl_weight
        # False: z is the encoder mean, no sampling noise and no KL. The noisy code was drowned out (|mu| ~ 0.05
        # against unit noise) and the model ignored it; chimeras blend real codes, so no prior is needed
        self.stochastic_z = stochastic_z
        self.far_weight = far_weight
        self.z_drop_prob = z_drop_prob
        self.cond_drop_prob = cond_drop_prob
        self.ot_iters = ot_iters
        self.online_ot = online_ot
        self.last_stats = {}

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """Shape code (mu) of clouds in data units."""
        return self.model.shape_encoder(points * self.model.data_scale)[0]

    def _shape_code(self, batch: dict, x_1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(z, kl) for the clouds being learned (x_1, already in data units)."""
        mu, logvar = self.model.shape_encoder(x_1)
        if not self.stochastic_z:
            return mu, torch.zeros((), device=x_1.device)
        return reparameterize(mu, logvar), kl_divergence(mu.float(), logvar.float())

    def loss_from_batch(self, batch: dict) -> torch.Tensor:
        device = self.model.data_scale.device
        points, joints, parents, presence, joint_mask = (batch[k].to(device) for k in BATCH_TENSORS)
        s = self.model.data_scale
        x_1, joints = points * s, joints * s
        B = x_1.shape[0]

        z, kl = self._shape_code(batch, x_1)
        # Without z the model must still grow a creature from the skeleton alone
        z = z * (torch.rand(B, device=device) >= self.z_drop_prob).view(B, *[1] * (z.dim() - 1))

        x_0 = torch.randn_like(x_1)
        if self.online_ot:
            with torch.autocast(device.type, enabled=False):
                x_0 = ot_match(x_0.float(), x_1.float(), iters=self.ot_iters).to(x_1.dtype)
        t = torch.rand(B, device=device)
        x_t = (1 - t.view(B, 1, 1)) * x_0 + t.view(B, 1, 1) * x_1
        cond_mask = torch.rand(B, device=device) >= self.cond_drop_prob if self.cond_drop_prob > 0 else None

        pred = self.model.dit(x_t, t, joints, parents, presence, joint_mask, z=z, cond_mask=cond_mask)
        err = (pred.float() - (x_1 - x_0).float()) ** 2
        if self.far_weight > 0:
            # Rows of err follow the target points x_1 (OT only reorders the noise)
            w = point_weights(points, batch["joints"].to(device), parents, joint_mask, self.far_weight)
            fm = (err.mean(dim=-1) * w).mean()
        else:
            fm = torch.mean(err)
        self.last_stats = {"fm": fm.item(), "kl": kl.item()}
        return fm + self.kl_weight * kl

    @torch.no_grad()
    def sample(self, joints: torch.Tensor, parents: torch.Tensor, presence: torch.Tensor, joint_mask: torch.Tensor,
               z: Optional[torch.Tensor] = None, num_points: int = 2048, num_steps: int = 10,
               record_trajectory: bool = False, generator: Optional[torch.Generator] = None,
               start: Optional[torch.Tensor] = None, t0: float = 0.0,
               regenerate: Optional[torch.Tensor] = None) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Euler integration from noise to a cloud in data units; z None generates from the skeleton alone. With a start cloud
        (B,N,3), integration begins at t0 from the noised start (1 - t0) noise + t0 start, as SDEdit (noise paired with the start by OT, as in training): a draft regenerated. A (B,N) bool regenerate redraws only its
        points: the others are set back on their own path (1 - t) noise + t start before each step and end exactly at the start.
        """
        if regenerate is not None and start is None:
            raise ValueError("regenerate needs a start cloud")
        self.model.eval()
        s = self.model.data_scale
        joints = joints * s
        B = joints.shape[0]
        x = torch.randn(B, num_points if start is None else start.shape[1], 3, device=joints.device, generator=generator)
        first = 0
        if start is not None:
            first = int(round(t0 * num_steps))
            x_1 = start.to(joints.device) * s
            if self.online_ot:          # the noise of a training path is paired with its cloud by OT; unpaired noise is off the paths
                seed = int(torch.randint(2 ** 31, (1,), device=x.device, generator=generator))
                with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []), torch.autocast(joints.device.type, enabled=False):
                    torch.manual_seed(seed)     # OT's random blocks drawn from the sample's generator: a fixed draw stays fixed
                    x = ot_match(x.float(), x_1.float(), iters=self.ot_iters).to(x_1.dtype)
            noise = x
            x = (1 - first / num_steps) * x + first / num_steps * x_1
        keep = None if regenerate is None else (~regenerate.to(joints.device).bool())[..., None]
        trajectory = [(x / s).cpu()] if record_trajectory else []
        for i in range(first, num_steps):
            t = torch.full((B,), i / num_steps, device=joints.device)
            if keep is not None:
                x = torch.where(keep, (1 - i / num_steps) * noise + i / num_steps * x_1, x)
            x = x + self.model.dit(x, t, joints, parents, presence, joint_mask, z=z) / num_steps
            if record_trajectory:
                trajectory.append((x / s).cpu())
        if keep is not None:
            return trajectory, torch.where(keep, start.to(x.device, x.dtype), x / s)
        return trajectory, x / s

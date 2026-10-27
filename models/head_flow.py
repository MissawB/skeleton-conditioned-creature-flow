"""Flow matching of head crops, conditioned on the local skeleton and on the frozen shape code of the whole creature."""
from typing import Tuple
import torch
from models.creature_dit import CreatureDiT
from models.creature_flow import CreatureFlowMatching
from models.shape_encoder import ShapeEncoder

class HeadFlowMatching(CreatureFlowMatching):
    """
    Same training and sampling as the body model, on heads in a local unit frame. z comes from the body model's
    encoder, frozen: the head and the body read the same code, so a blended z blends faces too (stage 3).
    """

    def __init__(self, model: CreatureDiT, body_encoder: ShapeEncoder, body_scale: float, z_drop_prob: float = 0.3,
                 ot_iters: int = 20):
        body_encoder.requires_grad_(False)
        super().__init__(model, body_encoder, z_drop_prob=z_drop_prob, ot_iters=ot_iters, stochastic_z=False)
        self.body_scale = body_scale

    @torch.no_grad()
    def encode_body(self, body_points: torch.Tensor) -> torch.Tensor:
        """Shape code of whole-creature clouds in creature units (eval mode: fixed subsample)."""
        encoder = self.model.shape_encoder.eval()
        return encoder(body_points.to(self.model.data_scale.device) * self.body_scale)[0]

    def _shape_code(self, batch: dict, x_1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode_body(batch["body_points"]).to(x_1.dtype), torch.zeros((), device=x_1.device)

def load_body_encoder(checkpoint: str, z_dim: int, **encoder_kwargs) -> Tuple[ShapeEncoder, float]:
    """Shape encoder and data scale of a body checkpoint (EMA weights)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["ema_state"]
    encoder = ShapeEncoder(z_dim=z_dim, **encoder_kwargs)
    encoder.load_state_dict({k[len("shape_encoder."):]: v for k, v in state.items() if k.startswith("shape_encoder.")})
    return encoder, float(state["dit.data_scale"])

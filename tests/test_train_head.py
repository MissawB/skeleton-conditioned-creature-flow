import torch
from models.creature_dit import CreatureDiT
from models.creature_flow import CreatureModel
from models.shape_encoder import ShapeEncoder
from scripts.train_head import build_head_flow


def test_build_head_flow_loads_the_body_encoder(tmp_path):
    torch.manual_seed(5)
    body = CreatureModel(CreatureDiT(hidden_dim=32, num_layers=1, num_heads=4, z_dim=8, data_scale=3.1), ShapeEncoder(z_dim=8))
    torch.save({"ema_state": body.state_dict()}, tmp_path / "body.pt")
    cfg = {"body_checkpoint": str(tmp_path / "body.pt"),
           "model": {"hidden_dim": 32, "num_layers": 1, "num_heads": 4, "z_dim": 8, "data_scale": 2.0},
           "training": {"z_drop_prob": 0.3, "ot_iters": 5}}
    fm = build_head_flow(cfg)
    assert abs(fm.body_scale - 3.1) < 1e-6 and abs(fm.model.data_scale.item() - 2.0) < 1e-6
    for k, v in body.shape_encoder.state_dict().items():
        assert torch.equal(fm.model.shape_encoder.state_dict()[k], v)

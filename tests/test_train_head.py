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


def test_build_head_flow_with_head_code_trains_its_own_encoder():
    from models.creature_flow import CreatureFlowMatching
    from models.head_flow import HeadFlowMatching
    cfg = {"model": {"hidden_dim": 32, "num_layers": 1, "num_heads": 4, "z_dim": 8, "data_scale": 2.0, "head_code": True},
           "training": {"z_drop_prob": 0.0, "ot_iters": 5}}
    torch.manual_seed(0)
    fm = build_head_flow(cfg)
    assert isinstance(fm, CreatureFlowMatching) and not isinstance(fm, HeadFlowMatching) and not fm.stochastic_z
    assert all(p.requires_grad for p in fm.model.shape_encoder.parameters())
    points = torch.rand(2, 256, 3) * 2 - 1
    batch = {"points": points, "joints": torch.zeros(2, 1, 3), "parents": torch.full((2, 1), -1),
             "presence": torch.ones(2, 1), "joint_mask": torch.ones(2, 1, dtype=torch.bool)}
    seen = {}
    fm.model.dit.z_proj.register_forward_hook(lambda m, i, o: seen.update(z=i[0].detach().clone()))
    fm.model.eval()
    fm.loss_from_batch(batch)
    assert torch.allclose(seen["z"], fm.model.shape_encoder(points * 2.0)[0], atol=1e-6)

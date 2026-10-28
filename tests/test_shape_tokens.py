import torch
from models.shape_tokens import ShapeTokenEncoder
from scripts.train_axl import build_flow


def test_token_encoder_shapes_and_eval_determinism():
    enc = ShapeTokenEncoder(num_tokens=8, token_dim=16, hidden_dim=32, num_points=256).eval()
    x = torch.rand(2, 1000, 3)
    a, logvar = enc(x)
    b, _ = enc(x)
    assert a.shape == (2, 8, 16) and logvar.shape == a.shape and torch.equal(a, b)


def test_token_encoder_small_cloud():
    enc = ShapeTokenEncoder(num_tokens=8, token_dim=16, hidden_dim=32, num_points=2048).eval()
    assert enc(torch.rand(1, 512, 3))[0].shape == (1, 8, 16)


def tiny_cfg(num_shape_tokens):
    return {"model": {"hidden_dim": 32, "num_layers": 2, "num_heads": 4, "z_dim": 16, "data_scale": 3.5,
                      "num_shape_tokens": num_shape_tokens, "encoder_points": 128},
            "training": {"z_drop_prob": 0.5, "ot_iters": 5, "stochastic_z": False, "kl_weight": 0.001}}


def tiny_batch(B=2, N=64, J=5):
    g = torch.Generator().manual_seed(0)
    parents = torch.tensor([-1] + [i // 2 for i in range(J - 1)]).expand(B, -1).clone()
    return {"points": torch.rand(B, N, 3, generator=g) - 0.5, "joints": torch.rand(B, J, 3, generator=g) - 0.5,
            "parents": parents, "presence": torch.ones(B, J), "joint_mask": torch.ones(B, J, dtype=torch.bool)}


def test_token_flow_trains_one_step():
    fm = build_flow(tiny_cfg(8))
    loss = fm.loss_from_batch(tiny_batch())
    loss.backward()
    assert torch.isfinite(loss) and fm.model.shape_encoder.queries.grad is not None
    assert fm.encode(tiny_batch()["points"]).shape == (2, 8, 16)


def test_build_flow_reads_the_checkpointing_threshold():
    cfg = tiny_cfg(0)
    assert build_flow(cfg).model.dit.checkpoint_above_joints == 128
    cfg["model"]["checkpoint_above_joints"] = 80
    assert build_flow(cfg).model.dit.checkpoint_above_joints == 80

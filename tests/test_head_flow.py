import numpy as np
import pyarrow.parquet as pq
import torch
from data.axl.build import build_split
from data.axl.dataset import AXLDataset, collate_skeletons
from data.axl.head import HeadDataset, collate_heads
from data.smal_quadrupeds import JOINT_NAMES, PARENT_INDICES, SMALQuadrupedGenerator
from models.creature_dit import CreatureDiT
from models.creature_flow import CreatureFlowMatching, CreatureModel
from models.head_flow import HeadFlowMatching, load_body_encoder
from models.shape_encoder import ShapeEncoder
from pipeline.trainer import Trainer
from tests.axl_fixtures import prism_model, write_mirror

CREATURE_LOSS = 0.6063827872276306   # measured before _shape_code was extracted


def _cache(tmp_path):
    joints = SMALQuadrupedGenerator(seed=0).generate_instance("felidae")["joints"]
    models = [prism_model(joints, np.array(PARENT_INDICES), "quad", joint_names=JOINT_NAMES),
              prism_model(np.array([[0, 0, 0], [0.5, 0.2, 0]]), np.array([-1, 0]), "stick")]
    write_mirror(tmp_path / "mirror", "train", models, {"quad": ["animal"], "stick": ["character"]})
    build_split("train", tmp_path / "cache", num_points=512, open_fn=lambda p: pq.ParquetFile(tmp_path / "mirror" / p))
    return str(tmp_path / "cache")


def _head_flow(z_drop_prob=0.0):
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, data_scale=2.0)
    return HeadFlowMatching(dit, ShapeEncoder(z_dim=8, hidden_dim=32, num_points=128), body_scale=3.5, z_drop_prob=z_drop_prob)


def test_shape_code_refactor_keeps_creature_loss(tmp_path):
    ds = AXLDataset(_cache(tmp_path), "train", num_points=128, augment=False)
    np.random.seed(0)
    batch = collate_skeletons([ds[0], ds[1]])
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, data_scale=2.0)
    fm = CreatureFlowMatching(dit, ShapeEncoder(z_dim=8, hidden_dim=32, num_points=128), z_drop_prob=0.3)
    torch.manual_seed(1)
    loss = fm.loss_from_batch(batch).item()
    assert CREATURE_LOSS is not None and abs(loss - CREATURE_LOSS) < 1e-6


def test_head_z_is_the_frozen_body_code(tmp_path):
    ds = HeadDataset(_cache(tmp_path), "train", head_points=128, body_points=256, augment=True, min_head_points=10)
    batch = collate_heads([ds[0], ds[0]])
    fm = _head_flow(z_drop_prob=0.0)
    seen = {}
    fm.model.dit.z_proj.register_forward_hook(lambda m, i, o: seen.update(z=i[0].detach().clone()))
    fm.model.train()
    fm.loss_from_batch(batch)
    enc = fm.model.shape_encoder.eval()
    expected = enc(batch["body_points"] * 3.5)[0]
    assert torch.allclose(seen["z"], expected, atol=1e-6)
    assert torch.allclose(fm.encode_body(batch["body_points"]), expected, atol=1e-6)


def test_body_encoder_stays_frozen(tmp_path):
    ds = HeadDataset(_cache(tmp_path), "train", head_points=128, body_points=256, augment=True, min_head_points=10)
    fm = _head_flow(z_drop_prob=0.3)
    before = {k: v.clone() for k, v in fm.model.shape_encoder.state_dict().items()}
    trainer = Trainer(fm, ds, batch_size=1, lr=1e-3, checkpoint_dir=str(tmp_path / "ck"), device="cpu", collate_fn=collate_heads)
    for epoch in range(3):
        trainer.train_epoch(epoch)
    assert trainer.skipped_steps == 0
    for name, model in (("live", fm.model), ("ema", trainer.ema.model)):
        for k, v in model.shape_encoder.state_dict().items():
            assert torch.equal(v, before[k]), (name, k)
    assert not any(p.requires_grad for p in fm.model.shape_encoder.parameters())


def test_forest_local_skeleton_is_finite():
    fm = _head_flow(z_drop_prob=0.0)
    forest = {"joints": torch.tensor([[0.0, 0, 0], [0.3, 0.1, 0], [-0.5, -0.5, 0], [-0.7, -0.6, 0]]),
              "parents": torch.tensor([-1, 0, -1, 2]), "presence": torch.ones(4)}
    single = {"joints": torch.zeros(1, 3), "parents": torch.tensor([-1]), "presence": torch.ones(1)}
    items = [dict(s, points=torch.randn(64, 3).clamp(-1, 1), body_points=torch.randn(128, 3) * 0.3,
                  center=torch.zeros(3), group=torch.tensor(0), uuid=u) for s, u in ((forest, "f"), (single, "s"))]
    batch = collate_heads(items)
    loss = fm.loss_from_batch(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in fm.model.dit.parameters() if p.grad is not None)


def test_load_body_encoder_reads_the_ema_encoder_and_scale(tmp_path):
    torch.manual_seed(3)
    body = CreatureModel(CreatureDiT(hidden_dim=32, num_layers=1, num_heads=4, z_dim=8, data_scale=2.7),
                         ShapeEncoder(z_dim=8, hidden_dim=32, num_points=128))
    torch.save({"ema_state": body.state_dict()}, tmp_path / "body.pt")
    enc, scale = load_body_encoder(str(tmp_path / "body.pt"), z_dim=8, hidden_dim=32, num_points=128)
    assert abs(scale - 2.7) < 1e-6
    for k, v in body.shape_encoder.state_dict().items():
        assert torch.equal(enc.state_dict()[k], v)

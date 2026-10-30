import torch
from models.bone_fields import BoneFieldAE, joint_frames


def _toy_batch(n=64):
    g = torch.Generator().manual_seed(0)
    joints = torch.tensor([[[0., 0, 0], [0., 0.4, 0], [0.3, 0.6, 0]]])
    parents = torch.tensor([[-1, 0, 1]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    surface = torch.rand(1, n, 3, generator=g) * 0.6
    owners = torch.randint(0, 3, (1, n), generator=g)
    return surface, owners, joints, parents, mask


def test_bone_frames_handle_zero_length():
    joints = torch.tensor([[[0., 0, 0], [0., 0, 0], [0., 1, 0]]])
    parents = torch.tensor([[-1, 0, 1]])
    o, R, s = joint_frames(joints, parents, torch.ones(1, 3, dtype=torch.bool))
    assert torch.isfinite(R).all() and torch.isfinite(s).all()
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(1, 3, 3, 3), atol=1e-5)
    assert (s >= 0.05).all() and torch.equal(o, joints)


def test_far_query_is_outside_and_finite():
    out = BoneFieldAE()(*_toy_batch(), query=torch.tensor([[[50., 50, 50]]]))
    assert torch.isfinite(out).all() and (out < 0).all()


def test_joint_without_points_gets_empty_code():
    surface, owners, joints, parents, mask = _toy_batch()
    owners[:] = 1                                   # every point on joint 1, none on joints 0 and 2
    codes = BoneFieldAE().encode(surface, owners, joints, parents, mask)
    assert torch.equal(codes[0, 0], codes[0, 2]) and not torch.equal(codes[0, 0], codes[0, 1])
    assert torch.isfinite(codes).all()


def test_padded_joints_are_ignored():
    torch.manual_seed(0)
    m = BoneFieldAE().eval()
    surface, owners, joints, parents, mask = _toy_batch()
    pj = torch.cat([joints, torch.zeros(1, 3, 3)], 1)
    pp = torch.cat([parents, torch.full((1, 3), -2)], 1)
    pm = torch.cat([mask, torch.zeros(1, 3, dtype=torch.bool)], 1)
    q = torch.rand(1, 50, 3) * 0.8 - 0.1
    assert torch.allclose(m(surface, owners, joints, parents, mask, q), m(surface, owners, pj, pp, pm, q), atol=1e-5)


def _sticks(n_query=2048, g=None):
    # two thin parallel sticks 0.06 apart, each on its own joint
    joints = torch.tensor([[[-0.03, 0, 0], [-0.03, 0.5, 0], [0.03, 0, 0], [0.03, 0.5, 0]]])
    parents = torch.tensor([[-1, 0, -1, 2]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    t = torch.rand(1, 512, generator=g) * 0.5
    a = torch.rand(1, 512, generator=g) * 6.2832
    side = (torch.arange(512) % 2).float()[None]
    surface = torch.stack([(side * 2 - 1) * 0.03 + 0.015 * torch.cos(a), t, 0.015 * torch.sin(a)], -1)
    owners = (side * 2).long()
    q = torch.cat([torch.rand(1, n_query // 2, 3, generator=g) * torch.tensor([0.2, 0.6, 0.1]) - torch.tensor([0.1, 0.05, 0.05]),
                   surface[:, torch.randint(0, 512, (n_query // 2,), generator=g)] + 0.01 * torch.randn(1, n_query // 2, 3, generator=g)], 1)
    dx = torch.minimum((q[..., 0] + 0.03).abs(), (q[..., 0] - 0.03).abs())
    occ = (torch.sqrt(dx ** 2 + q[..., 2] ** 2) < 0.015) & (q[..., 1] > 0) & (q[..., 1] < 0.5)
    return surface, owners, joints, parents, mask, q, occ


def test_overfits_two_parallel_sticks():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = BoneFieldAE(code_dim=32, hidden=64)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(400):
        surface, owners, joints, parents, mask, q, occ = _sticks(g=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(surface, owners, joints, parents, mask, q), occ.float())
        opt.zero_grad(); loss.backward(); opt.step()
    probe = torch.tensor([[[0., 0.25, 0], [-0.03, 0.25, 0], [0.03, 0.25, 0]]])
    logit = m(surface, owners, joints, parents, mask, probe)[0]
    assert logit[0] < 0 and logit[1] > 0 and logit[2] > 0

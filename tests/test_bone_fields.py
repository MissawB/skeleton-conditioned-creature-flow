import pytest
import torch
from models.bone_fields import BoneFieldAE, farthest_points, joint_frames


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


@pytest.mark.parametrize("tokens", [0, 4])
def test_far_query_is_outside_and_finite(tokens):
    out = BoneFieldAE(tokens=tokens)(*_toy_batch(), query=torch.tensor([[[50., 50, 50]]]))
    assert torch.isfinite(out).all() and (out < 0).all()


def test_joint_without_points_gets_empty_code():
    surface, owners, joints, parents, mask = _toy_batch()
    owners[:] = 1                                   # every point on joint 1, none on joints 0 and 2
    codes = BoneFieldAE().encode(surface, owners, joints, parents, mask)
    assert torch.equal(codes[0, 0], codes[0, 2]) and not torch.equal(codes[0, 0], codes[0, 1])
    assert torch.isfinite(codes).all()


@pytest.mark.parametrize("tokens,neighbours,encoder", [(0, False, "mlp"), (4, False, "mlp"), (0, True, "mlp"), (0, False, "resnet"), (0, True, "resnet")])
def test_padded_joints_are_ignored(tokens, neighbours, encoder):
    torch.manual_seed(0)
    m = BoneFieldAE(tokens=tokens, neighbours=neighbours, encoder=encoder).eval()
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


@pytest.mark.parametrize("tokens,neighbours,encoder", [(0, False, "mlp"), (4, False, "mlp"), (0, True, "mlp"), (0, False, "resnet"), (0, True, "resnet")])
def test_overfits_two_parallel_sticks(tokens, neighbours, encoder):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = BoneFieldAE(code_dim=32, hidden=64, tokens=tokens, neighbours=neighbours, encoder=encoder)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(400):
        surface, owners, joints, parents, mask, q, occ = _sticks(g=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(surface, owners, joints, parents, mask, q), occ.float())
        opt.zero_grad(); loss.backward(); opt.step()
    probe = torch.tensor([[[0., 0.25, 0], [-0.03, 0.25, 0], [0.03, 0.25, 0]]])
    logit = m(surface, owners, joints, parents, mask, probe)[0]
    assert logit[0] < 0 and logit[1] > 0 and logit[2] > 0


def test_token_codes_hold_one_set_per_joint():
    surface, owners, joints, parents, mask = _toy_batch()
    owners[:] = 1
    codes = BoneFieldAE(code_dim=16, tokens=4).encode(surface, owners, joints, parents, mask)
    assert codes.shape == (1, 3, 4, 16) and torch.isfinite(codes).all()
    assert torch.equal(codes[0, 0], codes[0, 2]) and not torch.equal(codes[0, 0], codes[0, 1])


def test_token_codes_only_see_their_own_points():
    torch.manual_seed(0)
    m = BoneFieldAE(code_dim=16, tokens=4).eval()
    surface, owners, joints, parents, mask = _toy_batch()
    moved = surface.clone()
    moved[owners == 1] += 0.05                      # reshape joint 1 only
    a, b = m.encode(surface, owners, joints, parents, mask), m.encode(moved, owners, joints, parents, mask)
    assert torch.allclose(a[0, 0], b[0, 0], atol=1e-6) and torch.allclose(a[0, 2], b[0, 2], atol=1e-6)
    assert not torch.allclose(a[0, 1], b[0, 1], atol=1e-4)


def _chain():
    # four joints in a chain 0-1-2-3, each owning a few points around itself
    g = torch.Generator().manual_seed(0)
    joints = torch.tensor([[[0., 0, 0], [0., 0.3, 0], [0., 0.6, 0], [0., 0.9, 0]]])
    parents = torch.tensor([[-1, 0, 1, 2]])
    owners = torch.arange(4).repeat_interleave(16)[None]
    surface = joints[0, owners[0]][None] + 0.05 * torch.randn(1, 64, 3, generator=g)
    return surface, owners, joints, parents, torch.ones(1, 4, dtype=torch.bool)


@pytest.mark.parametrize("encoder", ["mlp", "resnet"])
def test_neighbour_codes_see_parent_and_children_only(encoder):
    torch.manual_seed(0)
    m = BoneFieldAE(code_dim=16, neighbours=True, encoder=encoder).eval()
    surface, owners, joints, parents, mask = _chain()
    moved = surface.clone()
    moved[owners == 2] += 0.03                      # reshape joint 2: joints 1, 2, 3 see it, joint 0 does not
    a, b = m.encode(surface, owners, joints, parents, mask), m.encode(moved, owners, joints, parents, mask)
    assert torch.allclose(a[0, 0], b[0, 0], atol=1e-6)
    for j in (1, 2, 3):
        assert not torch.allclose(a[0, j], b[0, j], atol=1e-4)


def test_joint_without_own_points_reads_its_neighbours():
    torch.manual_seed(0)
    m = BoneFieldAE(code_dim=16, neighbours=True).eval()
    surface, owners, joints, parents, mask = _chain()
    keep = owners[0] != 3                           # joint 3 owns nothing but its parent 2 has points
    codes = m.encode(surface[:, keep], owners[:, keep], joints, parents, mask)
    assert torch.isfinite(codes).all() and not torch.equal(codes[0, 3], m.empty_code)
    assert torch.isfinite(m(surface, owners, joints, parents, mask, torch.tensor([[[50., 50, 50]]]))).all()


def test_resnet_codes_only_see_their_own_points():
    torch.manual_seed(0)
    m = BoneFieldAE(code_dim=16, encoder="resnet").eval()
    surface, owners, joints, parents, mask = _chain()
    moved = surface.clone()
    moved[owners == 2] += 0.03                      # the per-joint pooling inside the blocks must not leak across joints
    a, b = m.encode(surface, owners, joints, parents, mask), m.encode(moved, owners, joints, parents, mask)
    for j in (0, 1, 3):
        assert torch.allclose(a[0, j], b[0, j], atol=1e-6)
    assert not torch.allclose(a[0, 2], b[0, 2], atol=1e-4)


def test_farthest_points_spread_within_each_group():
    local = torch.tensor([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0], [0., 5, 0], [0., 6, 0]])
    group = torch.tensor([0, 0, 0, 0, 2, 2])
    picks = farthest_points(local, group, 3, 3)
    assert picks[0].tolist() == [3, 0, 1] or picks[0].tolist() == [3, 0, 2]   # farthest from the joint, then spread
    assert set(picks[2].tolist()) == {4, 5} and picks[2, 0] == 5             # two rows: one repeated
    assert picks[1].tolist() == [-1, -1, -1]                                  # no rows


@pytest.mark.parametrize("neighbours", [False, True])
def test_anchored_model_ignores_padded_joints_and_far_queries(neighbours):
    torch.manual_seed(0)
    m = BoneFieldAE(encoder="resnet", neighbours=neighbours, anchors=4, anchor_dim=8).eval()
    surface, owners, joints, parents, mask = _toy_batch()
    pj = torch.cat([joints, torch.zeros(1, 3, 3)], 1)
    pp = torch.cat([parents, torch.full((1, 3), -2)], 1)
    pm = torch.cat([mask, torch.zeros(1, 3, dtype=torch.bool)], 1)
    q = torch.rand(1, 50, 3) * 0.8 - 0.1
    assert torch.allclose(m(surface, owners, joints, parents, mask, q), m(surface, owners, pj, pp, pm, q), atol=1e-5)
    far = m(surface, owners, joints, parents, mask, torch.tensor([[[50., 50, 50]]]))
    assert torch.isfinite(far).all() and (far < 0).all()
    codes, (position, latents) = m.encode(surface, owners, joints, parents, mask)
    assert position.shape == (1, 3, 4, 3) and latents.shape == (1, 3, 4, 8) and torch.isfinite(latents).all()


def test_anchors_only_see_their_own_points():
    torch.manual_seed(0)
    m = BoneFieldAE(code_dim=16, encoder="resnet", anchors=4, anchor_dim=8).eval()
    surface, owners, joints, parents, mask = _chain()
    moved = surface.clone()
    moved[owners == 2] += 0.03
    (_, (pa, za)), (_, (pb, zb)) = m.encode(surface, owners, joints, parents, mask), m.encode(moved, owners, joints, parents, mask)
    for j in (0, 1, 3):
        assert torch.allclose(pa[0, j], pb[0, j]) and torch.allclose(za[0, j], zb[0, j], atol=1e-6)
    assert not torch.allclose(za[0, 2], zb[0, 2], atol=1e-4)


def test_anchored_model_overfits_two_parallel_sticks():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = BoneFieldAE(code_dim=32, hidden=64, encoder="resnet", neighbours=True, anchors=4, anchor_dim=16)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(400):
        surface, owners, joints, parents, mask, q, occ = _sticks(g=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(surface, owners, joints, parents, mask, q), occ.float())
        opt.zero_grad(); loss.backward(); opt.step()
    probe = torch.tensor([[[0., 0.25, 0], [-0.03, 0.25, 0], [0.03, 0.25, 0]]])
    logit = m(surface, owners, joints, parents, mask, probe)[0]
    assert logit[0] < 0 and logit[1] > 0 and logit[2] > 0
    assert m.anchor_log_width.grad is not None and m.to_anchor.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("anchors", [0, 4])
def test_refined_codes_fit_their_queries_and_the_prior_holds_them(anchors):
    from models.bone_fields import refine_codes
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = BoneFieldAE(code_dim=16, hidden=32, encoder="resnet", neighbours=True, anchors=anchors, anchor_dim=8)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(150):                            # a decoder that reads its codes
        surface, owners, joints, parents, mask, q, occ = _sticks(g=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(surface, owners, joints, parents, mask, q), occ.float())
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval().zero_grad(set_to_none=True)
    surface, owners, joints, parents, mask, q, occ = _sticks(g=g)
    with torch.no_grad():
        codes = m.encode(surface, owners, joints, parents, mask)
        noisy = lambda c: c + 0.5 * c.abs().mean() * torch.randn(c.shape, generator=g)
        codes = noisy(codes) if not anchors else (noisy(codes[0]), (codes[1][0], noisy(codes[1][1])))   # an encoder off target
    bce = lambda c: torch.nn.functional.binary_cross_entropy_with_logits(m.decode(c, joints, parents, mask, q), occ.float()).item()
    refined = refine_codes(m, codes, joints, parents, mask, q, occ, steps=50, lr=0.1)
    assert bce(refined) < 0.9 * bce(codes)
    held = refine_codes(m, codes, joints, parents, mask, q, occ, steps=50, lr=0.1, prior=1e6)
    first = lambda c: c[0] if isinstance(c, tuple) else c
    assert (first(held) - first(codes)).abs().max() < (first(refined) - first(codes)).abs().max() / 10
    assert all(p.grad is None for p in m.parameters())
    if anchors:
        assert torch.equal(refined[1][0], codes[1][0])      # anchor positions stay

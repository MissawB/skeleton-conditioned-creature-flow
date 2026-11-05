from types import SimpleNamespace
import numpy as np
import torch
from pipeline.field_blend import blended_logit, warp_to_parent

ABSENT, MEMBER = 0, 1

CHILD = torch.tensor([[0., 0, 0], [0., 1, 0], [1., 1, 0]])
PARENTS = torch.tensor([-1, 0, 1])


def _query(n=200):
    return torch.rand(n, 3, generator=torch.Generator().manual_seed(0)) * 2 - 0.5


def test_warp_is_identity_when_child_equals_parent():
    q = _query()
    warped, bone = warp_to_parent(q, CHILD, PARENTS, CHILD)
    assert torch.allclose(warped, q, atol=1e-5) and set(bone.tolist()) <= {1, 2}


def test_warp_keeps_the_offset_length():
    q = _query()
    moved = torch.tensor([[2., 0, 0], [2., 0, 3], [2., -2, 3]])          # other lengths and directions
    warped, bone = warp_to_parent(q, CHILD, PARENTS, moved)
    def offset(points, joints):
        a, b = joints[PARENTS[bone]], joints[bone]
        t = ((points - a) * (b - a)).sum(-1, keepdim=True) / (b - a).pow(2).sum(-1, keepdim=True)
        return (points - a - t.clamp(0, 1) * (b - a)).norm(dim=-1)
    assert torch.allclose(offset(warped, moved), offset(q, CHILD), atol=1e-4)


def test_warp_survives_an_opposite_bone():
    q = _query()
    flipped = CHILD * torch.tensor([1., -1, 1])
    warped, _ = warp_to_parent(q, CHILD, PARENTS, flipped)
    assert torch.isfinite(warped).all()


def _child(weights, role):
    return (SimpleNamespace(joints=CHILD.numpy(), parents=PARENTS.numpy(), part=np.zeros(3, int), weights=np.array([weights], float)),
            SimpleNamespace(pos=np.stack([CHILD.numpy()] * len(weights)), role=np.array(role, np.int8)))


def test_single_parent_blend_equals_its_field():
    q = _query()
    field = lambda p: p[:, 0] - 0.3
    child, union = _child([1.0], [[MEMBER] * 3])
    assert torch.allclose(blended_logit([field], q, child, union), field(q), atol=1e-5)


def test_weights_blend_the_parents():
    q = _query()
    child, union = _child([0.75, 0.25], [[MEMBER] * 3, [MEMBER] * 3])
    out = blended_logit([lambda p: torch.ones(len(p)), lambda p: torch.full((len(p),), 5.0)], q, child, union)
    assert torch.allclose(out, torch.full((len(q),), 2.0), atol=1e-5)


def test_absent_parent_does_not_count():
    q = _query()
    child, union = _child([0.5, 0.5], [[MEMBER] * 3, [ABSENT] * 3])
    out = blended_logit([lambda p: torch.ones(len(p)), lambda p: torch.full((len(p),), float("nan"))], q, child, union)
    assert torch.allclose(out, torch.ones(len(q)))


def test_bone_nobody_holds_is_outside():
    q = _query()
    child, union = _child([1.0], [[ABSENT] * 3])
    out = blended_logit([lambda p: torch.ones(len(p))], q, child, union)
    assert torch.isfinite(out).all() and (out < 0).all()


def test_pick_recipes_keeps_known_couples_and_completes():
    from scripts.field_blend_plates import pick_recipes
    known = [f"a{i}" for i in range(6)] + [f"h{i}" for i in range(6)]
    groups = {u: "animal" if u[0] == "a" else "humanoid" for u in known}
    couples, trios = pick_recipes(known, groups, [("a0", "h0", "x", "y"), ("gone", "h1", "x", "y")])
    assert couples[0] == ("a0", "h0") and len(couples) == 6 and not any("gone" in c for c in couples)
    assert all(a != b for a, b in couples) and len(trios) == 3 and all(len(set(t)) == 3 for t in trios)


def _small_field_model():
    from models.bone_fields import BoneFieldAE
    torch.manual_seed(0)
    return BoneFieldAE(code_dim=8, hidden=16, enc_layers=2, dec_layers=2, fourier=2, k_nearest=4, encoder="resnet", anchors=3, anchor_dim=4).eval()


def test_reprojection_reads_the_cloud_on_the_child_rig():
    from pipeline.field_blend import reprojected_logit
    model = _small_field_model()
    joints = torch.tensor([[0., 0, 0], [0., 1, 0], [1., 1, 0]])
    parents = torch.tensor([-1, 0, 1])
    # A cloud around each bone: the owners passed to the encoder are the children of the nearest bones
    cloud = torch.tensor([[0.05, 0.5, 0.], [0.5, 1.05, 0.], [0.9, 0.95, 0.]])
    seen = {}
    encode = model.encode
    def spy(surface, owners, *rest):
        seen["owners"] = owners
        return encode(surface, owners, *rest)
    model.encode = spy
    query = torch.tensor([[0., 0.5, 0.], [0.5, 1., 0.]])
    with torch.no_grad():
        fn = reprojected_logit(model, cloud, joints, parents)
        first = fn(query)
        other = reprojected_logit(model, cloud + 0.2, joints, parents)(query)
    assert seen["owners"].tolist()[0] == [1, 2, 2]
    assert first.shape == (2,) and torch.isfinite(first).all()
    assert not torch.allclose(first, other)


def test_reprojection_masks_the_joints_left_empty():
    from pipeline.field_blend import reprojected_logit
    model = _small_field_model()
    joints = torch.tensor([[0., 0, 0], [0., 1, 0], [1., 1, 0], [1., 2, 0]])
    parents = torch.tensor([-1, 0, 1, 2])
    g = torch.Generator().manual_seed(0)
    along = lambda a, b, n: a + torch.rand(n, 1, generator=g) * (b - a)
    # Two bones well covered, a third with a few stray points that must go back to the bones kept
    cloud = torch.cat([along(joints[0], joints[1], 40), along(joints[1], joints[2], 40), along(joints[2], joints[3], 3)])
    seen = {}
    encode, decode = model.encode, model.decode
    def spy_encode(surface, owners, joints, parents, mask):
        seen["owners"], seen["encoded"] = owners, mask
        return encode(surface, owners, joints, parents, mask)
    def spy_decode(codes, joints, parents, mask, query):
        seen["decoded"] = mask
        return decode(codes, joints, parents, mask, query)
    model.encode, model.decode = spy_encode, spy_decode
    with torch.no_grad():
        logits = reprojected_logit(model, cloud, joints, parents, min_points=16)(torch.tensor([[0., 0.5, 0.]]))
    assert seen["encoded"].tolist() == [[False, True, True, False]] and seen["decoded"].tolist() == [[False, True, True, False]]
    assert 3 not in seen["owners"][0].tolist()
    assert torch.isfinite(logits).all()

import torch
from data.axl.head import HEAD_RADIUS
from models.creature_dit import CreatureDiT
from models.head_flow import HeadFlowMatching
from models.shape_encoder import ShapeEncoder
from pipeline.face_pass import blend_head, generate_head, head_gap

CENTER = torch.tensor([0.2, 0.5, -0.1])


def _ball(n, radius, seed):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n, 3, generator=g)
    return CENTER + d / d.norm(dim=1, keepdim=True) * radius * torch.rand(n, 1, generator=g) ** (1 / 3)


def test_blend_removes_body_inside_and_head_outside():
    body, head = _ball(20000, 3 * HEAD_RADIUS, 0), _ball(5000, 1.3 * HEAD_RADIUS, 1)
    out = blend_head(body, head, CENTER, generator=torch.Generator().manual_seed(0))
    d_body, d_head = (body - CENTER).norm(dim=1), (head - CENTER).norm(dim=1)
    d_out = (out - CENTER).norm(dim=1)
    # Inside the inner radius only head points remain; beyond the radius every body point and no head point
    inner_out = out[d_out < 0.6 * HEAD_RADIUS]
    assert len(inner_out) == (d_head < 0.6 * HEAD_RADIUS).sum()
    far_body = body[d_body >= HEAD_RADIUS]
    assert (d_out >= HEAD_RADIUS).sum() == len(far_body)


def test_blend_fades_across_the_neck():
    body = _ball(200000, HEAD_RADIUS, 2)
    out = blend_head(body, torch.zeros(0, 3), CENTER, generator=torch.Generator().manual_seed(0))
    d, out_d = (body - CENTER).norm(dim=1) / HEAD_RADIUS, (out - CENTER).norm(dim=1) / HEAD_RADIUS
    edges = torch.linspace(0.6, 1.0, 5)
    shares = [(((out_d >= lo) & (out_d < hi)).sum() / ((d >= lo) & (d < hi)).sum()).item() for lo, hi in zip(edges[:-1], edges[1:])]
    assert all(a < b for a, b in zip(shares, shares[1:])) and shares[0] < 0.2 and shares[-1] > 0.8


def test_blend_with_no_body_points_near_the_head():
    body = CENTER + torch.tensor([[1.0, 0, 0], [0, -1.0, 0]])
    head = _ball(1000, HEAD_RADIUS, 4)
    out = blend_head(body, head, CENTER, generator=torch.Generator().manual_seed(0))
    assert len(out) >= 2 + ((head - CENTER).norm(dim=1) < 0.6 * HEAD_RADIUS).sum()
    assert torch.isfinite(out).all()


def _flow():
    torch.manual_seed(0)
    dit = CreatureDiT(hidden_dim=32, num_layers=1, num_heads=4, z_dim=8, data_scale=2.0)
    return HeadFlowMatching(dit, ShapeEncoder(z_dim=8, hidden_dim=32, num_points=128), body_scale=3.5)


def _skeleton():
    joints = torch.tensor([[0.0, 0, 0], [0, 0.3, 0], [0.2, 0.5, -0.1], [0.3, 0.55, -0.1]])
    return joints, torch.tensor([-1, 0, 1, 2]), torch.ones(4)


def test_generate_head_is_none_without_named_head():
    joints, parents, presence = _skeleton()
    assert generate_head(_flow(), joints, parents, presence, ["a", "b", "c", "d"], torch.zeros(1, 8), num_points=64) is None


def test_generate_head_lands_on_the_head_joint():
    joints, parents, presence = _skeleton()
    head = generate_head(_flow(), joints, parents, presence, ["root", "spine", "head", "jaw"], torch.zeros(1, 8),
                         num_points=256, generator=torch.Generator().manual_seed(0))
    assert head.shape == (256, 3)
    assert (head.mean(0) - joints[2]).norm() < HEAD_RADIUS


def test_head_gap_is_zero_on_the_real_head():
    real = _ball(4000, 2 * HEAD_RADIUS, 5)
    assert head_gap(real, real, CENTER) == 0.0


def test_paste_head_swaps_the_child_head_for_the_moved_parent_head():
    import numpy as np
    from data.axl.chimera_n import head_joints, union_skeleton
    from pipeline.face_pass import paste_head
    from pipeline.head_measure import head_mask, segment_transform
    from tests.test_chimera import dog
    d = dog()
    head = head_joints(union_skeleton([d]))
    rng = np.random.default_rng(0)
    child = rng.uniform(-1, 1, size=(3000, 3))
    parent = rng.uniform(-1, 1, size=(3000, 3))
    shift = np.array([0.0, 0.0, 2.0])                       # the parent stands elsewhere: its head must be moved back
    ends = (d.joints[1], d.joints[3])
    out = paste_head(child, d.joints, d.parents, head, parent + shift, d.joints + shift, d.parents, head,
                     (ends[0] + shift, ends[1] + shift), ends)
    body = child[~head_mask(child, d.joints, d.parents, head)]
    pasted = parent[head_mask(parent, d.joints, d.parents, head)]
    assert len(out) == len(body) + len(pasted)
    assert np.allclose(out[:len(body)], body) and np.allclose(out[len(body):], pasted)
    wider = paste_head(child, d.joints, d.parents, head, parent, d.joints, d.parents, head, ends, ends, neck_band=0.1)
    assert len(wider) > len(out)


def test_paste_head_child_cut_gives_back_a_parent_pasted_on_itself_whatever_its_own_head_zone():
    import numpy as np
    from data.axl.chimera_n import head_joints, union_skeleton
    from pipeline.face_pass import paste_head
    from tests.test_chimera import dog
    d = dog()
    head = head_joints(union_skeleton([d]))
    wide = head.copy()
    wide[int(d.parents[int(np.flatnonzero(head)[0])])] = True     # the parent's zone also takes the neck joint
    cloud = np.random.default_rng(0).uniform(-1, 1, size=(3000, 3))
    ends = (d.joints[1], d.joints[3])
    same = paste_head(cloud, d.joints, d.parents, head, cloud, d.joints, d.parents, wide, ends, ends)
    assert np.array_equal(np.sort(same, axis=0), np.sort(cloud, axis=0))      # the two cuts are complementary
    old = paste_head(cloud, d.joints, d.parents, head, cloud, d.joints, d.parents, wide, ends, ends, cut="parent")
    assert len(old) > len(cloud)                                             # the parent's own zone overlaps the body


def _two_dogs():
    import numpy as np
    from data.axl.chimera_n import fuse_n, head_joints, union_skeleton
    from tests.test_chimera import dog
    a = dog()
    b = dog()
    b.joints = a.joints * np.array([1.0, 1.2, 1.0])
    u = union_skeleton([a, b])
    return u, head_joints(u), [a, b], fuse_n
    

def test_face_logit_reads_the_dominant_parent_alone_on_head_bones_and_the_blend_elsewhere():
    import numpy as np
    import torch
    from pipeline.face_pass import face_logit
    from pipeline.field_blend import _nearest_bone, blended_logit
    u, head, skels, fuse_n = _two_dogs()
    fns = [lambda p: torch.full((len(p),), 1.0), lambda p: torch.full((len(p),), 3.0)]
    child = fuse_n(skels, (0.3, 0.7), seed=0, union=u)
    blend = lambda q: blended_logit(fns, q, child, u)
    q = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, size=(500, 3))).float()
    on = torch.as_tensor(head)[_nearest_bone(q, torch.as_tensor(child.joints).float(), torch.as_tensor(child.parents))[0]]
    out = face_logit(fns, child, u, head, 0, blend)(q)
    assert on.any() and (~on).any()
    assert torch.allclose(out[on], torch.ones(int(on.sum())))
    assert torch.allclose(out[~on], blend(q)[~on])
    pure = fuse_n(skels, (1.0, 0.0), seed=0, union=u)
    pure_blend = lambda q: blended_logit(fns, q, pure, u)
    assert torch.allclose(face_logit(fns, pure, u, head, 0, pure_blend)(q), pure_blend(q))


def test_own_head_skeleton_moves_the_dominant_head_onto_the_child_and_leaves_the_body():
    import numpy as np
    from pipeline.face_pass import own_head_skeleton
    from pipeline.head_measure import head_segment
    u, head, skels, fuse_n = _two_dogs()
    segment = head_segment(u, head)
    child = fuse_n(skels, (0.3, 0.7), seed=0, union=u)
    own = own_head_skeleton(child, u, head, 0, segment)
    assert np.allclose(own.joints[~head], child.joints[~head])
    k = np.flatnonzero(head)
    a = segment[0]
    assert np.allclose(np.linalg.norm(own.joints[k] - own.joints[a], axis=1), np.linalg.norm(u.pos[0][k] - u.pos[0][a], axis=1))
    pure = fuse_n(skels, (1.0, 0.0), seed=0, union=u)
    assert np.allclose(own_head_skeleton(pure, u, head, 0, segment).joints, pure.joints)


def test_detach_other_head_drops_the_bones_the_dominant_parent_lacks():
    import numpy as np
    import torch
    from data.axl.chimera_n import fuse_n, union_skeleton
    from pipeline.face_pass import detach_other_head
    from pipeline.field_blend import _nearest_bone
    from pipeline.head_measure import head_zone
    from tests.test_chimera import dog
    from tests.test_chimera_n import _dog_with
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    skels = [dog(), ears]
    u = union_skeleton(skels)
    head = head_zone(u, skels)
    child = fuse_n(skels, (0.2, 0.8), seed=0, union=u)
    lacking = head & (u.role[0] == 0)
    assert lacking.any()
    cut = detach_other_head(child, u, head, 0)
    assert (cut.parents[lacking] == -1).all() and np.array_equal(cut.parents[~lacking], child.parents[~lacking])
    q = torch.from_numpy(child.joints[lacking]).float()          # queries on the ears' tips
    bone, _ = _nearest_bone(q, torch.from_numpy(cut.joints).float(), torch.from_numpy(cut.parents).long())
    assert not lacking[bone.numpy()].any()
    assert np.array_equal(detach_other_head(child, u, head, 1).parents, child.parents)   # the eared parent holds all


def test_chimera_field_is_the_detached_face_pass_by_default_and_the_blend_on_request():
    import numpy as np
    import torch
    from data.axl.chimera_n import fuse_n, union_skeleton
    from pipeline.face_pass import (chimera_field, detach_other_head, dominant_parent, face_logit,
                                    own_head_skeleton)
    from pipeline.field_blend import blended_logit
    from pipeline.head_measure import head_segment, head_zone
    from tests.test_chimera import dog
    from tests.test_chimera_n import _dog_with
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    skels = [dog(), ears]
    u = union_skeleton(skels)
    fns = [lambda p: p[:, 0] - 0.1, lambda p: 0.5 - p[:, 1]]
    q = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, size=(800, 3))).float()
    child = fuse_n(skels, (0.8, 0.2), seed=0, union=u)
    plain, same = chimera_field(fns, child, u, skels, sharp_head=False)
    assert same is child and torch.allclose(plain(q), blended_logit(fns, q, child, u))
    sharp, kid = chimera_field(fns, child, u, skels)
    head = head_zone(u, skels)
    i = dominant_parent(child, head)
    assert i == 0
    expected = detach_other_head(own_head_skeleton(child, u, head, i, head_segment(u, head)), u, head, i)
    assert np.array_equal(kid.parents, expected.parents) and np.allclose(kid.joints, expected.joints)
    assert (kid.parents[head & (u.role[0] == 0)] == -1).all()
    ref = face_logit(fns, expected, u, head, i, lambda x: blended_logit(fns, x, expected, u))
    assert torch.allclose(sharp(q), ref(q))
    assert not torch.allclose(sharp(q), plain(q))

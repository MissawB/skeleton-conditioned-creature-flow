import numpy as np
import torch

from models.bone_fields import FAR_ANCHOR, BoneFieldAE
from pipeline.head_blend import (anchors_to_world, child_head_codes, head_anchor_set, nearest_pairs,
                                 world_to_anchors)
from tests.test_chimera import DOG_JOINTS, DOG_PARENTS

HEAD = np.zeros(14, bool)
HEAD[[2, 3]] = True


def _dog_tensors():
    return (torch.tensor(DOG_JOINTS, dtype=torch.float32), torch.tensor(DOG_PARENTS), torch.ones(14, dtype=torch.bool))


def _codes(seed=0, A=4, D=5, C=6):
    g = torch.Generator().manual_seed(seed)
    position = torch.randn(1, 14, A, 3, generator=g) * 0.3
    position[0, 5, 1] = FAR_ANCHOR                                   # a missing anchor
    return torch.randn(1, 14, C, generator=g), (position, torch.randn(1, 14, A, D, generator=g))


def test_anchors_go_to_the_world_and_back():
    joints, parents, mask = _dog_tensors()
    _, (position, _) = _codes()
    world = anchors_to_world(position[0], joints, parents, mask)
    assert torch.isnan(world[5, 1]).all() and torch.isfinite(world[5, 0]).all()
    keep = torch.isfinite(world).all(-1)
    owner = torch.nonzero(keep)[:, 0]
    back, slot = world_to_anchors(world[keep], owner, joints, parents, mask, slots=4)
    assert torch.allclose(back[owner, slot], position[0][keep], atol=1e-5)
    assert (back[5, 3] == FAR_ANCHOR).all()                          # joint 5 holds only three anchors


def test_nearest_pairs_keep_every_anchor_of_both_heads():
    xa = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    xb = np.array([[0.9, 0, 0]])
    ia, ib, side = nearest_pairs(xa, xb)
    assert ia.tolist() == [0, 1, 1] and ib.tolist() == [0, 0, 0] and side.tolist() == [0, 0, 1]


def _model():
    torch.manual_seed(0)
    return BoneFieldAE(code_dim=6, hidden=16, enc_layers=2, dec_layers=2, fourier=2, k_nearest=4, encoder="resnet",
                       anchors=4, anchor_dim=5).eval()


def test_child_at_full_weight_reads_its_parent_head():
    joints, parents, mask = _dog_tensors()
    model = _model()
    codes_a, codes_b = _codes(0), _codes(1)
    batch = (joints[None], parents[None], mask[None])
    sets = [head_anchor_set(codes_a, *batch, HEAD), head_anchor_set(codes_b, *batch, HEAD)]
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    holder = [np.arange(14), np.arange(14)]
    child = child_head_codes(sets, np.array([1.0, 0.0]), [segment, segment], segment, DOG_JOINTS, DOG_PARENTS, HEAD, holder)
    head_mask = torch.as_tensor(HEAD)[None]
    query = torch.tensor(DOG_JOINTS[[2, 3]], dtype=torch.float32)[None] + torch.randn(1, 30, 1, 3) .squeeze(2) * 0.05 \
        if False else torch.tensor([[[0.75, 0.42, 0.02], [0.8, 0.5, -0.05], [0.7, 0.35, 0.1]]])
    with torch.no_grad():
        want = model.decode(codes_a, joints[None], parents[None], head_mask, query)
        got = model.decode(child, joints[None], parents[None], head_mask, query)
    assert torch.allclose(got, want, atol=1e-4)


def test_child_between_parents_moves_the_anchors_between_partners():
    joints, parents, mask = _dog_tensors()
    codes_a, codes_b = _codes(0), _codes(1)
    batch = (joints[None], parents[None], mask[None])
    sets = [head_anchor_set(codes_a, *batch, HEAD), head_anchor_set(codes_b, *batch, HEAD)]
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    holder = [np.arange(14), np.arange(14)]
    _, (position, latents) = child_head_codes(sets, np.array([0.5, 0.5]), [segment, segment], segment, DOG_JOINTS,
                                              DOG_PARENTS, HEAD, holder)
    held = (position[0].abs() < FAR_ANCHOR / 2).all(-1)
    assert int(held.sum()) == len(sets[0]["world"]) + len(sets[1]["world"])     # pairs from both heads
    world = anchors_to_world(position[0], joints, parents, torch.as_tensor(HEAD))[held]
    xa, xb = sets[0]["world"].numpy(), sets[1]["world"].numpy()
    ia, ib, _ = nearest_pairs(xa, xb)
    expected = 0.5 * xa[ia] + 0.5 * xb[ib]
    assert np.allclose(np.sort(world.numpy(), 0), np.sort(expected, 0), atol=1e-4)


def test_head_joints_holding_no_anchor_get_the_empty_code():
    joints, parents, mask = _dog_tensors()
    codes_a, codes_b = _codes(0), _codes(1)
    batch = (joints[None], parents[None], mask[None])
    only_tip = np.zeros(14, bool)
    only_tip[3] = True
    sets = [head_anchor_set(codes_a, *batch, only_tip), head_anchor_set(codes_b, *batch, only_tip)]
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    holder = [np.arange(14), np.arange(14)]
    empty = torch.full((6,), 7.0)
    codes, _ = child_head_codes(sets, np.array([0.5, 0.5]), [segment, segment], segment, DOG_JOINTS, DOG_PARENTS, HEAD,
                                holder, empty_code=empty)
    assert torch.equal(codes[0, 2], empty) and not torch.equal(codes[0, 3], empty)


def test_child_reads_its_parent_head_when_a_head_joint_has_a_child_outside_the_head():
    joints, parents, mask = _dog_tensors()
    model = _model()
    neck_only = np.zeros(14, bool)
    neck_only[2] = True                                   # joint 2's frame points to joint 3, which is not in the head
    codes_a, codes_b = _codes(0), _codes(1)
    batch = (joints[None], parents[None], mask[None])
    sets = [head_anchor_set(codes_a, *batch, neck_only), head_anchor_set(codes_b, *batch, neck_only)]
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    child = child_head_codes(sets, np.array([1.0, 0.0]), [segment, segment], segment, DOG_JOINTS, DOG_PARENTS, neck_only,
                             [np.arange(14), np.arange(14)], frame_mask=np.ones(14, bool))
    query = torch.tensor([[[0.62, 0.22, 0.02], [0.66, 0.27, -0.04]]])
    head_mask = torch.as_tensor(neck_only)[None]
    with torch.no_grad():
        want = model.decode(codes_a, joints[None], parents[None], head_mask, query, frame_mask=mask[None])
        got = model.decode(child, joints[None], parents[None], head_mask, query, frame_mask=mask[None])
    assert torch.allclose(got, want, atol=1e-4)


def test_decode_frames_default_to_the_neighbour_mask():
    joints, parents, mask = _dog_tensors()
    model = _model()
    query = torch.tensor([[[0.62, 0.22, 0.02]]])
    with torch.no_grad():
        assert torch.equal(model.decode(_codes(0), joints[None], parents[None], mask[None], query),
                           model.decode(_codes(0), joints[None], parents[None], mask[None], query, frame_mask=mask[None]))


def test_decode_is_the_soft_maximum_of_the_neighbour_logits():
    joints, parents, mask = _dog_tensors()
    model = _model()
    query = torch.tensor([[[0.62, 0.22, 0.02], [0.0, -0.7, 0.2], [0.8, 0.5, 0.0]]])
    with torch.no_grad():
        near, logit = model.neighbour_logits(_codes(0), joints[None], parents[None], mask[None], query)
        full = model.decode(_codes(0), joints[None], parents[None], mask[None], query)
    assert near.shape == logit.shape == (1, 3, model.k)
    assert torch.allclose(model.temperature * torch.logsumexp(logit / model.temperature, -1), full, atol=1e-6)


def test_child_head_joint_keeps_its_parent_frame_when_the_neck_moves():
    from models.bone_fields import joint_frames
    joints, parents, mask = _dog_tensors()
    model = _model()
    tip = np.zeros(14, bool)
    tip[3] = True
    codes_a, codes_b = _codes(0), _codes(1)
    batch = (joints[None], parents[None], mask[None])
    sets = [head_anchor_set(codes_a, *batch, tip), head_anchor_set(codes_b, *batch, tip)]
    moved = DOG_JOINTS.copy()
    moved[2] = [0.75, 0.42, 0.0]                         # a shorter neck: joint 3's own frame would shrink
    segment = (DOG_JOINTS[2], DOG_JOINTS[3])
    child, frames = child_head_codes(sets, np.array([1.0, 0.0]), [segment, segment], segment, moved, DOG_PARENTS, tip,
                                     [np.arange(14), np.arange(14)], frame_mask=np.ones(14, bool), with_frames=True)
    query = torch.tensor([[[0.82, 0.55, 0.03], [0.79, 0.47, -0.02]]])
    with torch.no_grad():
        near_a, logit_a = model.neighbour_logits(codes_a, joints[None], parents[None], mask[None], query)
        near_c, logit_c = model.neighbour_logits(child, torch.tensor(moved, dtype=torch.float32)[None], parents[None],
                                                 mask[None], query, frames=frames)
    head_a = logit_a[near_a == 3]
    head_c = logit_c[near_c == 3]
    assert len(head_a) == 2 and torch.allclose(head_c, head_a, atol=1e-4)


def test_balanced_pairs_share_each_anchor_fairly():
    from pipeline.head_blend import balanced_pairs
    xa = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]])
    xb = np.array([[0.0, 0, 0], [5.0, 0, 0]])                      # nearest pairing would send all of a to b[0]
    ia, ib, side = balanced_pairs(xa, xb)
    a_side = side == 0
    assert np.bincount(ib[a_side], minlength=2).tolist() == [2, 2]
    assert sorted(ia[a_side].tolist()) == [0, 1, 2, 3] and sorted(ib[~a_side].tolist()) == [0, 1]
    assert len(set(ia[~a_side].tolist())) == 2                       # the two anchors of b take distinct partners


def _two_sets():
    joints, parents, mask = _dog_tensors()
    batch = (joints[None], parents[None], mask[None])
    return [head_anchor_set(_codes(0), *batch, HEAD), head_anchor_set(_codes(1), *batch, HEAD)]


def test_kept_latents_stay_those_of_the_anchor_own_head():
    sets = _two_sets()
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    _, (position, latents) = child_head_codes(sets, np.array([0.5, 0.5]), [segment, segment], segment, DOG_JOINTS,
                                              DOG_PARENTS, HEAD, [np.arange(14), np.arange(14)], latents="keep")
    held = (position[0].abs() < FAR_ANCHOR / 2).all(-1)
    got = latents[0][held]
    pool = torch.cat([sets[0]["latent"], sets[1]["latent"]])
    assert all(torch.isclose(pool, row).all(-1).any() for row in got)


def test_heavier_codes_come_from_the_heavier_parent():
    sets = _two_sets()
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    codes, _ = child_head_codes(sets, np.array([0.3, 0.7]), [segment, segment], segment, DOG_JOINTS, DOG_PARENTS, HEAD,
                                [np.arange(14), np.arange(14)], codes_from="heavier")
    assert torch.allclose(codes[0, 2], sets[1]["code"][2]) and torch.allclose(codes[0, 3], sets[1]["code"][3])


def test_weighted_pick_takes_each_side_by_its_weight_and_one_head_worth():
    from pipeline.head_blend import weighted_pick
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3))
    side = np.array([0] * 20 + [1] * 10)
    keep = weighted_pick(x, side, np.array([0.8, 0.2]), sizes=(20, 10))
    total = round(0.8 * 20 + 0.2 * 10)                               # 18: one head's worth, between the two sizes
    assert len(keep) == total and len(set(keep.tolist())) == total
    assert int((side[keep] == 0).sum()) == round(0.8 * total)        # 14 from the heavier side, 4 from the other
    full = weighted_pick(x, side, np.array([1.0, 0.0]), sizes=(20, 10))
    assert sorted(full.tolist()) == list(range(20))                  # at 100/0 every anchor of the parent


def test_weighted_counts_give_the_child_one_head_worth_of_anchors():
    sets = _two_sets()
    segment = (DOG_JOINTS[1], DOG_JOINTS[3])
    ma, mb = len(sets[0]["world"]), len(sets[1]["world"])
    _, (position, _) = child_head_codes(sets, np.array([0.5, 0.5]), [segment, segment], segment, DOG_JOINTS,
                                        DOG_PARENTS, HEAD, [np.arange(14), np.arange(14)], counts="weighted")
    held = (position[0].abs() < FAR_ANCHOR / 2).all(-1)
    assert int(held.sum()) == round(0.5 * ma + 0.5 * mb)


def _toy_field(model, skel, seed):
    """(logit function, None, codes, batch) of a skeleton whose surface is a few points along each bone."""
    g = np.random.default_rng(seed)
    joints = torch.tensor(skel.joints, dtype=torch.float32)
    parents = torch.tensor(skel.parents)
    kids = [k for k in range(len(joints)) if parents[k] >= 0]
    t = torch.from_numpy(g.uniform(0, 1, size=(len(kids), 12, 1))).float()
    pts = joints[parents[kids]][:, None] * (1 - t) + joints[kids][:, None] * t + torch.from_numpy(g.normal(0, 0.03, (len(kids), 12, 3))).float()
    owners = torch.tensor(kids).repeat_interleave(12)
    a = [pts.reshape(1, -1, 3), owners[None], joints[None], parents[None], torch.ones(1, len(joints), dtype=torch.bool)]
    with torch.no_grad():
        codes = model.encode(*a)
    return (lambda q, c=codes, a=a: model.decode(c, a[2], a[3], a[4], q[None])[0]), None, codes, a


def test_intermediate_chimera_mixes_the_head_and_keeps_the_body_blend():
    from data.axl.chimera_n import fuse_n, union_skeleton
    from pipeline.face_pass import chimera_field
    from pipeline.field_blend import _nearest_bone, blended_logit
    from pipeline.head_blend import intermediate_chimera_field
    from pipeline.head_measure import head_zone
    from tests.test_chimera import dog
    from tests.test_chimera_n import _dog_with
    model = _model()
    ears = _dog_with([3, 3], np.array([[0.75, 0.65, 0.08], [0.75, 0.65, -0.08]]))
    skels = [dog(), ears]
    u = union_skeleton(skels)
    fields = [_toy_field(model, s, k) for k, s in enumerate(skels)]
    fns = [f[0] for f in fields]
    child = fuse_n(skels, (0.5, 0.5), seed=0, union=u)
    q = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, size=(600, 3))).float()
    with torch.no_grad():
        fn, kid = intermediate_chimera_field(model, fields, child, u, skels)
        got, plain = fn(q), blended_logit(fns, q, child, u)
    assert kid is child and got.shape == plain.shape and torch.isfinite(got).all()
    bone, _ = _nearest_bone(q, torch.from_numpy(child.joints).float(), torch.from_numpy(child.parents).long())
    in_head = torch.as_tensor(head_zone(u, skels))[bone]
    assert in_head.any() and (~in_head).any()
    assert torch.allclose(got[~in_head], plain[~in_head])                 # the body is the direct blend
    assert not torch.allclose(got[in_head], plain[in_head])               # the head is decoded from the mixed anchors
    trio = [dog(), ears, dog()]
    u3 = union_skeleton(trio)
    child3 = fuse_n(trio, (0.4, 0.3, 0.3), seed=0, union=u3)
    fields3 = fields + [fields[0]]
    with torch.no_grad():
        fn3, kid3 = intermediate_chimera_field(model, fields3, child3, u3, trio)
        ref, kid_ref = chimera_field([f[0] for f in fields3], child3, u3, trio)
        assert np.array_equal(kid3.parents, kid_ref.parents) and torch.allclose(fn3(q), ref(q))   # three parents: §35 head


def test_head_read_back_changes_only_the_head():
    from data.axl.chimera_n import fuse_n, union_skeleton
    from pipeline.field_blend import _nearest_bone, reprojected_logit
    from pipeline.head_blend import head_read_back
    from pipeline.head_measure import head_zone
    from tests.test_chimera import dog
    model = _model()
    skels = [dog(), dog()]
    u = union_skeleton(skels)
    child = fuse_n(skels, (0.5, 0.5), seed=0, union=u)
    head = head_zone(u, skels)
    fn = lambda q: q[:, 0] - 0.1
    j, p = torch.from_numpy(child.joints).float(), torch.from_numpy(child.parents).long()
    cloud = torch.from_numpy(np.random.default_rng(1).uniform(-1, 1, size=(400, 3))).float()
    q = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, size=(600, 3))).float()
    with torch.no_grad():
        got, whole = head_read_back(model, cloud, child, head, fn)(q), reprojected_logit(model, cloud, j, p)(q)
    in_head = torch.as_tensor(head)[_nearest_bone(q, j, p)[0]]
    assert in_head.any() and (~in_head).any()
    assert torch.allclose(got[~in_head], fn(q)[~in_head]) and torch.allclose(got[in_head], whole[in_head])

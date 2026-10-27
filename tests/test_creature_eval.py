import torch
from pipeline.creature_eval import distance_to_skeleton, lost_stats


def test_distance_to_skeleton_on_one_bone():
    joints = torch.tensor([[0., 0, 0], [1., 0, 0]])
    parents = torch.tensor([-1, 0])
    d = distance_to_skeleton(torch.tensor([[0.5, 0.2, 0], [2., 0, 0]]), joints, parents)
    assert torch.allclose(d, torch.tensor([0.2, 1.0]), atol=1e-6)


def test_distance_to_skeleton_ignores_padding_and_single_joint():
    joints = torch.tensor([[0., 0, 0], [9., 9, 9]])
    parents = torch.tensor([-1, -2])
    d = distance_to_skeleton(torch.tensor([[0., 0.3, 0]]), joints, parents, mask=torch.tensor([True, False]))
    assert torch.allclose(d, torch.tensor([0.3]), atol=1e-6)


def test_lost_stats_counts_far_points():
    joints = torch.tensor([[0., 0, 0], [0., 1, 0]])
    parents = torch.tensor([-1, 0])
    real = torch.tensor([[0., 0.5, 0.01], [0.5, 0.5, 0]])      # near the bone, and 0.5 away
    s = lost_stats(real[:1].clone(), real, joints, parents)     # only the near point is generated
    assert s["lost"] == 0.5 and s["lost_far"] == 1.0 and s["far_share"] == 0.5

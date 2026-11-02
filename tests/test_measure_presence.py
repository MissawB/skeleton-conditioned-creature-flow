import numpy as np
import torch
from scripts.measure_presence import choose_part, fade_params, level_stats, part_mask, residue_mask, subtree, summarize

# root 0 -> spine 1 -> head 2; spine 1 -> tail 3 -> tail tip 4; root 0 -> leg 5
PARENTS = np.array([-1, 0, 1, 1, 3, 0])


def test_subtree_collects_descendants():
    assert subtree(PARENTS, 3).tolist() == [3, 4] and subtree(PARENTS, 1).tolist() == [1, 2, 3, 4]


def test_choose_part_takes_the_biggest_subtree_training_can_fade():
    owners = np.array([3] * 50 + [4] * 30 + [1] * 100 + [5] * 40)
    # subtree 1 owns the most points but has 4 of 6 joints (more than a third): the tail (2 joints, 80 points) wins
    assert choose_part(PARENTS, owners) == 3


def test_fade_params_set_presence_on_the_part_only():
    p = fade_params(6, np.array([3, 4]), 0.25)
    assert p.presence.tolist() == [1, 1, 1, 0.25, 0.25, 1]


def test_part_mask_includes_the_parent_bone_towards_the_part():
    joints = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, -1, 0], [1, -2, 0], [0, -1, 0.0]])
    points = np.array([[1, -1.5, 0], [1, -0.4, 0], [1.6, 0, 0], [0, -0.5, 0]])
    owners = np.array([3, 1, 1, 0])
    assert part_mask(points, owners, joints, PARENTS, np.array([3, 4])).tolist() == [True, True, False, False]


def test_level_stats_on_a_part_that_left_debris():
    body = torch.stack([torch.linspace(0, 1, 200), torch.zeros(200), torch.zeros(200)], 1)
    part = body.clone() + torch.tensor([0, 0.5, 0])
    rest, rest_part = torch.cat([body, part]), torch.cat([torch.zeros(200), torch.ones(200)]).bool()
    expected = body
    gen = torch.cat([body[:150], part[:50]])
    s = level_stats(gen, expected, torch.zeros(200, dtype=torch.bool), rest, rest_part, previous=gen)
    assert abs(s["out>0.05"] - 0.25) < 1e-6 and abs(s["residue"] - 0.25) < 1e-6 and s["step"] == 0
    assert s["part_gen"] == 0 and s["part_exp"] == 0


def test_residue_counts_points_inside_a_hollow_part():
    # The part is a ring of radius 0.3 around (0, 1); points at its centre are 0.3 from every part point
    angle = torch.linspace(0, 6.28, 100)
    ring = torch.stack([0.3 * angle.cos(), 1 + 0.3 * angle.sin(), torch.zeros(100)], 1)
    body = torch.stack([torch.zeros(100), torch.linspace(-1, 0.6, 100), torch.zeros(100)], 1)
    rest, rest_part = torch.cat([body, ring]), torch.cat([torch.zeros(100), torch.ones(100)]).bool()
    centre = torch.tensor([[0.0, 1.0, 0.0]]).repeat(10, 1)
    assert residue_mask(centre, body, rest, rest_part).all()
    assert not residue_mask(body, body, rest, rest_part).any()


def test_summarize_pools_the_part_ratio():
    row = {"out>0.02": 0.1, "out>0.05": 0.0, "residue": 0.0, "step": 0.01}
    rows = [{**row, "level": 0.5, "part_gen": 0.1, "part_exp": 0.2}, {**row, "level": 0.5, "part_gen": 0.2, "part_exp": 0.2}]
    assert abs(summarize(rows)[0.5]["part_ratio"] - 0.75) < 1e-9

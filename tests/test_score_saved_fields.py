import numpy as np
import torch
from scripts.score_saved_fields import creature_counts, pooled


def _line(n=200):
    return np.stack([np.zeros(n), np.linspace(0, 1, n), np.zeros(n)], 1).astype(np.float32)


def test_points_the_ceiling_misses_are_out_of_reach():
    real = np.concatenate([_line(), _line() + [0.5, 0, 0]])           # second half lies 0.5 from the bone
    joints, parents = torch.tensor([[0., 0, 0], [0., 1, 0]]), torch.tensor([-1, 0])
    ceiling = _line()                                                  # the exact occupancy only finds the first half
    gen = _line()[:100]                                                # the model finds half of that
    c = creature_counts(gen, ceiling, real, joints, parents)
    assert c["points"] == 400 and c["far"] == 200 and c["ceiling_lost_far"] == 200
    assert c["reach"] == 200 and c["reach_far"] == 0 and 90 <= c["reach_lost"] <= 110
    p = pooled([c])
    assert abs(p["lost"] - c["lost"] / 400) < 1e-9 and p["reach_lost_far"] == 0


def test_missing_model_surface_loses_everything_reachable():
    real = _line()
    joints, parents = torch.tensor([[0., 0, 0], [0., 1, 0]]), torch.tensor([-1, 0])
    c = creature_counts(None, real, real, joints, parents)
    assert c["lost"] == c["points"] == c["reach_lost"] and c["ceiling_lost"] == 0

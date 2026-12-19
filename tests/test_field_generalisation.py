"""scripts/field_generalisation.py: scores and their summary."""
import numpy as np
import pytest

from scripts.field_generalisation import scores, summarise


def test_scores_near_volume_and_iou():
    occ = np.array([True, False, True, False, True, False])
    logits = np.array([1.0, -1.0, -1.0, -1.0, 1.0, 1.0])     # one near miss, one volume false inside
    s = scores(logits, occ, n_near=4)
    assert s["near_acc"] == pytest.approx(0.75)
    assert s["volume_acc"] == pytest.approx(0.5)
    assert s["iou"] == pytest.approx(2 / 4)


def test_summarise_per_group():
    rows = [{"near_acc": 0.9, "volume_acc": 1.0, "iou": 0.8, "group": "animal"},
            {"near_acc": 0.7, "volume_acc": 0.9, "iou": 0.6, "group": "humanoid"},
            {"near_acc": 0.8, "volume_acc": 0.95, "iou": 0.7, "group": "humanoid"}]
    out = summarise(rows)
    assert out["all"]["creatures"] == 3 and out["humanoid"]["creatures"] == 2
    assert out["all"]["near_acc_median"] == pytest.approx(0.8)
    assert out["humanoid"]["iou_mean"] == pytest.approx(0.65)

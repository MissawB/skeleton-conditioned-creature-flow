import numpy as np
from scripts.evaluate_head import plate_indices


def test_plate_indices_skip_creatures_without_named_head():
    groups = np.array(["animal"] * 30 + ["humanoid"] * 20)
    named = np.ones(50, bool)
    named[::3] = False
    idx = plate_indices(groups, named, seed=42)
    assert len(idx) == 12 and len(set(idx)) == 12
    assert all(named[i] for i in idx)
    assert [groups[i] for i in idx] == ["animal"] * 8 + ["humanoid"] * 4
    assert idx == plate_indices(groups, named, seed=42)
    # A creature with a named head keeps its place in the draw when others are skipped
    full = plate_indices(groups, np.ones(50, bool), seed=42)
    assert [i for i in full[:8] if named[i]] == idx[:len([i for i in full[:8] if named[i]])]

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


def test_head_code_reads_the_local_head():
    import torch
    from scripts.evaluate_head import head_code
    from scripts.train_head import build_head_flow
    cfg = {"model": {"hidden_dim": 32, "num_layers": 1, "num_heads": 4, "z_dim": 8, "data_scale": 2.0, "head_code": True},
           "training": {"z_drop_prob": 0.3, "ot_iters": 5}}
    torch.manual_seed(0)
    fm = build_head_flow(cfg)
    local = torch.rand(8192, 3) - 0.5
    z = head_code(fm, local)
    assert z.shape == (1, 8)
    assert torch.allclose(z, head_code(fm, local))
    assert torch.allclose(z, fm.encode(local[::4][None]), atol=1e-6)

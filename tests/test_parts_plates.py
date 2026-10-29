import torch
from scripts.parts_plates import distinct_pairs, dominant_parent, mix_codes


def test_distinct_pairs_are_disjoint_and_farthest_first():
    offsets = [0.0, 0.1, 5.0, 5.2]
    clouds = [torch.rand(50, 3) * 0.1 + o for o in offsets]
    pairs = distinct_pairs(clouds, num_pairs=2)
    assert len(pairs) == 2
    assert len({i for p in pairs for i in p}) == 4
    # the farthest pair (0.0 against 5.2) comes first
    assert set(pairs[0]) == {0, 3}


def test_mix_codes_extremes():
    a, b = torch.randn(1, 8, 16), torch.randn(1, 8, 16)
    assert torch.equal(mix_codes(a, b, 1.0), a)
    assert torch.allclose(mix_codes(a, b, 0.0), b)
    assert torch.allclose(mix_codes(a, b, 0.5), (a + b) / 2)


def test_dominant_parent():
    assert dominant_parent(0.9) == "a" and dominant_parent(0.5) == "a" and dominant_parent(0.1) == "b"

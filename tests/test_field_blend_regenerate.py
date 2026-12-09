from types import SimpleNamespace
import numpy as np
import torch


def test_regenerated_child_starts_from_the_direct_blend_on_the_fused_rig(monkeypatch):
    from scripts import chimera_plates
    from scripts.field_blend_plates import regenerated_child
    monkeypatch.setattr(chimera_plates, "faded_cloud", lambda ds, i, presence, num, rng: np.full((num, 3), float(i), np.float32))
    seen = {}

    class Flow:
        def encode(self, cloud):
            return cloud.mean(dim=1)[:, :1].repeat(1, 4)            # parent i -> code [i, i, i, i]

        def sample(self, joints, parents, presence, mask, z=None, generator=None, start=None, t0=0.0, **kw):
            seen.update(joints=joints, presence=presence, z=z, start=start, t0=t0)
            return [], start * 2

    child = SimpleNamespace(joints=np.array([[0., 0, 0], [0., 1, 0]]), parents=np.array([-1, 0]), presence=np.array([1., 0.4]),
                            parent_presence=[np.ones(2), np.ones(2)])
    start = np.ones((16, 3), np.float32)
    out = regenerated_child(Flow(), None, [1, 3], child, (0.75, 0.25), start, t0=0.5, seed=0, device="cpu")
    assert seen["t0"] == 0.5 and torch.equal(seen["start"][0], torch.from_numpy(start))
    assert seen["joints"].shape == (1, 2, 3) and torch.allclose(seen["presence"][0], torch.tensor([1., 0.4]))
    assert torch.allclose(seen["z"], torch.full((1, 4), 1.5))      # 0.75 * 1 + 0.25 * 3, norm kept
    assert out.shape == (16, 3) and np.allclose(out, 2)


class _MaskFlow:
    """Body model stand-in: codes from the faded clouds, doubles the masked points of the start, records the call."""
    def __init__(self):
        self.calls = []

    def encode(self, cloud):
        return cloud.mean(dim=1)[:, :1].repeat(1, 4)

    def sample(self, joints, parents, presence, mask, z=None, generator=None, start=None, t0=0.0, regenerate=None, **kw):
        self.calls.append(regenerate)
        if regenerate is None:
            return [], start * 2
        return [], torch.where(regenerate[..., None], start * 2, start)


def test_regenerated_child_passes_the_mask_as_a_bool_batch(monkeypatch):
    from scripts import chimera_plates
    from scripts.field_blend_plates import regenerated_child
    monkeypatch.setattr(chimera_plates, "faded_cloud", lambda ds, i, presence, num, rng: np.full((num, 3), float(i), np.float32))
    child = SimpleNamespace(joints=np.array([[0., 0, 0], [0., 1, 0]]), parents=np.array([-1, 0]), presence=np.ones(2),
                            parent_presence=[np.ones(2), np.ones(2)])
    flow, start = _MaskFlow(), np.ones((16, 3), np.float32)
    keep = np.zeros(16, bool)
    keep[:3] = True
    out = regenerated_child(flow, None, [1, 3], child, (0.5, 0.5), start, t0=0.3, seed=0, device="cpu", regenerate=keep)
    assert flow.calls[0].dtype == torch.bool and flow.calls[0].shape == (1, 16)
    assert torch.equal(flow.calls[0][0], torch.from_numpy(keep))
    assert np.allclose(out[:3], 2) and np.allclose(out[3:], 1)
    regenerated_child(flow, None, [1, 3], child, (0.5, 0.5), start, t0=0.3, seed=0, device="cpu")
    assert flow.calls[1] is None

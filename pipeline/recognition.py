"""
Recognition score of the generator: can a generated creature be told from the others? For each one, the nearest real
creature by symmetric Chamfer distance; the same limited to its group, since the skeleton alone may tell an animal from a
humanoid. What surface scores cannot see: clean creatures that all look alike score low here.
"""
import numpy as np
import torch

def recognition(generated: list, real: list, groups: list, points: int = 2048) -> dict:
    """Shares {"top1", "top1_same_group"} of generated[i] whose nearest real cloud is real[i]; a cloud that is None is a miss."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def cloud(c):
        c = torch.as_tensor(np.asarray(c), dtype=torch.float32, device=device)
        return c[:: max(len(c) // points, 1)]
    targets = [cloud(c) for c in real]
    groups = np.asarray(groups)
    hits, same = 0, 0
    for i, g in enumerate(generated):
        if g is None:
            continue
        g = cloud(g)
        d = np.empty(len(targets))
        for j, t in enumerate(targets):
            m = torch.cdist(g[None], t[None])[0]
            d[j] = (m.min(0).values.mean() + m.min(1).values.mean()).item()
        hits += int(d.argmin() == i)
        d[groups != groups[i]] = np.inf
        same += int(d.argmin() == i)
    n = max(len(generated), 1)
    return {"top1": hits / n, "top1_same_group": same / n}

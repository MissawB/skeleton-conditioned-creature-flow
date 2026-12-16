"""
Nearest-neighbour recognition of chimera heads among the parents' heads (report on sharp heads, §41). Reads a
head_plates.py output (heads.json and heads_heads.npz): each child head, centred, is matched by symmetric Chamfer to
every parent head of the run, and to the train heads given with --train as distractors. A hit is the dominant parent.
Usage: chimera_head_recognition.py RUN_DIR OUT_JSON [--train TRAIN_HEADS_NPZ]
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = sys.argv[1].rstrip("/") + "/"
N = 1024
z = np.load(ROOT + "heads_heads.npz")
meas = json.load(open(ROOT + "heads.json"))["measures"]


def sub(p, seed=0):
    p = np.asarray(p, float)
    if len(p) > N:
        p = p[np.random.default_rng(seed).choice(len(p), N, replace=False)]
    return p - p.mean(0)


def ch(a, b):
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


couples = {}
for m in meas:
    key = "-".join(u[:8] for u in m["uuids"])
    if f"{key}_parent0" not in z.files:       # runs before §41 keyed a couple by its first parent only: the npz keeps
        key = m["uuids"][0][:8]               # the last couple of a shared first parent
    couples[key] = m["uuids"]
library, owner = [], []
for key, uu in couples.items():
    for i in (0, 1):
        if uu[i] not in owner:
            owner.append(uu[i]); library.append(sub(z[f"{key}_parent{i}"], 1))
print(len(couples), "couples,", len(library), "parent heads", flush=True)

extra = None
if "--train" in sys.argv:
    t = np.load(sys.argv[sys.argv.index("--train") + 1], allow_pickle=True)  # our own Kaggle output (uuid strings)
    extra = [(str(u), sub(r, 1)) for u, r in zip(t["uuids"], t["real"]) if str(u) not in owner]
    print(len(extra), "extra train heads", flush=True)

names = {"direct": "direct", "face_field_detached": "detached", "face_child0": "paste"}
rows = []
for key, uu in couples.items():
    lib = [(o, h) for o, h in zip(owner, library)] + (extra or [])
    for w in ("100-0", "80-20", "50-50", "20-80", "0-100"):
        a = int(w.split("-")[0]) / 100
        dom = uu[0] if a >= 0.5 else uu[1]
        for suffix, name in names.items():
            k = f"{key}_{w}_{suffix}"
            if k not in z.files or len(z[k]) < 10:
                continue
            g = sub(z[k])
            d = np.array([ch(g, h) for _, h in lib])
            order = np.argsort(d)
            best = lib[order[0]][0]
            rank_dom = int(np.flatnonzero([lib[j][0] == dom for j in order])[0]) + 1
            rows.append(dict(couple=key, w=w, method=name, hit=best == dom, other=best in uu and best != dom,
                             rank=rank_dom, tie=w == "50-50"))
            print(key, w, name, "dom" if best == dom else ("other" if best in uu else "neither"), rank_dom, flush=True)

json.dump(rows, open(sys.argv[2], "w"))
for name in names.values():
    for w in ("100-0", "80-20", "50-50", "20-80", "0-100"):
        r = [x for x in rows if x["method"] == name and x["w"] == w]
        if r:
            print(f"{name:9s} {w:6s} n={len(r):2d} dominant {np.mean([x['hit'] for x in r]):.0%} "
                  f"other {np.mean([x['other'] for x in r]):.0%} median rank {np.median([x['rank'] for x in r]):.0f}")

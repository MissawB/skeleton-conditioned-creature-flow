import json

import numpy as np

from data.axl import region_model
from data.axl.chimera import Skeleton, head_chain, split_chains
from data.axl.region_model import chain_table, scores
from tests.test_chimera import DOG_JOINTS, DOG_PARENTS, dog, nodes_of


def test_chain_table_ignores_the_mirror_side():
    mirrored = Skeleton(DOG_JOINTS * np.array([1.0, 1.0, -1.0]), DOG_PARENTS.copy(), np.zeros(14, bool))
    chains = split_chains(DOG_PARENTS)
    assert np.allclose(chain_table(dog(), chains), chain_table(mirrored, chains))
    assert np.allclose(scores(dog(), chains), scores(mirrored, chains))


def test_scores_are_the_numpy_network(tmp_path):
    chains = split_chains(DOG_PARENTS)
    x = chain_table(dog(), chains)
    rng = np.random.default_rng(0)
    f, h = x.shape[1], 3
    w = {"mean": x.mean(0), "std": x.std(0) + 1.0, "w1": rng.normal(size=(f, h)), "b1": rng.normal(size=h),
         "w2": rng.normal(size=(h, h)), "b2": rng.normal(size=h), "w3": rng.normal(size=(h, 1)), "b3": rng.normal(size=1)}
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({k: v.tolist() for k, v in w.items()}), encoding="utf-8")
    z = (x - w["mean"]) / w["std"]
    expected = np.maximum(np.maximum(z @ w["w1"] + w["b1"], 0) @ w["w2"] + w["b2"], 0) @ w["w3"] + w["b3"]
    assert np.allclose(scores(dog(), chains, path), expected.ravel())


def test_head_chain_falls_back_on_the_rule_without_weights(tmp_path, monkeypatch):
    chains = split_chains(DOG_PARENTS)
    assert scores(dog(), chains, tmp_path / "missing.json") is None
    monkeypatch.setattr(region_model, "scores", lambda skel, chains, path=None: None)
    assert nodes_of(chains)[head_chain(dog(), chains)] == (2, 3)


def test_trained_scorer_finds_the_dog_head():
    chains = split_chains(DOG_PARENTS)
    assert nodes_of(chains)[head_chain(dog(), chains)] == (2, 3)

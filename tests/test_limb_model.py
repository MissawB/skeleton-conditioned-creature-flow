import json

import numpy as np

from data.axl.chimera import Skeleton, split_chains
from data.axl.limb_model import CLASSES, body_limbs, guesses, limb_table
from data.axl.regions import FRONT, HIND, TAIL
from tests.test_chimera import DOG_JOINTS, DOG_PARENTS, dog, nodes_of


def test_body_limbs_are_the_chains_hanging_from_the_body():
    chains = split_chains(DOG_PARENTS)
    tops = body_limbs(dog(), chains)
    assert sorted(nodes_of(chains)[k] for k in tops) == [(4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]


def test_limb_table_ignores_the_mirror_side():
    mirrored = Skeleton(DOG_JOINTS * np.array([1.0, 1.0, -1.0]), DOG_PARENTS.copy(), np.zeros(14, bool))
    chains = split_chains(DOG_PARENTS)
    tops = body_limbs(dog(), chains)
    assert np.allclose(limb_table(dog(), chains, tops), limb_table(mirrored, chains, tops))


def test_guesses_are_the_softmax_of_the_numpy_network(tmp_path):
    chains = split_chains(DOG_PARENTS)
    tops = body_limbs(dog(), chains)
    x = limb_table(dog(), chains, tops)
    rng = np.random.default_rng(0)
    f, h, k = x.shape[1], 3, len(CLASSES)
    w = {"mean": x.mean(0), "std": x.std(0) + 1.0, "w1": rng.normal(size=(f, h)), "b1": rng.normal(size=h),
         "w2": rng.normal(size=(h, h)), "b2": rng.normal(size=h), "w3": rng.normal(size=(h, k)), "b3": rng.normal(size=k)}
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({key: v.tolist() for key, v in w.items()}), encoding="utf-8")
    z = (x - w["mean"]) / w["std"]
    logits = np.maximum(np.maximum(z @ w["w1"] + w["b1"], 0) @ w["w2"] + w["b2"], 0) @ w["w3"] + w["b3"]
    expected = np.exp(logits - logits.max(1, keepdims=True))
    expected /= expected.sum(1, keepdims=True)
    got = guesses(dog(), chains, tops, path)
    assert np.allclose(got, expected)
    assert np.allclose(got.sum(1), 1.0)


def test_guesses_are_none_without_weights(tmp_path):
    chains = split_chains(DOG_PARENTS)
    assert guesses(dog(), chains, body_limbs(dog(), chains), tmp_path / "missing.json") is None


def test_trained_model_tells_the_dog_limbs():
    chains = split_chains(DOG_PARENTS)
    tops = body_limbs(dog(), chains)
    p = guesses(dog(), chains, tops)
    region = {nodes_of(chains)[k]: CLASSES[int(np.argmax(row))] for k, row in zip(tops, p)}
    front = {nodes_of(chains)[k]: row[CLASSES.index(FRONT)] for k, row in zip(tops, p)}
    assert region[(4, 5)] == TAIL
    assert region[(10, 11)] == region[(12, 13)] == HIND
    # The toy dog's legs have two joints each, far fewer than the rigs it learnt from: its front legs are only told
    # apart by where they stand, more front than the hind legs
    assert min(front[(6, 7)], front[(8, 9)]) > 5 * max(front[(10, 11)], front[(12, 13)])


def test_limb_table_of_a_rig_without_limbs_is_empty():
    from data.axl.limb_model import FEATURES
    chains = split_chains(DOG_PARENTS)
    assert limb_table(dog(), chains, []).shape == (0, FEATURES)
    assert limb_table(dog(), chains, body_limbs(dog(), chains)).shape[1] == FEATURES

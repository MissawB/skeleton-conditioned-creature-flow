"""
Body region of each joint read from its name ("reports/État de l'art appariement des squelettes.md", option B): the
skeleton fusion pairs heads with heads and front limbs with front limbs when both rigs name them. Names are read as
words (camel case, separators and digits split, side and position prefixes peeled), never as letters, so that
"forearm" does not hold an "ear". Pure Python.
"""
import re

import numpy as np

UNKNOWN, TRUNK, HEAD, TAIL, WING, FRONT, HIND, LIMB = range(8)   # LIMB: a limb whose end (front or hind) is not named

HEAD_WORDS = ("head", "skull", "face", "snout", "beak", "jaw", "ear", "eye", "eyelid", "antenna", "mandib", "horn",
              "nose", "tongue", "lip", "brow", "labrum", "tooth", "teeth", "mouth", "chin", "cheek")
TAIL_WORDS = ("tail",)
WING_WORDS = ("wing", "feather")
ARM_WORDS = ("arm", "hand", "shoulder", "elbow", "wrist", "finger", "thumb", "pinky", "clavicle", "scapula", "palm")
LEG_WORDS = ("leg", "thigh", "hip", "knee", "ankle", "foot", "feet", "toe", "heel", "shin", "calf", "hoof", "rump", "paw")
TRUNK_WORDS = ("spine", "chest", "hips", "pelvis", "root", "torso", "body", "abdomen", "thorax", "neck", "back", "belly",
               "core", "cog", "waist", "ribs")
FRONT_MODS, HIND_MODS, MID_MODS = ("fore", "front"), ("hind", "rear", "back"), ("mid", "middle")
PREFIXES = FRONT_MODS + HIND_MODS + MID_MODS + ("upper", "lower", "up", "left", "right")
ALL_WORDS = HEAD_WORDS + TAIL_WORDS + WING_WORDS + ARM_WORDS + LEG_WORDS + TRUNK_WORDS


def _is(token: str, words: tuple) -> bool:
    """A token is a word, its plural, or (words of 4 letters or more) the word followed by anything."""
    return any(token == w or token == w + "s" or (len(w) >= 4 and token.startswith(w)) for w in words)


def _words(name: str) -> tuple:
    """(core words, position modifiers) of a joint name."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    tokens = [t for t in re.split(r"[^a-z]+", spaced.lower()) if t]
    words, mods = [], set()
    for token in tokens:
        if token in PREFIXES and not _is(token, ALL_WORDS):
            mods.add(token)
            continue
        if not _is(token, ALL_WORDS):
            # "foreleg", "upperarm", "rthigh": a prefix or a one-letter side glued to a known word
            for prefix in PREFIXES + ("l", "r"):
                rest = token[len(prefix):]
                if token.startswith(prefix) and rest and _is(rest, ALL_WORDS):
                    mods.add(prefix)
                    token = rest
                    break
        words.append(token)
    return words, mods


def _region(name: str) -> int:
    words, mods = _words(name)
    def has(group):
        return any(_is(w, group) for w in words)
    if has(HEAD_WORDS):
        return HEAD
    if has(TAIL_WORDS):
        return TAIL
    if has(WING_WORDS):
        return WING
    arm, leg = has(ARM_WORDS), any(_is(w, LEG_WORDS) for w in words if w != "hips")   # "Hips" is the pelvis
    if arm or leg:
        if mods & set(FRONT_MODS):
            return FRONT
        if mods & set(HIND_MODS):
            return HIND
        if leg and not arm and mods & set(MID_MODS):
            return LIMB
        return FRONT if arm else HIND
    return TRUNK if has(TRUNK_WORDS) else UNKNOWN


def name_regions(names: list, num_joints: int) -> np.ndarray:
    """(num_joints,) int8 region of each joint; joints past the names (the annex's appendage bones) are UNKNOWN."""
    regions = np.full(num_joints, UNKNOWN, np.int8)
    for k, name in enumerate(names[:num_joints]):
        regions[k] = _region(str(name))
    return regions

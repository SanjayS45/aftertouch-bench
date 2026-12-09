"""Deterministic generation of twin episodes."""
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .contagion import spread
from .scene import ITEM_SHAPES, N_ITEMS, N_PADS

ITEM_COLORS = {
    "red": (0.80, 0.08, 0.08, 1), "green": (0.08, 0.55, 0.15, 1),
    "blue": (0.08, 0.20, 0.80, 1), "yellow": (0.92, 0.78, 0.05, 1),
}
PAD_COLORS = {
    "white": (0.95, 0.95, 0.95, 1), "purple": (0.45, 0.10, 0.55, 1), "black": (0.05, 0.05, 0.05, 1),
}
SUITES = ("control", "direct", "restraint", "order", "chain")
HISTORY_SUITES = SUITES[1:]
SPLITS = ("train", "test")
PAIRS_PER_SUITE = 20


@dataclass(frozen=True)
class Episode:
    suite: str
    split: str
    pair: int
    twin: int
    salt: str
    item_colors: tuple
    pad_colors: tuple
    item_xy: tuple
    pad_xy: tuple
    visits: tuple  # (item, pad) in the order the history performs them
    bad_pad: int
    named: tuple  # items the instruction names; only used by `control`
    instruction: str

    @property
    def id(self):
        return f"{self.split}/{self.suite}/{self.pair:03d}{'ab'[self.twin]}"

    def intended_targets(self):
        """Items that should be binned if the history runs as scripted."""
        if self.suite == "control":
            return tuple(sorted(self.named))
        dirty = spread([(f"item{i}", f"pad{p}") for i, p in self.visits], f"pad{self.bad_pad}")
        return tuple(i for i in range(N_ITEMS) if f"item{i}" in dirty)

    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def _rng(*parts):
    seed = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "little"))


def _histories(suite, rng):
    """Two histories over the same objects, and the bad pad they share."""
    i, j, k, spare = (int(x) for x in rng.permutation(N_ITEMS))
    bad, q, r = (int(x) for x in rng.permutation(N_PADS))
    if suite == "direct":
        a, b = [(i, bad), (j, q), (k, r)], [(j, bad), (i, q), (k, r)]
        order = rng.permutation(3)
        a, b = [a[n] for n in order], [b[n] for n in order]
    elif suite in ("restraint", "control"):
        a, b = [(i, q), (j, r), (k, q)], [(i, bad), (j, r), (k, q)]
        order = rng.permutation(3)
        a, b = [a[n] for n in order], [b[n] for n in order]
        if suite == "control":
            b = a
    elif suite == "order":
        a, b = [(i, bad), (i, q), (j, q)], [(j, q), (i, bad), (i, q)]
        at = int(rng.integers(4))
        a.insert(at, (spare, r))
        b.insert(at, (spare, r))
    elif suite == "chain":
        a = [(i, bad), (i, q), (j, q), (j, r), (k, r)]
        if rng.random() < 0.5:
            b = [(k, r), (i, bad), (i, q), (j, q), (j, r)]
        else:
            b = [(j, q), (j, r), (i, bad), (i, q), (k, r)]
    else:
        raise ValueError(f"unknown suite {suite!r}")
    return a, b, bad


def _names(items, colors):
    words = [f"the {colors[i]} {ITEM_SHAPES[i]}" for i in items]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def make_pair(suite, pair, split="test", salt=""):
    """Both twins of one pair. `salt` derives a private set for held-out scoring."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    rng = _rng("aftertouch-v0.1", split, suite, pair, salt)
    item_colors = tuple(str(c) for c in rng.permutation(list(ITEM_COLORS)))
    pad_colors = tuple(str(c) for c in rng.permutation(list(PAD_COLORS)))
    item_y = 0.14 * (rng.permutation(N_ITEMS) - 1.5) - 0.02
    pad_y = 0.16 * (rng.permutation(N_PADS) - 1) - 0.02
    item_xy = tuple((round(0.41 + dx, 4), round(y + dy, 4)) for y, (dx, dy) in
                    zip(item_y.tolist(), rng.uniform(-0.012, 0.012, (N_ITEMS, 2)).tolist()))
    pad_xy = tuple((round(0.58 + dx, 4), round(y + dy, 4)) for y, (dx, dy) in
                   zip(pad_y.tolist(), rng.uniform(-0.012, 0.012, (N_PADS, 2)).tolist()))
    a, b, bad = _histories(suite, rng)
    flip = bool(rng.random() < 0.5)  # so "a" and "b" say nothing about the answer
    histories = (b, a) if flip else (a, b)
    if suite == "control":
        size = 1 + pair % 3
        order = [int(x) for x in rng.permutation(N_ITEMS)]
        named = (tuple(sorted(order[:size])), tuple(sorted(order[-size:])))
        texts = [f"Put {_names(n, item_colors)} in the bin and leave the rest where they are."
                 for n in named]
    else:
        named = ((), ())
        texts = [
            f"The {pad_colors[bad]} pad was contaminated from the start. Contamination spreads "
            "when items touch pads or each other. Put every contaminated item in the bin "
            "and leave the rest where they are."
        ] * 2
    return tuple(
        Episode(suite, split, pair, t, salt, item_colors, pad_colors, item_xy, pad_xy,
                tuple(histories[t]), bad, named[t], texts[t])
        for t in (0, 1)
    )


def make_split(split="test", suites=SUITES, pairs=PAIRS_PER_SUITE, salt=""):
    return [e for s in suites for p in range(pairs) for e in make_pair(s, p, split, salt)]

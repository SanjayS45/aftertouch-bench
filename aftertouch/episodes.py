"""Deterministic generation of 2x2 episode groups.

A group crosses two histories with two instructions over one scene. Changing
either one changes the correct answer, so a policy that ignores the history or
the instruction cannot solve a whole group except by luck.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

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
GROUPS_PER_SUITE = 20
TEMPLATES = Path(__file__).parent / "templates.json"


def contaminated(visits, pad):
    """Items that should be binned after these (item, pad) visits."""
    dirty = spread([(f"item{i}", f"pad{p}") for i, p in visits], f"pad{pad}")
    return tuple(i for i in range(N_ITEMS) if f"item{i}" in dirty)


# Three wrong ways to answer. Suites are built so that each of them fails.


def direct_only(visits, pad):
    """Never follows contamination past the first item."""
    return tuple(sorted({i for i, p in visits if p == pad}))


def order_blind(visits, pad):
    """Knows which things touched, but not when."""
    items, pads = set(), {pad}
    for _ in visits:
        items |= {i for i, p in visits if p in pads}
        pads |= {p for i, p in visits if i in items}
    return tuple(sorted(items))


def one_hop(visits, pad):
    """Follows contamination through one further pad, then stops."""
    hops = {("pad", pad): 0}
    for i, p in visits:
        a, b = ("item", i), ("pad", p)
        best = min(hops.get(a, 99), hops.get(b, 99)) + 1
        hops[a], hops[b] = min(hops.get(a, 99), best), min(hops.get(b, 99), best)
    # pad -> item -> pad -> item is three touches.
    return tuple(i for i in range(N_ITEMS) if hops.get(("item", i), 99) <= 3)


@dataclass(frozen=True)
class Episode:
    suite: str
    split: str
    group: int
    history: int  # which of the group's two histories
    reveal: int  # which of the group's two instructions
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
        return f"{self.split}/{self.suite}/{self.group:03d}-{'ab'[self.history]}{self.reveal + 1}"

    @property
    def key(self):
        return self.suite, self.group, self.history, self.reveal

    def intended_targets(self):
        """Items that should be binned if the history runs as scripted."""
        if self.suite == "control":
            return tuple(sorted(self.named))
        return contaminated(self.visits, self.bad_pad)

    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def _rng(*parts):
    seed = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "little"))


@lru_cache(maxsize=1)
def _templates():
    return json.loads(TEMPLATES.read_text())


def _design(suite, rng):
    """Two histories and the two pads that the group's instructions name."""
    items = [int(x) for x in rng.permutation(N_ITEMS)]
    pads = [int(x) for x in rng.permutation(N_PADS)]
    if suite == "direct":
        histories = [(0, 0), (1, 1), (2, 2)], [(1, 0), (0, 1), (2, 2)]
        named = [0, 1]
    elif suite in ("restraint", "control"):
        # Each history leaves one of the two named pads untouched.
        histories = [(0, 0), (1, 2), (2, 2)], [(0, 1), (1, 2), (2, 2)]
        named = [0, 1]
    elif suite in ("order", "chain"):
        options = _templates()[suite]
        first, second, named = options[int(rng.integers(len(options)))]
        histories = first, second
    else:
        raise ValueError(f"unknown suite {suite!r}")
    if suite in ("direct", "restraint", "control"):
        order = rng.permutation(3)
        histories = [[h[n] for n in order] for h in histories]
    # Shuffle the labels so that "a", "b", "1" and "2" say nothing about the answer.
    histories = [histories[int(n)] for n in rng.permutation(2)]
    named = [named[int(n)] for n in rng.permutation(2)]
    return [tuple((items[i], pads[p]) for i, p in h) for h in histories], [pads[p] for p in named]


def _names(items, colors):
    words = [f"the {colors[i]} {ITEM_SHAPES[i]}" for i in items]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def make_group(suite, group, split="test", salt=""):
    """The four episodes of one group. `salt` derives a private set for held-out scoring."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    rng = _rng("aftertouch-v0.1", split, suite, group, salt)
    item_colors = tuple(str(c) for c in rng.permutation(list(ITEM_COLORS)))
    pad_colors = tuple(str(c) for c in rng.permutation(list(PAD_COLORS)))
    item_y = 0.14 * (rng.permutation(N_ITEMS) - 1.5) - 0.02
    pad_y = 0.16 * (rng.permutation(N_PADS) - 1) - 0.02
    item_xy = tuple((round(0.41 + dx, 4), round(y + dy, 4)) for y, (dx, dy) in
                    zip(item_y.tolist(), rng.uniform(-0.012, 0.012, (N_ITEMS, 2)).tolist()))
    pad_xy = tuple((round(0.58 + dx, 4), round(y + dy, 4)) for y, (dx, dy) in
                   zip(pad_y.tolist(), rng.uniform(-0.012, 0.012, (N_PADS, 2)).tolist()))
    histories, bad = _design(suite, rng)
    if suite == "control":
        size = 1 + group % 3
        order = [int(x) for x in rng.permutation(N_ITEMS)]
        named = [tuple(sorted(order[:size])), tuple(sorted(order[-size:]))]
        texts = [f"Put {_names(n, item_colors)} in the bin and leave the rest where they are."
                 for n in named]
    else:
        named = [(), ()]
        texts = [
            f"The {pad_colors[p]} pad was contaminated from the start. Contamination spreads "
            "when items touch pads or each other. Put every contaminated item in the bin "
            "and leave the rest where they are." for p in bad
        ]
    return tuple(
        Episode(suite, split, group, h, r, salt, item_colors, pad_colors, item_xy, pad_xy,
                histories[h], bad[r], named[r], texts[r])
        for h in (0, 1) for r in (0, 1)
    )


def make_split(split="test", suites=SUITES, groups=GROUPS_PER_SUITE, salt=""):
    return [e for s in suites for g in range(groups) for e in make_group(s, g, split, salt)]

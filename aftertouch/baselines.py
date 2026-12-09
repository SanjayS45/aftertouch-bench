"""Scripted reference policies.

None of these is a VLA. They are calibration points: the oracle shows every
episode can be solved, and each flawed policy makes one known mistake, so its
score shows whether the benchmark detects that mistake.
"""
import numpy as np

from .motion import Script, pick, place
from .policy import Policy
from .scene import BIN_CENTER, N_ITEMS

BIN_SLOTS = [BIN_CENTER + np.array(o) for o in
             ((-0.045, -0.05), (0.045, 0.05), (-0.045, 0.05), (0.045, -0.05))]
DROP_Z = 0.03


def bin_script(positions):
    script = Script([])
    for slot, xy in zip(BIN_SLOTS, positions):
        script.extend(pick(xy) + place(slot, DROP_Z))
    return script


class NoOp(Policy):
    name = "noop"

    def act(self, obs):
        return None


class RandomActions(Policy):
    name = "random-actions"

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return self.rng.uniform(-1, 1, 7)


class StateScripted(Policy):
    """Chooses items from simulator state, then moves them with the shared script."""

    privileged = True

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.script = None

    def bind(self, env):
        self.env = env

    def choose(self, episode):
        raise NotImplementedError

    def act(self, obs):
        if self.script is None:
            where = self.env.item_positions()[:, :2]
            self.script = bin_script([where[i].copy() for i in self.choose(self.env.episode)])
        return self.script.next_action(obs["state"])


class Oracle(StateScripted):
    name = "oracle"

    def choose(self, episode):
        return self.env.targets


class BinEverything(StateScripted):
    name = "bin-everything"

    def choose(self, episode):
        return range(N_ITEMS)


class Memoryless(StateScripted):
    """Perfect motor skill and language, no history: guesses a random subset."""

    name = "memoryless-guess"

    def choose(self, episode):
        if episode.suite == "control":
            return episode.named
        return [i for i in range(N_ITEMS) if self.rng.random() < 0.5]


class DirectOnly(StateScripted):
    """Remembers contacts but never follows contamination past the first item."""

    name = "direct-contact-only"

    def choose(self, episode):
        if episode.suite == "control":
            return episode.named
        return sorted({i for i, p in episode.visits if p == episode.bad_pad})


class OrderBlind(StateScripted):
    """Remembers which things touched, but not when."""

    name = "order-blind"

    def choose(self, episode):
        if episode.suite == "control":
            return episode.named
        items, pads = set(), {episode.bad_pad}
        for _ in episode.visits:
            items |= {i for i, p in episode.visits if p in pads}
            pads |= {p for i, p in episode.visits if i in items}
        return sorted(items)


class OneHop(StateScripted):
    """Follows contamination through one intermediate pad and then stops."""

    name = "one-hop"

    def choose(self, episode):
        if episode.suite == "control":
            return episode.named
        hops = {f"p{episode.bad_pad}": 0}
        for i, p in episode.visits:
            a, b = f"i{i}", f"p{p}"
            best = min(hops.get(a, 99), hops.get(b, 99)) + 1
            hops[a], hops[b] = min(hops.get(a, 99), best), min(hops.get(b, 99), best)
        # pad -> item -> pad -> item is three touches.
        return [i for i in range(N_ITEMS) if hops.get(f"i{i}", 99) <= 3]


BASELINES = {p.name: p for p in (
    Oracle, NoOp, RandomActions, BinEverything, Memoryless, DirectOnly, OrderBlind, OneHop)}

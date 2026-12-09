"""Scripted reference policies.

None of these is a VLA. They are calibration points: the oracle shows every
episode can be solved, and each flawed policy makes one known mistake, so its
score shows whether the benchmark detects that mistake.
"""
import numpy as np

from .episodes import contaminated, direct_only, one_hop, order_blind
from .motion import Script, pick, place
from .policy import Policy
from .scene import BIN_CENTER, N_ITEMS, N_PADS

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


class InstructionBlind(StateScripted):
    """Perfect memory and reasoning, but guesses which pad the instruction named."""

    name = "instruction-blind"

    def choose(self, episode):
        if episode.suite == "control":
            return [i for i in range(N_ITEMS) if self.rng.random() < 0.5]
        return contaminated(episode.visits, int(self.rng.integers(N_PADS)))


class Shortcut(StateScripted):
    """Understands the instruction but applies a wrong contamination rule."""

    rule = None

    def choose(self, episode):
        if episode.suite == "control":
            return episode.named
        return type(self).rule(episode.visits, episode.bad_pad)


class DirectOnly(Shortcut):
    name, rule = "direct-contact-only", staticmethod(direct_only)


class OrderBlind(Shortcut):
    name, rule = "order-blind", staticmethod(order_blind)


class OneHop(Shortcut):
    name, rule = "one-hop", staticmethod(one_hop)


BASELINES = {p.name: p for p in (
    Oracle, NoOp, RandomActions, BinEverything, Memoryless, InstructionBlind,
    DirectOnly, OrderBlind, OneHop)}

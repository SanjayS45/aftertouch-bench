"""Result bundles: a claim plus the actions needed to check it.

A bundle holds every action of every episode. Verification regenerates each
episode, replays the actions in a fresh simulation and recomputes all scores.
Nothing in the claim is trusted.
"""
import json

import mujoco
import numpy as np

from . import __version__
from .env import REPAIR_STEPS, AfterTouchEnv
from .episodes import PAIRS_PER_SUITE, SUITES, make_split
from .scoring import score


class ActionReplay:
    """Policy that plays back recorded actions."""

    name, privileged = "replay", False

    def __init__(self, actions):
        self.actions = iter(actions)

    def reset(self, seed):
        pass

    def observe(self, obs):
        pass

    def act(self, obs):
        return next(self.actions, None)


def save(path, rollouts, policy, split, pairs, salt="", seed=0, suites=SUITES):
    meta = {
        "format": 1, "aftertouch": __version__, "mujoco": mujoco.__version__,
        "policy": policy.name, "privileged": policy.privileged, "seed": seed,
        "split": split, "pairs": pairs, "salt": salt, "suites": list(suites),
        "episodes": {r.episode.id: {"digest": r.episode.digest(), **r.grade.to_dict()} for r in rollouts},
    }
    arrays = {r.episode.id: r.actions for r in rollouts}
    with open(path, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}


def verify(path, env=None, progress=None):
    """Replay a bundle. Returns (problems, recomputed score, metadata)."""
    from .runner import run_episode

    meta, actions = load(path)
    problems = []
    for key, mine in (("aftertouch", __version__), ("mujoco", mujoco.__version__)):
        if meta.get(key) != mine:
            problems.append(f"made with {key} {meta.get(key)}, this is {mine}")
    if list(meta["suites"]) != list(SUITES) or meta["pairs"] != PAIRS_PER_SUITE:
        problems.append("not a full run: some suites or pairs are missing")
    episodes = make_split(meta["split"], meta["suites"], meta["pairs"], meta["salt"])
    extra = set(actions) - {e.id for e in episodes}
    if extra:
        problems.append(f"unexpected episodes: {sorted(extra)[:3]}")
    own_env = env is None
    env = env or AfterTouchEnv(render=False)
    results = {}
    for ep in episodes:
        claim, acts = meta["episodes"].get(ep.id), actions.get(ep.id)
        if claim is None or acts is None:
            problems.append(f"{ep.id}: missing")
            acts = np.zeros((0, 7), np.float32)
        elif acts.ndim != 2 or acts.shape[1] != 7 or len(acts) > REPAIR_STEPS or not np.isfinite(acts).all():
            problems.append(f"{ep.id}: invalid actions")
            acts = np.zeros((0, 7), np.float32)
        elif claim.get("digest") != ep.digest():
            problems.append(f"{ep.id}: episode definition differs")
        g = run_episode(env, ActionReplay(acts), ep).grade
        if claim is not None and {k: claim.get(k) for k in g.to_dict()} != g.to_dict():
            problems.append(f"{ep.id}: claimed result does not match the replay")
        results[ep.suite, ep.pair, ep.twin] = g
        if progress:
            progress(ep, g)
    if own_env:
        env.close()
    return problems, score(results), meta

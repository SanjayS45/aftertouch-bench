"""Run a policy over episodes and keep everything needed to re-check the result."""
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .env import REPAIR_STEPS
from .grading import Grade


@dataclass
class Rollout:
    episode: object
    grade: Grade
    actions: np.ndarray = field(repr=False)
    snap_distance: float = 0.0


def policy_seed(episode, seed=0):
    """Per-episode seed. Depends on the episode's identity, never on its answer."""
    digest = hashlib.sha256(f"{seed}|{episode.id}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def run_episode(env, policy, episode, seed=0, on_step=None):
    env.reset(episode)
    policy.reset(policy_seed(episode, seed))
    if policy.privileged:
        policy.bind(env)
    for obs in env.history(on_step):
        policy.observe(obs)
    obs = env.reveal()
    actions = []
    while len(actions) < REPAIR_STEPS:
        action = policy.act(obs)
        if action is None:
            break
        # Stored and applied at the same precision, so a replay is exact.
        action = np.asarray(action, dtype=np.float32)
        obs = env.step(action)
        actions.append(action)
        if on_step:
            on_step(env)
    result = env.finish()
    return Rollout(episode, result, np.array(actions, np.float32).reshape(-1, 7), env.snap_distance)

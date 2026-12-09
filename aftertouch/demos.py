"""Export oracle demonstrations for fine-tuning. Training split only."""
import numpy as np

from .baselines import Oracle
from .runner import run_episode


class Recorder(Oracle):
    def reset(self, seed):
        super().reset(seed)
        self.history, self.frames, self.actions = [], [], []

    def observe(self, obs):
        self.history.append(obs)

    def act(self, obs):
        action = super().act(obs)
        if action is not None:
            self.frames.append(obs)
            self.actions.append(np.asarray(action, np.float32))
        return action


def _stack(prefix, observations):
    out = {f"{prefix}.image.{k}": np.stack([o["images"][k] for o in observations])
           for k in observations[0]["images"]}
    out.update({f"{prefix}.state.{k}": np.stack([np.asarray(o["state"][k]) for o in observations])
                for k in observations[0]["state"]})
    return out


def export(env, episode, path):
    """Write one demonstration. Returns False if there is nothing to demonstrate."""
    if episode.split != "train":
        raise ValueError("demonstrations may only come from the train split")
    rec = Recorder()
    rollout = run_episode(env, rec, episode)
    if not rollout.grade.success:
        raise RuntimeError(f"the oracle failed {episode.id}")
    if not rec.actions:
        return False  # the right answer is to do nothing
    with open(path, "wb") as f:
        np.savez_compressed(f, instruction=np.array(episode.instruction), action=np.stack(rec.actions),
                            **_stack("history", rec.history), **_stack("repair", rec.frames))
    return True

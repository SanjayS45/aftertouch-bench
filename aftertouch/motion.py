"""Scripted pick-and-place that uses only the policy's own proprioception."""
import numpy as np

from .control import MAX_ROTATION, MAX_TRANSLATION

TRAVEL_Z = 0.13
GRASP_Z = 0.020
OPEN, CLOSED = -1.0, 1.0
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # gripper pointing at the table


def _rotation_error(quat):
    """Rotation vector that takes `quat` to DOWN."""
    w, x, y, z = DOWN
    a, b, c, d = quat[0], -quat[1], -quat[2], -quat[3]
    diff = np.array([
        w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a,
    ])
    if diff[0] < 0:
        diff = -diff
    return 2 * diff[1:]


SPEED = 0.7  # fraction of the fastest allowed translation
GAIN = 0.35  # low enough not to overshoot the arm's tracking lag


def move(target, grip, tol=0.006, limit=120, hold=0):
    """Generator of actions. Send it the latest observation state."""
    state = yield None
    settled = 0
    for _ in range(limit):
        error = np.asarray(target) - state["eef_pos"]
        settled = settled + 1 if np.linalg.norm(error) < tol else 0
        if settled > hold:
            return
        action = np.empty(7)
        action[:3] = GAIN * error / MAX_TRANSLATION
        action[:3] *= min(1.0, SPEED / max(np.linalg.norm(action[:3]), 1e-9))
        action[3:6] = np.clip(0.2 * _rotation_error(state["eef_quat"]) / MAX_ROTATION, -1, 1)
        action[6] = grip
        state = yield action


def dwell(grip, steps):
    yield None
    for _ in range(steps):
        yield np.array([0, 0, 0, 0, 0, 0, grip], dtype=float)


def pick(xy):
    x, y = xy
    return [move((x, y, TRAVEL_Z), OPEN, tol=0.012), move((x, y, GRASP_Z), OPEN, tol=0.003, hold=2),
            dwell(CLOSED, 6), move((x, y, TRAVEL_Z), CLOSED, tol=0.03)]


def place(xy, z=GRASP_Z):
    x, y = xy
    return [move((x, y, TRAVEL_Z), CLOSED, tol=0.010), move((x, y, z), CLOSED, tol=0.003, hold=2),
            dwell(OPEN, 5), move((x, y, TRAVEL_Z), OPEN, tol=0.03)]


class Script:
    """Runs a list of motions one action at a time."""

    def __init__(self, motions):
        self.queue = list(motions)
        self.current = None

    def extend(self, motions):
        self.queue.extend(motions)

    def next_action(self, state):
        """The next action, or None when every motion has finished."""
        while True:
            if self.current is None:
                if not self.queue:
                    return None
                self.current = self.queue.pop(0)
                next(self.current)
            try:
                return self.current.send(state)
            except StopIteration:
                self.current = None

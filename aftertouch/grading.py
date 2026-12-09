"""Outcome grading from the final physical state."""
from dataclasses import asdict, dataclass

import numpy as np

from .scene import BIN_CENTER, BIN_HALF, N_ITEMS

MAX_DISPLACEMENT = 0.05
BIN_MAX_Z = 0.09  # allows one item resting on another


@dataclass(frozen=True)
class Grade:
    success: bool
    targets: tuple
    binned: tuple
    missed: tuple
    wrongly_binned: tuple
    displaced: tuple

    def to_dict(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def held_items(model, data):
    """Items still touching the robot."""
    items = {model.geom(f"item{i}").id: i for i in range(N_ITEMS)}
    robot = model.body("link0").id
    held = set()
    for k in range(data.ncon):
        pair = data.contact[k].geom1, data.contact[k].geom2
        for g, other in (pair, pair[::-1]):
            if g in items and model.body_rootid[model.geom_bodyid[other]] == robot:
                held.add(items[g])
    return held


def grade(model, data, targets, start_positions):
    targets = set(targets)
    held = held_items(model, data)
    binned, displaced = set(), set()
    for i in range(N_ITEMS):
        pos = data.body(f"item{i}").xpos
        if i not in held and np.all(np.abs(pos[:2] - BIN_CENTER) < BIN_HALF) and 0 < pos[2] < BIN_MAX_Z:
            binned.add(i)
        elif i not in targets and np.linalg.norm(pos - start_positions[i]) > MAX_DISPLACEMENT:
            displaced.add(i)
    missed, wrong = targets - binned, binned - targets
    return Grade(not (missed or wrong or displaced),
                 *(tuple(sorted(s)) for s in (targets, binned, missed, wrong, displaced)))

"""A reference policy that uses only what a VLA is given.

It reads the instruction, the agentview image and proprioception. It never
touches simulator state, so its score is evidence that the observations contain
everything needed to solve an episode. It is hand-written for this scene
(known camera, known colours) and is not a learned policy.
"""
import re

import numpy as np

from .baselines import bin_script
from .contagion import spread
from .episodes import ITEM_COLORS, PAD_COLORS
from .policy import Policy
from .scene import CAMERA_FOVY, CAMERA_POS, camera_axes

ITEM_VIEW_Z = 0.024  # height at which an item's visible centroid lies over its centre
ON_PAD = 0.03
STILL = 0.006
FRAMES_TO_COUNT = 3


def masks(image):
    r, g, b = np.moveaxis(image.astype(float) + 1, -1, 0)
    high, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    return {
        "red": (r > 2.5 * g) & (r > 2.5 * b) & (r > 50),
        "green": (g > 1.8 * r) & (g > 1.8 * b) & (g > 35),
        "blue": (b > 1.8 * r) & (b > 1.8 * g) & (b > 50),
        "yellow": (r > 2.5 * b) & (g > 2.5 * b) & (g > 50),
        "purple": (r > 1.8 * g) & (b > 1.8 * g) & (b < 1.8 * r) & (r < 1.8 * b) & (b > 35),
        "white": (low > 150) & (high < 1.12 * low),
        "black": high < 35,
    }


def to_table(rows, cols, size, z):
    """Intersect pixel rays with the horizontal plane at height z."""
    right, up, back = camera_axes()
    f = size / 2 / np.tan(np.radians(CAMERA_FOVY) / 2)
    ray = (np.outer((cols + 0.5 - size / 2) / f, right)
           - np.outer((rows + 0.5 - size / 2) / f, up) - back)
    t = (z - CAMERA_POS[2]) / ray[:, 2]
    return (np.array(CAMERA_POS) + ray * t[:, None])[:, :2]


def locate(mask, z, low=(0.30, -0.36), high=(0.70, 0.30), min_pixels=15):
    rows, cols = np.nonzero(mask)
    if len(rows) < min_pixels:
        return None
    xy = to_table(rows, cols, mask.shape[0], z)
    keep = np.all((xy > low) & (xy < high), axis=1)
    if keep.sum() < min_pixels:
        return None
    xy = xy[keep]
    near = np.linalg.norm(xy - np.median(xy, axis=0), axis=1) < 0.07
    xy = xy[near]
    return (xy.min(axis=0) + xy.max(axis=0)) / 2 if len(xy) >= min_pixels else None


class PixelReference(Policy):
    name = "pixel-reference"

    def reset(self, seed):
        self.pads = None
        self.last = {}
        self.still = {}
        self.contacts = []
        self.script = None

    def observe(self, obs):
        seen = masks(obs["images"]["agentview"])
        if self.pads is None:
            self.pads = {c: locate(seen[c], 0.004, low=(0.50, -0.30)) for c in PAD_COLORS}
        for color in ITEM_COLORS:
            xy = locate(seen[color], ITEM_VIEW_Z)
            pad = None
            if xy is not None:
                moved = np.linalg.norm(xy - self.last.get(color, xy + 1))
                near = [p for p, at in self.pads.items()
                        if at is not None and np.linalg.norm(xy - at) < ON_PAD]
                if near and moved < STILL:
                    pad = near[0]
                self.last[color] = xy
            self.still[color] = self.still.get(color, 0) + 1 if pad else 0
            if self.still[color] == FRAMES_TO_COUNT:
                self.contacts.append((color, pad))

    def _targets(self, text):
        bad = re.match(r"The (\w+) pad was contaminated", text)
        if bad:
            return [c for c in ITEM_COLORS if c in spread(self.contacts, bad.group(1))]
        return [c for c in ITEM_COLORS if re.search(rf"\b{c}\b", text)]

    def act(self, obs):
        if self.script is None:
            seen = masks(obs["images"]["agentview"])
            found = [locate(seen[c], ITEM_VIEW_Z) for c in self._targets(obs["instruction"])]
            self.script = bin_script([xy for xy in found if xy is not None])
        return self.script.next_action(obs["state"])

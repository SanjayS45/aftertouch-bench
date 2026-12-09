"""The tabletop: a Panda, four items, three pads and a bin.

The model is compiled once. Episodes change only colours and positions, so
every episode has the same dynamics.
"""
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

PANDA_XML = Path(__file__).parent / "assets" / "franka_emika_panda" / "panda.xml"

N_ITEMS = 4
N_PADS = 3
ITEM_HALF = 0.02
PAD_HALF = (0.045, 0.045, 0.002)
ITEM_SHAPES = ("cube", "cylinder", "cube", "cylinder")

BIN_CENTER = np.array([0.48, 0.40])
BIN_HALF = np.array([0.10, 0.10])  # interior
BIN_WALL = 0.006
BIN_HEIGHT = 0.035

ARM_HOME = np.array([0.0, -0.35, 0.0, -2.35, 0.0, 2.0, 0.7853])
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0
CAMERA_POS = [1.22, 0.11, 0.80]
CAMERA_TARGET = [0.47, 0.11, 0.02]
CAMERA_FOVY = 44
IMAGE_SIZE = 256
CAMERAS = ("agentview", "wrist")


def _add_static(spec):
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    world.add_light(pos=[0.3, -0.6, 1.8], dir=[0.1, 0.35, -1], diffuse=[0.35] * 3, castshadow=False)
    world.add_light(pos=[1.2, 0.6, 1.8], dir=[-0.4, -0.3, -1], diffuse=[0.2] * 3, castshadow=False)
    world.add_geom(
        name="table", type=box, size=[0.6, 0.75, 0.02], pos=[0.35, 0, -0.02],
        rgba=[0.72, 0.66, 0.56, 1], friction=[1, 0.005, 0.0001],
    )
    cx, cy = BIN_CENTER
    hx, hy = BIN_HALF
    grey = [0.40, 0.42, 0.45, 1]
    world.add_geom(name="bin_floor", type=box, size=[hx, hy, 0.001], pos=[cx, cy, 0.001], rgba=grey)
    h, t = BIN_HEIGHT / 2, BIN_WALL / 2
    for name, size, pos in (
        ("bin_xn", [t, hy + 2 * t, h], [cx - hx - t, cy, h]),
        ("bin_xp", [t, hy + 2 * t, h], [cx + hx + t, cy, h]),
        ("bin_yn", [hx, t, h], [cx, cy - hy - t, h]),
        ("bin_yp", [hx, t, h], [cx, cy + hy + t, h]),
    ):
        world.add_geom(name=name, type=box, size=size, pos=pos, rgba=grey)


def camera_axes():
    """Right, up and backward axes of the fixed agentview camera."""
    back = np.subtract(CAMERA_POS, CAMERA_TARGET).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    return right, np.cross(back, right), back


@lru_cache(maxsize=1)
def _compiled():
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.38] * 3
    spec.visual.headlight.diffuse = [0.12] * 3
    spec.visual.headlight.specular = [0] * 3
    # The real Franka controller compensates for the arm's own weight.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1
    _add_static(spec)

    cam = spec.worldbody.add_camera(name="agentview", pos=CAMERA_POS, fovy=CAMERA_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = np.concatenate(camera_axes()[:2])

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.002] * 3, rgba=[0, 0, 0, 0])
    wrist = hand.add_camera(name="wrist", pos=[0.07, 0, 0.02], fovy=75)
    wrist.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    wrist.alt.xyaxes = [0, 1, 0, 0.97, 0, 0.24]

    for i in range(N_PADS):
        body = spec.worldbody.add_body(name=f"pad{i}", pos=[0.6, 0.15 * (i - 1), PAD_HALF[2]])
        body.add_geom(name=f"pad{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PAD_HALF),
                      friction=[1, 0.005, 0.0001])
    for i, shape in enumerate(ITEM_SHAPES):
        body = spec.worldbody.add_body(name=f"item{i}", pos=[0.4, 0.14 * (i - 1.5), ITEM_HALF])
        body.add_freejoint(name=f"item{i}")
        kind = mujoco.mjtGeom.mjGEOM_BOX if shape == "cube" else mujoco.mjtGeom.mjGEOM_CYLINDER
        body.add_geom(name=f"item{i}", type=kind, size=[ITEM_HALF] * 3, mass=0.05,
                      friction=[1.5, 0.01, 0.0005], condim=4)
    return spec.compile()


def new_model():
    """A private copy of the compiled model that an episode may recolour."""
    import copy

    return copy.copy(_compiled())

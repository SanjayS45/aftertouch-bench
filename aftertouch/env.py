"""The episode loop: history, reveal, repair, grade."""
import mujoco
import numpy as np

from . import motion
from .contagion import ContactLog, spread
from .control import CONTROL_HZ, SUBSTEPS, EndEffectorController
from .episodes import ITEM_COLORS, PAD_COLORS
from .grading import grade
from .scene import (ARM_HOME, CAMERAS, GRIPPER_OPEN, IMAGE_SIZE, ITEM_HALF, N_ITEMS, PAD_HALF,
                    new_model)

REPAIR_STEPS = 800  # 40 s, the same for every episode
SETTLE_STEPS = 20
MAX_SNAP = 0.010  # metres the reveal may move an item to make a group identical
HISTORY_FRAME_EVERY = 4  # the policy sees the history at 5 Hz
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


class HistoryError(RuntimeError):
    """The scripted history did not produce the contacts it was meant to."""


class AfterTouchEnv:
    """One episode at a time. Call reset, history, reveal, step, then finish."""

    def __init__(self, render=True, image_size=IMAGE_SIZE):
        self.model = new_model()
        self.data = mujoco.MjData(self.model)
        self.controller = EndEffectorController(self.model)
        self.renderer = mujoco.Renderer(self.model, image_size, image_size) if render else None
        self.episode = None
        self.phase = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def reset(self, episode):
        m, d = self.model, self.data
        self.episode = episode
        for i in range(N_ITEMS):
            m.geom(f"item{i}").rgba = ITEM_COLORS[episode.item_colors[i]]
        for p, (x, y) in enumerate(episode.pad_xy):
            m.geom(f"pad{p}").rgba = PAD_COLORS[episode.pad_colors[p]]
            m.body(f"pad{p}").pos = [x, y, PAD_HALF[2]]
        mujoco.mj_resetData(m, d)
        mujoco.mj_setConst(m, mujoco.MjData(m))
        d.qpos[:7], d.qpos[7:9] = ARM_HOME, 0.04
        d.ctrl[:7], d.ctrl[7] = ARM_HOME, GRIPPER_OPEN
        for i, (x, y) in enumerate(episode.item_xy):
            d.joint(f"item{i}").qpos = [x, y, ITEM_HALF, 1, 0, 0, 0]
        mujoco.mj_step(m, d, 500)
        d.time = 0
        mujoco.mj_forward(m, d)
        self.canonical = np.empty(mujoco.mj_stateSize(m, STATE))
        mujoco.mj_getState(m, d, self.canonical, STATE)
        self.controller.reset(d)
        self.start_positions = self.item_positions()
        self.log = ContactLog(m)
        self.log.update(d)
        self.phase = "history"
        self.steps = 0

    def item_positions(self):
        return np.array([self.data.body(f"item{i}").xpos for i in range(N_ITEMS)])

    def proprioception(self):
        d = self.data
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, d.site("tcp").xmat)
        return {
            "eef_pos": d.site("tcp").xpos.copy(), "eef_quat": quat,
            "gripper_width": float(d.qpos[7] + d.qpos[8]), "joints": d.qpos[:7].copy(),
        }

    def observe(self, instruction=""):
        obs = {"state": self.proprioception(), "instruction": instruction, "images": {}}
        if self.renderer is not None:
            for cam in CAMERAS:
                self.renderer.update_scene(self.data, camera=cam)
                obs["images"][cam] = self.renderer.render().copy()
        return obs

    def _advance(self, action, log=False):
        self.controller.apply(self.data, action)
        if log:
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                self.log.update(self.data)
        else:
            mujoco.mj_step(self.model, self.data, SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)

    def history(self, on_step=None):
        """Play the scripted history, yielding observations at 5 Hz."""
        assert self.phase == "history", "call reset first"
        tick = 0
        yield self.observe()
        for item, pad in self.episode.visits:
            script = motion.Script(
                motion.pick(self.data.body(f"item{item}").xpos[:2].copy())
                + motion.place(self.episode.pad_xy[pad], motion.GRASP_Z + 2 * PAD_HALF[2])
            )
            returning = False
            while True:
                action = script.next_action(self.proprioception())
                if action is None:
                    if returning:
                        break
                    returning = True
                    script.extend(motion.pick(self.data.body(f"item{item}").xpos[:2].copy())
                                  + motion.place(self.episode.item_xy[item]))
                    continue
                self._advance(action, log=True)
                tick += 1
                if on_step:
                    on_step(self)
                if tick % HISTORY_FRAME_EVERY == 0:
                    yield self.observe()
        self.history_steps = tick
        self.phase = "reveal"

    def _truth(self):
        """Targets from recorded contacts, checked against the intended history."""
        ep = self.episode
        pairs = self.log.pairs()
        dirty = spread(pairs, f"pad{ep.bad_pad}")
        touched = tuple(i for i in range(N_ITEMS) if f"item{i}" in dirty)
        wanted = {(f"item{i}", f"pad{p}") for i, p in ep.visits}
        if set(pairs) != wanted:
            raise HistoryError(f"{ep.id}: contacts {sorted(set(pairs))}, expected {sorted(wanted)}")
        targets = ep.intended_targets() if ep.suite == "control" else touched
        if targets != ep.intended_targets():
            raise HistoryError(f"{ep.id}: contacts imply {targets}, script {ep.intended_targets()}")
        return targets

    def reveal(self):
        """Restore the canonical scene and give the policy its instruction."""
        assert self.phase == "reveal", "consume history first"
        self.targets = self._truth()
        # How far the history left the scene from the state its group shares.
        self.snap_distance = float(np.linalg.norm(
            self.item_positions() - self.start_positions, axis=1).max())
        if self.snap_distance > MAX_SNAP:
            raise HistoryError(f"{self.episode.id}: an item ended {self.snap_distance:.3f} m from home")
        mujoco.mj_setState(self.model, self.data, self.canonical, STATE)
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset(self.data)
        self.phase = "repair"
        return self.observe(self.episode.instruction)

    def step(self, action):
        assert self.phase == "repair", "call reveal first"
        if self.steps >= REPAIR_STEPS:
            raise RuntimeError("the repair budget is used up")
        self._advance(action)
        self.steps += 1
        return self.observe(self.episode.instruction)

    def finish(self):
        """Let the scene settle with the last command held, then grade it."""
        assert self.phase == "repair", "call reveal first"
        mujoco.mj_step(self.model, self.data, SETTLE_STEPS * SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)
        self.phase = "done"
        return grade(self.model, self.data, self.targets, self.start_positions)


assert CONTROL_HZ * SUBSTEPS * 0.002 == 1.0

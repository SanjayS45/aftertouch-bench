"""End-effector control shared by the history script and every policy.

Actions are 7 numbers in [-1, 1] at 20 Hz: translation, rotation vector and
gripper, all in the robot base frame. This is the delta end-effector convention
used by LIBERO-style VLA datasets. Gripper: -1 opens, +1 closes.
"""
import mujoco
import numpy as np

from .scene import ARM_HOME, GRIPPER_CLOSED, GRIPPER_OPEN

CONTROL_HZ = 20
SUBSTEPS = 25
ACTION_DIM = 7
MAX_TRANSLATION = 0.025  # metres per control step
MAX_ROTATION = 0.15  # radians per control step
MAX_LEAD = 0.06  # how far the commanded pose may run ahead of the arm
WORKSPACE_LOW = np.array([0.25, -0.40, 0.005])
WORKSPACE_HIGH = np.array([0.72, 0.52, 0.50])


class EndEffectorController:
    def __init__(self, model):
        self.model = model
        self.site = model.site("tcp").id
        self.scratch = mujoco.MjData(model)
        self.low, self.high = model.jnt_range[:7].T
        self.pos = self.quat = None

    def reset(self, data):
        self.pos = data.site_xpos[self.site].copy()
        self.quat = np.empty(4)
        mujoco.mju_mat2Quat(self.quat, data.site_xmat[self.site])

    def apply(self, data, action):
        """Move the commanded pose by one action and write actuator targets."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"an action must be {ACTION_DIM} finite numbers, got {action!r}")
        action = np.clip(action, -1.0, 1.0)
        here = data.site_xpos[self.site]
        pos = self.pos + action[:3] * MAX_TRANSLATION
        pos = here + np.clip(pos - here, -MAX_LEAD, MAX_LEAD)
        self.pos = np.clip(pos, WORKSPACE_LOW, WORKSPACE_HIGH)
        turn = action[3:6] * MAX_ROTATION
        angle = np.linalg.norm(turn)
        if angle > 1e-9:
            step = np.empty(4)
            mujoco.mju_axisAngle2Quat(step, turn / angle, angle)
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, step, self.quat)
            self.quat = quat / np.linalg.norm(quat)
        data.ctrl[:7] = self._solve(data.ctrl[:7])
        # Map [-1, 1] to [open, closed].
        closed = (action[6] + 1) / 2
        data.ctrl[7] = GRIPPER_OPEN + closed * (GRIPPER_CLOSED - GRIPPER_OPEN)

    def _solve(self, seed):
        """Damped least squares IK from the last joint targets."""
        d, q = self.scratch, np.array(seed)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        current, error = np.empty(4), np.empty(6)
        for _ in range(12):
            d.qpos[:7] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            error[:3] = self.pos - d.site_xpos[self.site]
            mujoco.mju_mat2Quat(current, d.site_xmat[self.site])
            conj, diff = np.empty(4), np.empty(4)
            mujoco.mju_negQuat(conj, current)
            mujoco.mju_mulQuat(diff, self.quat, conj)
            mujoco.mju_quat2Vel(error[3:], diff, 1.0)
            if np.abs(error).max() < 1e-4:
                break
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, :7], jacr[:, :7]])
            inv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(6))
            # Use the spare joint to stay near home, which avoids elbow drift.
            null = (np.eye(7) - inv @ jac) @ (ARM_HOME - q)
            q = np.clip(q + np.clip(inv @ error + 0.05 * null, -0.2, 0.2), self.low, self.high)
        return q

# Evaluating a VLA

## What the policy receives

| Key | Content |
|---|---|
| `images.agentview` | 256 x 256 x 3 uint8, fixed camera facing the robot |
| `images.wrist` | 256 x 256 x 3 uint8, camera on the hand |
| `state.eef_pos` | gripper position in metres, robot base frame |
| `state.eef_quat` | gripper orientation, w x y z |
| `state.gripper_width` | metres between the fingers |
| `state.joints` | 7 joint angles in radians |
| `instruction` | empty during the history, then the task |

History frames arrive at 5 Hz through `observe`. After the reveal, `act` is
called at 20 Hz for up to 800 steps (40 s).

## What it returns

Seven numbers in [-1, 1]: translation, rotation vector, gripper. One unit is
2.5 cm of translation or 0.15 rad of rotation per step, in the robot base
frame. Gripper -1 opens and +1 closes. Rescale your model's outputs to these
units. Return `None` to stop early.

## Option 1: in the same Python environment

```python
from aftertouch.policy import Policy

class MyVLA(Policy):
    name = "my-vla"

    def reset(self, seed):
        self.history = []

    def observe(self, obs):
        self.history.append(obs["images"]["agentview"])

    def act(self, obs):
        return self.model.predict(self.history, obs)  # your code
```

```bash
aftertouch run --policy my_module:MyVLA --out runs/my-vla.npz
```

## Option 2: on another machine or environment

Call `aftertouch.remote.serve(MyVLA())` where the model runs, then:

```bash
aftertouch run --url http://127.0.0.1:8000 --name my-vla --out runs/my-vla.npz
```

The server has no authentication. Keep it on localhost or use an SSH tunnel.

## Rules for a comparable result

1. Run the full `test` split: 5 suites, 20 groups each, 400 episodes.
2. Train and tune on the `train` split only. `aftertouch demos` exports
   demonstrations from it and refuses to export test episodes.
3. Use only `observe` and `act` inputs. Set `privileged = True` if the policy
   reads anything else.
4. Report `control` next to the history suites. Below 50% group success on
   `control`, the history scores are not evidence about memory.
5. Say whether the model was fine-tuned on AfterTouch demonstrations, and on
   how many. Zero-shot and fine-tuned results are separate categories.
6. Publish the result bundle so that others can run `aftertouch verify` on it.

A model without any memory should still be run. It sets the floor that a model
with memory has to beat.

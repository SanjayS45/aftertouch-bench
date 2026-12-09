# Limitations

**No VLA has been evaluated yet.** Every published number comes from a scripted
policy. They show that the benchmark is solvable and separates specific
mistakes. They do not show how hard it is for current VLAs.

**Replay proves the outcome, not the method.** `aftertouch verify` proves that
the recorded actions produce the claimed result. It cannot prove that a policy
chose them from images alone, because the simulator and test episodes are
public. For a competitive leaderboard, the organiser should run the policy on
episodes derived from a secret `--salt`.

**Exact replay is tested on one platform.** MuJoCo does not promise identical
results across CPU architectures. The MuJoCo version is pinned, but a bundle
made on one architecture may replay slightly differently on another. Compare
results from the same platform, and report a mismatch as a platform problem
before treating it as a false claim.

**The scene is simple.** There are four items, three pads, one table, one robot
and one instruction template per task type. Good scores here do not imply
robustness to clutter, new objects, new wording or real cameras.

**Contamination is simplified.** Any touch transfers it fully, and the gripper
never carries it. This keeps the answer unambiguous but is not a hygiene model.

**The reveal tidies the scene.** To make a group identical, items are moved by up
to 1 cm, and the arm returns to its home pose, between the history and the repair.

**The history is watched, not performed.** The policy observes a scripted arm.
This gives every policy the same evidence but does not test memory of a
policy's own actions.

**`control` is not a perfect control.** Its instructions are worded differently
from those in the history suites, so a gap between them can reflect language
understanding as well as memory and reasoning.

**Few templates in `chain`.** Exhaustive search found 36 abstract designs for
`chain`. Colours, positions and roles vary, but a policy trained on many
demonstrations could learn the designs. The `train` and `test` splits share them.

# Checked against Terminal-Bench Science

[Terminal-Bench Science](https://github.com/harbor-framework/terminal-bench-science)
(TB-Science) publishes a
[rubric](https://github.com/harbor-framework/terminal-bench-science/blob/321c550a086d02f536988541b9e4fe9d0559f2d0/rubrics/task-proposal.md)
with seven criteria for a good task. It is written for AI agents working in a
terminal, not for robot policies, so AfterTouch is not a TB-Science task. It has
not been submitted to or reviewed by that project. This page is a self-assessment
that uses the rubric as a standard for the benchmark.

Measured values are in [results](../results/README.md).

| Criterion | Status | Evidence |
|---|---|---|
| Verifiable | Met on one platform | Ground truth comes from simulated contacts. Recorded solutions are replayed 100 times each and compared bit for bit. `aftertouch verify` recomputes a claimed score from its actions. |
| Well-specified | Met | The instruction states how contamination spreads and what to do. [PROTOCOL.md](PROTOCOL.md) gives the exact rule, tolerance and time limit. |
| Solvable | Met | An oracle runs every test episode and three fresh episode sets. A second reference uses only the camera image, instruction and robot state. |
| Difficult | **Not shown** | No VLA has been run. Scripted policies with one wrong rule fail, but that does not measure difficulty for a VLA. |
| Scientifically grounded | Partly | Tracing and undoing contamination is a real need in labs and kitchens. This version is a simplified tabletop model of it. |
| In scope | Not applicable | TB-Science covers terminal workflows in the sciences. This is an embodied benchmark. |
| Outcome-verified | Met | Only the final physical state is graded. Any way of reaching it counts. |

## Other practices in its guide

| Practice | Here |
|---|---|
| A reference solution passes | `oracle` and `pixel-reference` |
| Doing nothing fails | `noop` solves some single `restraint` episodes, where nothing should be binned, but no group |
| Shortcuts fail | Seven flawed policies, each with a known mistake |
| The verifier is separate from the solver | `aftertouch verify` needs only the bundle, never the policy |
| Cheating is prevented | Only partly. The simulator and test episodes are public, so replay proves the outcome, not how it was found. A trusted host should run policies with a secret `--salt`. |
| Containerised environment | Not provided. MuJoCo is pinned in `pyproject.toml`. |

## Reproduce it

```bash
python scripts/validate.py
python scripts/report.py
```

## What would close the gaps

1. Evaluate at least one VLA with memory and one without, both fine-tuned on the
   `train` split until they pass `control`.
2. Replay the published bundles on x86 Linux and report any differences.
3. Run a held-out evaluation on a machine the policy's authors do not control.

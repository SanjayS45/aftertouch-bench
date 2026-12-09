# AfterTouch

A MuJoCo benchmark that asks whether a vision-language-action (VLA) policy can
repair the consequences of something that already happened.

A robot arm moves items between coloured pads while the policy watches. Then the
policy is told:

> The white pad was contaminated from the start. Contamination spreads when items
> touch pads or each other. Put every contaminated item in the bin and leave the
> rest where they are.

The final scene looks the same whatever happened before. To succeed, the policy
must remember what touched what, and in which order, then physically bin exactly
the right items.

**Status: v0.1. No VLA has been evaluated yet.** All published scores come from
scripted policies that test the benchmark itself.

[Protocol](docs/PROTOCOL.md) ·
[Evaluate a VLA](docs/EVALUATING_A_VLA.md) ·
[Results](results/README.md) ·
[Limitations](docs/LIMITATIONS.md) ·
[Videos of what passes and fails](https://github.com/SanjayS45/aftertouch-sims)

## Why it is hard to game

Episodes come in groups of four that cross two histories with two instructions.
At the decision point all four look identical.

| | Instruction 1: the white pad | Instruction 2: the black pad |
|---|---|---|
| **History a** | episode a1 | episode a2 |
| **History b** | episode b1 | episode b2 |

A group counts only if all four episodes pass. In the history suites, changing
either the history or the instruction changes the answer. A deterministic policy
that ignores one of them therefore solves no group, and one that guesses
independently solves at most 1 in 16 on average.

## Suites

| Suite | What it tests |
|---|---|
| `control` | Follow a direct instruction. No memory needed. |
| `direct` | Remember which item touched which pad. |
| `restraint` | Leave everything alone when nothing was affected. |
| `order` | Use the order of contacts, not just which contacts happened. |
| `chain` | Follow contamination through several objects. |

The test split has 20 groups per suite, 400 episodes in all. The headline score
is group success averaged over the last four suites. Scores there mean little
unless the policy also passes `control`, so the two are always reported together.

## Validation

9,920 simulated episodes, all from scripted policies (full tables in
[results](results/README.md)):

| Policy | What it gets wrong | Groups solved, history suites | Headline |
|---|---|---|---|
| Oracle (reads the answer) | nothing | 80/80 | 100% |
| Pixel reference (camera, instruction and robot state only) | nothing | 80/80 | 100% |
| One hop | stops following contamination too early | 60/80 | 75% |
| Direct contact only | ignores indirect contamination | 40/80 | 50% |
| Order-blind | ignores the order of contacts | 40/80 | 50% |
| Instruction-blind | guesses which pad was named | 4/80 | 5% |
| Memoryless | guesses what happened | 0/80 | 0% |
| Bin everything, do nothing, random actions | everything | 0/80 | 0% |

Every shortcut fails exactly the suites built to catch it. The policy that
guesses the instruction stays near the 1-in-16 chance limit (2 of 240 groups
over three more seeds). Also checked:

- **Solvable on unseen episodes:** the oracle solved 1,200 of 1,200 on three
  fresh episode sets.
- **Deterministic:** 20 recorded solutions, replayed 100 times each across 24
  processes, gave bit-identical final states and no wrong verdicts.
- **Verifiable:** both published result bundles re-verify by replay with the
  same score.

[How this compares with the Terminal-Bench Science criteria](docs/TERMINAL_BENCH_SCIENCE.md),
including the ones it does not meet.

## Quick start

Needs Python 3.10 or later.

```bash
git clone https://github.com/SanjayS45/aftertouch-bench
cd aftertouch-bench
pip install -e ".[dev]"
aftertouch run --policy oracle --groups 1
aftertouch verify results/pixel-reference.npz
pytest
```

`aftertouch verify` replays all 400 episodes and recomputes the score, so it takes
several minutes. To run your own model, see
[Evaluating a VLA](docs/EVALUATING_A_VLA.md). It works in the same process or over
HTTP.

## Related work

RoboMME ([2603.04639](https://arxiv.org/abs/2603.04639)) and MIKASA-Robo-VLA
([2610.00604](https://arxiv.org/abs/2610.00604)) test memory in robot policies.
LIBERO-PRO ([2510.03827](https://arxiv.org/abs/2510.03827)) tests whether VLAs
memorise instead of generalise. SIMMER
([2606.14574](https://arxiv.org/abs/2606.14574)) tests language-model plans for
failures that stay hidden until later, and CHIRP
([2610.08862](https://arxiv.org/abs/2610.08862)) tests fitting new instructions
into a household task already under way. I did not find a benchmark that asks a policy to
physically repair completed actions after a fact about them is corrected, but the
search was not exhaustive.

## Licence

MIT. The Franka Panda model comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under
Apache 2.0; see its [source note](aftertouch/assets/franka_emika_panda/SOURCE.md).

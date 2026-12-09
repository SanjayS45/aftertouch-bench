# AfterTouch protocol, v0.1

## Question

A robot has finished some work. It is then told that one of the surfaces it
used was contaminated the whole time. Can it work out, from what it saw, which
objects are affected, remove exactly those, and leave the others alone?

## Episode

1. **History.** A scripted Franka Panda moves items between their home spots
   and three coloured pads. The policy receives the camera frames and
   proprioception but does not act. Every policy sees the same history.
2. **Reveal.** The scene is set to its canonical state (every item at its home
   spot, arm at home) and the policy receives an instruction naming the pad
   that was contaminated from the start.
3. **Repair.** The policy controls the arm for a fixed number of steps. The
   budget never depends on the answer.
4. **Grade.** Only the final, settled physical state is graded.

## Contamination rule

- The named pad is contaminated from the first step of the history.
- Whenever an item touches a pad, or an item touches an item, and either one is
  contaminated, both are contaminated from then on.
- The gripper, the table and the bin do not carry contamination.

Ground truth is computed from the contacts MuJoCo reports during the history,
not from the script that generated it.

## Success

An episode succeeds if, after the repair budget and a settling period:

- every contaminated item is in the bin;
- no other item is in the bin; and
- every other item is within 5 cm of where it was at the reveal.

## Groups of four

Episodes come in groups that cross two histories with two instructions:

| | Instruction 1 | Instruction 2 |
|---|---|---|
| **History a** | a1 | a2 |
| **History b** | b1 | b2 |

All four share the same objects and layout, and at the reveal their images and
proprioception are identical. In the history suites, changing the history
changes the correct answer, and so does changing the instruction.

The headline metric is **group success**: the fraction of groups where all four
episodes succeed, averaged over the four history suites. It follows that:

- a deterministic policy that ignores the history acts the same in a1 and b1,
  so it solves at most one of them and no group;
- a deterministic policy that ignores the instruction acts the same in a1 and
  a2, so it also solves no group;
- if such a policy randomises independently in each episode, it solves a
  column (or row) with probability at most p(1 - p) <= 1/4, so a group with
  probability at most 1/16.

Per-episode success is reported too, but it is not the headline, because a
policy can reach 50% on some suites while ignoring the history.

## Suites

| Suite | What separates the two histories | Needs history |
|---|---|---|
| `control` | Nothing that matters; the instruction names the items | No |
| `direct` | Which item touched which pad | Yes |
| `restraint` | Whether anything touched the named pad at all | Yes |
| `order` | The same contacts in a different order, one hop | Yes |
| `chain` | The same contacts in a different order, more than one hop | Yes |

`order` and `chain` histories come from an exhaustive search
(`scripts/find_templates.py`) for designs where following only direct contact
fails and ignoring order fails. In `chain`, stopping after one hop fails too.

`control` measures whether the policy can follow a direct instruction and do
the pick-and-place. A policy that fails `control` has not been shown to fail at
memory or reasoning, so history-suite scores must always be reported next to it.

## Fixed quantities

| Quantity | Value |
|---|---|
| Test split | 5 suites x 20 groups x 4 = 400 episodes |
| Control rate | 20 Hz |
| History frames | 5 Hz |
| Repair budget | 800 steps (40 s) |
| Settling time | 1 s with the last command held |

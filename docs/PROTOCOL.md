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

## History twins

Episodes come in pairs. Twins have the same objects, layout, final state and
instruction, down to identical pixels at the reveal. Only the history differs,
and the sets of contaminated items differ.

A deterministic policy that ignores the history does the same thing in both
twins, so it can solve at most one. The headline metric is **twin success**:
the fraction of pairs where both episodes succeed. For a memoryless policy that
randomises independently, twin success is at most p(1 - p) <= 25% per pair.

## Suites

| Suite | What separates the twins | Needs history |
|---|---|---|
| `control` | The instruction names the items directly; twins name different items | No |
| `direct` | Which item touched the bad pad | Yes |
| `restraint` | Whether anything touched the bad pad at all | Yes |
| `order` | The same contacts in a different order, one hop | Yes |
| `chain` | The same contacts in a different order, two hops | Yes |

`control` measures whether the policy can do the pick-and-place at all. A
policy that fails `control` has not been shown to fail at memory or reasoning,
so history-suite scores must always be reported next to it.

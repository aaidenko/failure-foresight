# Progress log

## 2026-12-02: Milestone 1: first lift, first miss, first plot

**Tried**
- ManiSkill 3 `PickCube-v1` on an M1 Pro, CPU sim, `pd_ee_delta_pos` control (xyz delta + gripper).
- Scripted attempt with *fixed* phase lengths (approach 40, descend 30, close 15, lift 30, hold 40
  steps at 20 Hz), so every attempt starts lifting at step 85. This gives one shared time origin
  for "how early did it warn".
- I override PickCube's random cube pose so each attempt is fully set by its parameters.
- Success: aim at the cube. Miss: aim 6 cm past it along x.
- Checker: alarm when (gripper rise − cube rise) > 1.5 cm for 2 consecutive steps.
  Noise: cube 4 mm, gripper 1 mm.

**Happened**
- Sim runs about 250 control steps/s on CPU, so thousands of attempts are cheap.
- Success lifts the cube 15 cm and holds it. The miss leaves the cube on the table.
- The checker flags the miss 250 ms after lift onset and doesn't alarm on the success.

**Surprised me**
- macOS setup needed two extra pieces: MoltenVK (no native Vulkan) and Pinocchio (`pip install pin`)
  for the end-effector IK.
- **A timestamp bug.** At first the "cube" rose 6 mm *above* the gripper during a good lift.
  I was reading the gripper before each sim step and the cube after it, a one-step skew.
  Fixed by reading all signals after the step. Lesson: check that signals are synchronized
  before trusting any relative measurement.
- Aiming 6 cm off along y (the finger-closing axis) didn't make a clean miss: a fingertip
  clipped the cube and raised it about 9 mm. Using the x offset instead.
- **No slips yet.** Even a near-zero grip command (`close_cmd` up to 0.14) holds the 64 g cube
  at 2× lift speed. Friction is generous.
- A miss is detectable *before* the lift from the finger gap alone (0 cm vs 3.7 cm).
  So misses won't separate the methods. Slips are where the question gets interesting.

**Next**
- Induce slips: raise the cube's mass, lower its friction (physical material), or open the
  gripper slightly mid-hold. Aim for slips that start at varied times after lift onset.
- Then generate a few hundred attempts and split train/test by whole attempt.

# Progress log

## 2026-12-02 (later): Seeing it, and milestone 2: slips

**Tried**
- Ways to watch attempts. SAPIEN's live viewer works on macOS through MoltenVK (about 20 fps).
  Added replay MP4s with plots synced to the video, and a local Streamlit dashboard (`app.py`)
  over a shared run store (`runs/<experiment>/`).
- Added physics knobs to each attempt: cube mass (inertia set to match), contact friction (cube and
  fingers), and optional grip loosening. Swept mass {0.064, 0.25, 0.5, 1 kg} × friction
  {default, 0.3, 0.1, 0.05} × grip {full, weak} × lift speed {0.12, 0.24 m/s}.

**Happened**
- 30 successes, 10 slips and 24 misses. A "miss" here can also mean the cube is gripped but too
  heavy or slippery to rise at all; that's a different cause with the same label.
- Every slip has two stages. The cube creeps 1 cm within 0.15 to 1.2 s, then drops 0.45 to 5.2 s
  after lift onset. The follow-checker alarms during the creep, 0.1 to 3.7 s before the drop.

**Surprised me**
- **Rendering crashed the dashboard** (SIGTRAP). SAPIEN's renderer must live on a process's main
  thread, and Streamlit runs code on worker threads. Every simulation now runs in a subprocess
  (`graspwarn/run_one.py`).
- **State leaked between attempts.** I restored "default" friction materials by looking them up
  under Python `id()`. SAPIEN hands back fresh wrapper objects, so an attempt could inherit the
  previous attempt's low friction. Its outcome depended on run order: a 0.5 kg cube at default
  friction showed as a slip in the first sweep but is really a success. The fix sets defaults
  explicitly, and `tests/test_determinism.py` guards it. Lesson: in a dataset, check that each
  sample depends only on its own parameters.
- **The label depends on how long you watch.** With a 2 s hold, a cube still creeping at the end
  was labelled "success". Lengthened the hold to 6 s. Two successes still creep slowly without falling.

**Decision needed before the comparison**
- Decision deadline: an alarm only counts if it fires before a fixed time after lift onset.
  Later alarms are too late to act on, so they count as neither catches nor false alarms. This also
  settles the slow-creep "successes": they're hard negatives, but only alarms before the deadline count.

**Next**
- Choose the deadline and the false-alarm budget. Generate a few hundred attempts with
  randomized physics. Split train/test by whole attempt. Build methods 2 and 3.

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

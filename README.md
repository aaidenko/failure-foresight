# Failure Foresight

*Which failure detectors see a robot's grasp failing first?*

**Research question.** Can a small learned, action-conditioned world model warn that a robot's
grasp will fail *earlier* than a simple sensor-based checker, at the *same false-alarm rate*?

**Setup.** One simulated Franka Panda arm, one 4 cm cube ([ManiSkill 3 `PickCube-v1`](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/pick_cube.html)),
and a scripted grasp → lift → hold. Outcomes (success / miss / slip) are labelled from the
simulator's exact state. The detectors see only noisy observations.

## Status

| Milestone | Status |
|---|---|
| 1. One success + one miss, height plot, checker decision time | ✅ done |
| 2. Produce slips (cube lifts, then falls) | ⏳ not yet: the default cube doesn't slip even under a weak grip |
| 3. Dataset of many attempts, train/test split by whole attempt | — |
| 4. Compare checker vs. direct failure predictor vs. world model at matched false-alarm rate | — |
| 5. Camera-based cube tracker replaces noisy state | — |
| 6. Vary the lift command; test whether the world model uses the action | — |

## Result so far (milestone 1)

![first lift](figures/01_first_lift.png)

A "does the cube follow the gripper?" checker, with a 1.5 cm lag threshold held for 2 steps
and 4 mm cube-position noise, flags the miss **250 ms after lift onset** and never
alarms on the successful lift. A miss is the easy case: the closed finger gap
(0.0 cm vs 3.7 cm) already reveals it *before* the lift. The real test is slips.

## Reproduce

Tested on an Apple M1 Pro (macOS, CPU only). Python 3.12.

```bash
brew install molten-vk        # macOS only: SAPIEN needs Vulkan; MoltenVK provides it on Metal
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/01_first_lift.py   # ~10 s; writes figures/01_first_lift.png
```

On Linux with a GPU driver, skip the `brew` step.

## See it

```bash
streamlit run app.py                                   # dashboard at http://localhost:8501
python experiments/view_attempt.py success --live      # live 3D viewer (drag to orbit)
python experiments/view_attempt.py miss --open         # replay video synced to the plots
```

The dashboard has two tabs:
- **Recorded experiments**: every attempt any experiment has saved under `runs/`. It shows outcome
  counts, a parameter-vs-outcome scatter for sweeps, and a per-attempt view. That view has interactive
  plots, checker sliders (threshold, persistence, noise seed) and a replay video, rendered on demand.
- **Run the simulator**: set any attempt parameter, run it in ManiSkill, and inspect the result.

## Layout

- `graspwarn/sim.py`: environment, scripted attempt with fixed phase timings, ground-truth labels
- `graspwarn/observe.py`: noise model: what detectors are allowed to see
- `graspwarn/checkers.py`: method 1, the gripper-follow checker
- `graspwarn/store.py`: on-disk format for attempts (`runs/<experiment>/`), shared by experiments and the dashboard
- `graspwarn/render.py`, `graspwarn/run_one.py`: replay videos; one-attempt runner the dashboard calls in a subprocess
- `app.py`: Streamlit dashboard
- `experiments/`: one script per experiment, each writes a figure to `figures/`
- `PROGRESS.md`: lab notebook: what was tried, what happened, what's next
- `runs/`, `data/` (git-ignored): raw recordings and videos, regenerable from the scripts

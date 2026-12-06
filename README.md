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
| 2. Produce slips (cube lifts, then falls) | ✅ done: 10 slips in a 64-attempt physics sweep |
| 3. Randomized hidden-factor dataset (1,000 attempts, 70/30 split by attempt) | ✅ 36% failures, 61% of them slips (failure rate inflated for statistical power) |
| 4. Compare checker vs. direct failure predictor vs. world model at matched false-alarm rate | rules fixed: 300 ms deadline, 5% false-alarm budget (1% secondary); baseline = gap + follow checker; methods 2 and 3 trained; training-CV comparison done (method 2 84% of slips, method 4 69%, world model 56–63%, checker 56%); test set not yet used |
| 5. Camera-based cube tracker replaces noisy state | — |
| 6. Vary the lift command; test whether the world model uses the action | — |
| 7. Closed loop: act on the alarm (stop, set down, re-grasp) and count failures turned into successes vs. time lost to false alarms; tests whether the 300 ms deadline leaves enough time | planned |
| 8. Method 4, physics-informed: estimate effective mass (arm sag), grasp off-centring (finger asymmetry) and friction capacity from proprioception, alarm on a low friction safety factor; compare with method 2 on catches, data efficiency (learning curves), the ~5% failure test sets, and hidden-factor counterfactuals | built; training CV + learning curves done; torque ablation, ~5% sets and counterfactuals later |

## Result so far (milestone 1)

![first lift](figures/01_first_lift.png)

A "does the cube follow the gripper?" checker, with a 1.5 cm lag threshold held for 2 steps
and 4 mm cube-position noise, flags the miss **250 ms after lift onset** and never
alarms on the successful lift. A miss is the easy case: the closed finger gap
(0.0 cm vs 3.7 cm) already reveals it *before* the lift. The real test is slips.

## Result so far (milestone 2: slips)

![slips](figures/02_slips.png)

Sweeping cube mass × friction × grip strength × lift speed (64 attempts, `experiments/02_slip_search.py`)
gives 30 successes, 10 slips and 24 misses. **Every slip creeps before it falls.** The cube slides 1 cm down
the fingers within 0.15 to 1.2 s of lift onset, then drops 0.45 to 5.2 s after onset. The follow-checker fires
during the creep, 0.1 to 3.7 s before the drop. So the bar a learned model has to clear is
*predicting the creep* before it is large enough for the checker to see. Two "successes" creep slowly and never
fall within the 6 s hold, and one success draws a pure-noise false alarm.

## Reproduce

Tested on an Apple M1 Pro (macOS, CPU only). Python 3.12.

```bash
brew install molten-vk        # macOS only: SAPIEN needs Vulkan; MoltenVK provides it on Metal
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/01_first_lift.py   # ~10 s; writes figures/01_first_lift.png
python experiments/02_slip_search.py  # ~40 s; 64 attempts -> runs/02_slip_search/
python experiments/02b_plot_slips.py  # writes figures/02_slips.png
python tests/test_determinism.py      # an attempt must not depend on the attempt before it
```

On Linux with a GPU driver, skip the `brew` step.

## See it

```bash
streamlit run app.py                                   # dashboard at http://localhost:8501
python experiments/view_attempt.py success --live      # live 3D viewer (drag to orbit)
python experiments/view_attempt.py slip --open         # replay video synced to the plots (success/miss/slip)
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

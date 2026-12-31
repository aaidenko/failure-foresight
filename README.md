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
| 4. Compare checker vs. direct failure predictor vs. world model at matched false-alarm rate | ✅ test set run once (2026-12-06): see Main result |
| 5. Camera-based cube tracker replaces noisy state | — |
| 6. Vary the lift command; test whether the world model uses the action | — |
| 7. Closed loop: act on the alarm (stop, set down, re-grasp) and count failures turned into successes vs. time lost to false alarms; tests whether the 300 ms deadline leaves enough time | planned |
| 8. Method 4, physics-informed: estimate effective mass (arm sag), grasp off-centring (finger asymmetry) and friction capacity from proprioception, alarm on a low friction safety factor; compare with method 2 on catches, data efficiency (learning curves), the ~5% failure test sets, and hidden-factor counterfactuals | ✅ on main test set; torque ablation, ~5% sets and counterfactuals later |
| 9. Fresh held-out test set for everything built after the first test run: 1,000 attempts, one shared set, sealed until decisions 13–15 are frozen | ✅ generated and sealed (decision 12); opened once for the final run (decision 17), now used up |
| 10. Generative world model (small DreamZero-style): sample many futures of cube position, finger gap and arm sag given the plan; alarm on the average drop | ✅ on training data (decision 13): 62% of slips at 500 ms (3 seeds), below the 2-future and latent models. Final-run pick: 500 ms |
| 11. Richer forecasts for the current world model: also forecast arm sag and finger gap; two-outcome (holds / falls) mixture instead of one bell curve | ✅ on training data (decision 14): 63% of slips, no better than the old world model's best; training only on the decision window lifts 2 futures to ~66% over 3 seeds. Final-run picks: 2 futures (window-only, 1 s) and 1 future (all steps, 500 ms) |
| 12. Latent world model (small RoboJEPA-style): predict the future embedding of the last 500 ms instead of positions; alarm on distance from successful grasps, no failure labels (it does learn from failures' motion) | ✅ on training data (decision 15): 70% of slips at 250 ms (3 seeds), level with method 4, below method 2. Final-run pick: 250 ms |
| 13. World model for "what if I act differently?": choose the recovery (lift slower, set down, re-grasp) by imagining each option; joins milestones 6 and 7 | ✅ on development data (decision 16): with 20,000 attempts method 2 scores 0.860, world model 0.848, simple rule 0.755, always continue 0.667. Method 2 also leads with 1,000-6,000 attempts. The world model predicts an option it never tried more accurately (error 0.114 vs 0.155), but its choices there are no better |
| 14. When is a world model worth it? Few labelled failures, the rest mistakenly counted as successes | ✅ on training data (decision 18): not here. Hidden failures cripple the latent model (13% of slips at 20 labels, method 2 27%, checker 56%) |
| 15. The same with the other failures removed, so failures are simply rare | ✅ on training data (decision 18): the latent model beats method 2 with 5-10 failures (52-60% vs 20-38% of slips), is about level at 20 and behind from 50. With 5-20 it is not clearly better than the checker (56%) |

## Main result (final run on 1,000 fresh attempts)

![final results](figures/17_final_results.png)

The set was simulated and sealed before the newer models were built, and opened once, after every method, threshold
and comparison was committed (`results/17_final_frozen.json`). 614 successes, 133 misses, 211 slips.

**Answer to the research question: yes, for one design.** A small latent world model, which forecasts a learned summary
of the sensors and alarms when it strays from healthy grasps, catches **73%** of slips against the checker's **55%**, at
similar false-alarm rates (45 vs 6 slips only one of them caught, p = 4e-8). World models that forecast positions do
little or no better than the checker, except one with two possible futures (64%).

**A direct failure predictor is still slightly ahead: 79%** (21 vs 9, p = 0.043). That gap is fragile. It also raised more false
alarms (6.5% vs 4.9%), and with both at exactly 5% it is 77% vs 73%, no longer significant. The predictor learns from
labelled failures; the latent model uses only examples of success.

Caveats: one simulated arm and cube; about a third of attempts fail, far more than in real use; almost no variation in the
arm's plan; the tracked cube is the true position plus 4 mm noise, not a real camera tracker.

## First test (300 attempts, before the newer world models)

![test catch vs time](figures/10_test_catch_vs_time.png)

300 held-out attempts (176 successes, 43 misses, 70 slips). Every threshold was set on training data to
interrupt 5% of successes, and committed before the test run (`results/final_frozen.json`).

| Method | False alarms (test) | Misses caught | Slips caught by 300 ms [95% CI] | Median alarm (slips) |
|---|---|---|---|---|
| 1. Checker: gap rule + "cube follows gripper" | 5.7% | 98% | 61% [50–72%] | +250 ms |
| 2. Direct failure predictor, 500 ms window MLP | 5.7% | 100% | **84% [74–91%]** | **+150 ms** |
| 2. Direct failure predictor, GRU (whole history) | 5.7% | 100% | 73% [61–82%] | +200 ms |
| 3. World model, 250 ms forecast | 2.8% | 93% | 63% [51–73%] | +150 ms |
| 3. World model, 500 ms forecast | 7.4% | 93% | 61% [50–72%] | +150 ms |
| 3. World model, 1 s forecast | 5.1% | 95% | 61% [50–72%] | +150 ms |
| 4. Physics-informed checker (gap + micro-slip + arm-sag mass) | 5.7% | 98% | 74% [63–83%] | +200 ms |

**Answer at the time: no, not on this data.** The small action-conditioned world model
catches no more slips than the simple checker at the same false-alarm rate (paired: 7 vs 6 slips only one
of them caught, p = 1). Its alarms are about 100 ms earlier among the slips it does catch. A direct failure
predictor of the same size and inputs does much better (17 vs 1, p = 0.0001), and so does a physics-informed
checker that reads the cube's weight from the arm's sag (9 vs 0, p = 0.004). Both stay significant after a
Holm correction for the 11 paired tests. Method 4 vs method 2 is not significant (3 vs 10, p = 0.09).
Why the world model falls short: its forecasts of the noisy tracked cube mostly follow the average path, so
it reacts once the cube's motion changes. The cues that predict a slip early (a heavy cube's sag, the grip's
fine state) don't change where the cube is about to be. At 1% false alarms the ranking holds (window MLP 67%,
method 4 60%, checker 57%, world models 44–51%).

Caveats: one simulated arm and cube; failure rate inflated to 36% for statistical power; 70 test slips, so
intervals are wide; the tracked cube position is the true position plus 4 mm noise, not a real camera tracker yet.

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
python experiments/05_dataset.py      # ~11 min; main dataset, 1,000 attempts -> runs/05_main/
python experiments/06_strong_checker.py
python experiments/07_failure_predictor.py    # method 2, ~7 min
python experiments/08_world_model.py 5; python experiments/08_world_model.py 10; python experiments/08_world_model.py 20
python experiments/08b_compare_train.py
python experiments/09_physics_checker.py      # method 4 + learning curves
python experiments/10_final_test.py freeze && python experiments/10_final_test.py run
python experiments/12_fresh_test.py   # ~11 min; sealed fresh test set -> runs/12_fresh_test/ (don't open it)
for v in one two onenll; do for h in 5 10 20; do python experiments/14_rich_world_model.py $v $h; done; done   # ~15 min
python experiments/14b_compare_rich.py
for v in one two onenll; do for h in 5 10 20; do WINDOW_ONLY=1 python experiments/14_rich_world_model.py $v $h; done; done
mkdir -p runs/models_seed7 runs/models_seed11   # seed check
for s in 7 11; do for h in 5 20; do for w in 0 1; do WINDOW_ONLY=$w SEED_OFFSET=$s SAVE_DIR=runs/models_seed$s python experiments/14_rich_world_model.py two $h; done; done; done
python experiments/14c_window_only.py
for h in 5 10 20; do for s in 0 7 11; do python experiments/15_latent_world_model.py $h $s; done; done   # ~10 min
python experiments/15b_compare_latent.py
for h in 5 10 20; do for s in 0 7 11; do python experiments/13_generative_world_model.py $h $s; done; done   # ~30 min
python experiments/13b_compare_generative.py
python experiments/17_final_run.py rehearse   # checks the pipeline on used data
GRASPWARN_UNSEAL=12_fresh_test python experiments/17_final_run.py run   # refuses if results already exist
GRASPWARN_UNSEAL=12_fresh_test python experiments/17b_report.py
python experiments/18_few_labels.py check && python experiments/18_few_labels.py latent
for n in 5 10 20 50 100 all; do python experiments/18_few_labels.py method2 $n; done   # ~5 min
python experiments/18b_compare_few_labels.py
for n in 5 10 20 50 100; do python experiments/18_few_labels.py removed $n; python experiments/18_few_labels.py removed20 $n; done
for s in 0 7 11; do FEW=0:0 python experiments/15_latent_world_model.py 5 $s; done
for n in 5 10 20 50 100; do p=0; for s in 0 7 11 0 7; do FEW=$n:$p python experiments/15_latent_world_model.py 5 $s; p=$((p+1)); done; done   # ~40 min one at a time
python experiments/18c_compare_removed.py
python experiments/16_recovery_data.py dev && python experiments/16_recovery_data.py train   # ~1 h, 5 processes
python experiments/16_recovery_data.py dev2   # 1,000 fresh development attempts, ~12 min
python experiments/16b_describe_recovery.py
python experiments/16c_recovery_models.py prepare
for s in 500 1000 2000 all unseen; do for r in 0 1 2; do for k in world direct; do python experiments/16c_recovery_models.py fit $k $s $r; done; done; done   # ~20 min with 5 at a time
for s in all unseen; do for r in 0 1 2; do for k in world direct; do STEPS=12000 python experiments/16c_recovery_models.py fit $k $s $r; done; done; done
python experiments/16d_compare_recovery.py
for s in 20000 unseen20000; do for r in 0 1 2; do for k in world direct; do python experiments/16c_recovery_models.py fit $k $s $r; done; done; done   # ~35 min with 5 at a time
python experiments/16e_more_data.py
python -m pytest -q                   # information rules, labels, evaluation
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
- `graspwarn/checkers.py`: legacy follow checker (experiments 01–02)
- `graspwarn/labels.py`, `graspwarn/evaluate.py`: outcome labels; deadline, false-alarm budget and scoring
- `graspwarn/detectors.py`: detector interface and method 1 (gap + follow checker)
- `graspwarn/methods/`: shared features, method 2 (`predictor.py`), method 3 (`world_model.py`), method 4 (`physics.py`)
- `results/`: frozen thresholds and the test-set results
- `graspwarn/store.py`: on-disk format for attempts (`runs/<experiment>/`), shared by experiments and the dashboard
- `graspwarn/render.py`, `graspwarn/run_one.py`: replay videos; one-attempt runner the dashboard calls in a subprocess
- `app.py`: Streamlit dashboard
- `experiments/`: one script per experiment, each writes a figure to `figures/`
- `PROGRESS.md`: lab notebook: what was tried, what happened, what's next
- `runs/`, `data/` (git-ignored): raw recordings and videos, regenerable from the scripts

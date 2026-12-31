# Progress log

## 2026-12-04: Slip tuning (infrastructure), and how we work now

**Working split, changed today:** I make the design and research decisions. Claude builds, tunes
the simulator and explains the maths. Predictions stay, as one qualitative sentence.

**Tuning** (`experiments/04_tune_slips.py`; 60-attempt batches with their own seeds, never in the main dataset)
- Slipperier fingers (0.3, 0.2) or cubes up to 1 kg barely mattered: at most 1 slip in 60. At
  full close (~28 N per finger) the simulator holds far more than the textbook friction estimate
  suggests.
- **Grip force is the lever.** Changed the nominal grasp from full close (−1) to a gentle
  **−0.05 (~5 N per finger)**. It's still the same for every attempt, so outcomes still emerge from
  the hidden factors. Other ranges unchanged.
- **Label issue found.** With a gentle grip, some cubes are in the hand when the lift begins
  (finger gap ~4 cm) but slide out before rising 1 cm. v0 calls these "misses". Physically they're
  immediate slips. This is decision 1 (what counts as a failure).
- Fresh 100-attempt confirmation (seed 777): **35% failures**. Slip share is 51% if immediate
  slips count as slips, 29% under v0. Of v0's slips, 9 swung out and 1 slid down. That's
  consistent with my swing-mode prediction, but on tuning data, so it isn't the formal test.
- Pilot 1 (`03_pilot`) used full close, so it describes the old nominal plan.

**Decision 1: what counts as a failure** (`graspwarn/labels.py`, written by Claude from my decisions)
- **Miss vs slip is grasp-based.** Miss = both fingers not in contact (simulator contact flag)
  when the lift began. Slip = in contact then, but not held at the end. Immediate slips count as
  slips: they're the hardest to warn about, and calling them misses would bias the comparison
  toward methods that need time.
- **Horizon and creep.** Held = at the end of the 6 s hold, the cube is at least 5 cm up and within
  3 cm of the gripper. Held but crept more than 1.5 cm = **unstable**, left out of both catch and
  false-alarm counts. I picked this over "creep = failure" because that would make the label
  partly what the simple checker measures (circular).
- Edge case accepted: a corner pinch (contact at lift onset, lost within a step) counts as a slip.
- C11 batch relabelled: 62 success, 12 miss, 23 slip (10 rose then fell, 9 immediate, 4 corner
  pinch), 3 unstable. That's **36% failures among scorable attempts, with slips 66% of them.**
  Pilot 1 relabelled: 82 / 17 / 1 / 0 (v0's 18 misses included one immediate slip).
- Consequence for decision 2: more than half the slips fail at or right after lift onset, so
  any warning has very little time.

**Decision 2: what "early" means** (`graspwarn/evaluate.py`, `tests/test_evaluate.py`)
- Timing data (C11 batch, 23 slips): 17 have dropped 1 cm in the fingers within ~250 ms of lift
  onset and fall 5 cm by ~300–800 ms, with the gripper only ~2 cm up. 6 creep slowly
  (1 cm at 0.3–1.9 s); the slowest four fall at 2.6–7 s. Lifts take 0.6–2.4 s. (These timings
  follow the old convention, so they're 50 ms early; see the correction below.)
- **Deadline: a fixed 300 ms after lift onset.** The cube is still low enough to stop and set
  down, and most fast slips are only just showing, so beating the deadline means anticipating.
  It's the same for every attempt and every method. Alarms after it count as neither catches
  nor false alarms.
- **Alarms allowed from the start of closing.** A pre-lift warning (time to re-grasp) is the most
  useful kind of foresight; the simple checker can't fire there by construction, and that's part
  of the question. Pre-lift alarms on successes count as false alarms.
- Every method's threshold is set on *training* successes to hit the target false-alarm rate,
  then applied unchanged to the test set. Results will include catch rate vs. time, so the
  conclusion doesn't hinge on 300 ms.
**Decision 3: false-alarm budget** (`graspwarn/evaluate.py`: `PRIMARY_FAR`, `SECONDARY_FARS`)
- All methods are tuned to the same false-alarm rate so catch rates are comparable (any detector
  can catch everything if it alarms on everything). Attempts always run to the end; alarms are
  recorded, not acted on.
- **Primary budget: 5%** (1 in 20 training successes would be interrupted). Used for tuning and
  for the main conclusion. With 442 training successes the threshold rests on ~22 of them (stable),
  and the 176 test successes (~9 expected false alarms) can check that it holds (~2–8%).
- **1% as a secondary point** on the trade-off curve only. It's closer to what a real robot
  tolerates, but its threshold rests on ~4 successes and its test rate can't be verified here, so
  it's flagged low-confidence. Lower budgets get tested properly on the later ~5%-failure test sets,
  where false alarms would otherwise be as common as real failures.
**Decision 4: what detectors see** (`GapFollowChecker` in `graspwarn/detectors.py`, `experiments/06_strong_checker.py`)
- Every method gets every real-robot signal, including the finger gap.
- Training-set check: the noisy finger gap just before the lift is ~2.8 cm for misses vs ~4.0 cm
  for successes and slips. A single "gap too small" rule at 5% false alarms catches 96% of misses
  and 17% of slips, all before the lift. Without it, learned methods would "win" on misses trivially.
- So **the simple checker gets the gap rule too**: alarm if the fingers close narrower than the
  4 cm cube (a size the robot knows) OR the cube doesn't follow the gripper, each held 2 steps.
- **Combining the two rules: equal split.** Each rule is scaled so that alone it would interrupt
  2.5% of training successes (fit: gap 0.17 cm, follow 1.18 cm), then one 5% threshold is set on
  the combined score. Alternatives (training only): a shared cm threshold let 9% of misses
  through; a split tuned on training failures gained ~1 point on slips (noise) and would make the
  baseline partly learned.
- Training numbers at 5%: follow-only catches 82% of misses (+250 ms) and 53% of slips (+250 ms).
  Gap + follow catches **100% of misses (median −500 ms, before lift)** and **53% of slips (+250 ms)**.
  Misses are now solved by the baseline, so **slips are where the methods will be told apart.**
**Decision 5: method 2, the direct failure predictor** (`graspwarn/methods/`, `experiments/07_failure_predictor.py`)
- **Methods 2 and 3 share everything except the training target**: same per-step features
  (`methods/features.py`), same model size, same training data, same threshold rule. Any gap
  between them is then down to forecasting the cube's motion versus learning the label.
- Two encoders compared: **B** a window MLP over the last 500 ms (~14k params) and **C** a GRU
  over the whole history (~10k params). Target **A**: every window step gets the final outcome.
- Training: 5-fold CV by attempt inside the training split, with 3 noise draws per attempt; epochs
  picked from the mean held-out loss curve. The 5% threshold is set on out-of-fold (OOF) scores of
  training successes, since in-sample scores are overconfident. The test split is untouched.
- **Bug found on the way:** input scaling has to come from the rows the score is judged on. Stats
  over every row squashed the cube-lag signal (cube height varies far more before the grasp), and
  a near-zero std on the gripper command blew up look-back rows. Fix: window-row stats, std floor
  1e-3, clip to ±5. The first, accidental run looked good for the wrong reason (it silenced early
  steps), the second looked bad for the wrong reason; only the third is trustworthy.
- **Training OOF results at 5% false alarms** (the checker gets 100% of misses at −500 ms and 53% of slips at +250 ms):
  window MLP catches **78% of slips (+150 ms)**, rerun with another seed **82%**; GRU **73%** / **72%**.
  Both catch all misses. Paired: the MLP catches ~40 slips the checker misses; the checker catches
  1–2 that the MLP misses. The full-history GRU doesn't beat the 500 ms window (it overfits sooner).
- **Ablation (MLP without command features): 67% of slips.** About 11 points of the gain come
  from the commands. They are "target − measured gripper position", and the measurement is the
  robot's exact encoder reading, so they carry a noise-free gripper position (and its sag under a
  heavy cube), while the observed `tcp` has 1 mm noise. That's allowed by the rules but makes the
  noise model inconsistent: open question for the next decision.
**Decision 6: encoder-precise gripper position for everyone** (`NoiseModel.tcp_std` 1 mm → 0.1 mm)
- Removes the precision mismatch: the commands no longer carry a cleaner gripper position than the
  observed `tcp`. Only the observation noise was re-drawn; the simulations are unchanged.
  (Experiments 01–02 used 1 mm, so rerunning them now gives slightly different numbers.)
- Checker refit (follow scale 1.13 cm): 100% of misses (−500 ms), **56% of slips (+250 ms)**, up from 53%.
- Method 2, training OOF at 5%: window MLP **84% of slips (+150 ms)**, seed rerun **84%**; GRU **74%** / **74%**.
  Paired vs the checker: the MLP catches ~42 slips it misses, the checker catches 0–1 the MLP misses.
  At 1%: MLP 58–67%, checker 49%.
- Ablation without command features is still **65%**. The information is now the same (the
  command is target − gripper position, and both parts are known), so the remaining ~19 points
  are learnability: the command hands the model the arm's tracking error (its sag under the
  cube's load) ready-made. That's a legitimate computed signal, so the commands stay in.
**Decision 7: method 3, the world model** (`graspwarn/methods/world_model.py`, `experiments/08_world_model.py`)
- Same inputs and size as method 2's window MLP, plus the robot's **planned** motion for the next
  H steps (planned gripper height relative to now, planned grip). It doesn't get the recorded future
  commands, which depend on future gripper positions and would leak. A test checks that the
  planned motion matches what the script actually targeted.
- Forecasts the **noisy tracked** cube position relative to the gripper at t..t+H (choice 1A). It
  never sees outcome labels.
- **Score: the largest predicted drop** of the cube relative to the gripper within the forecast
  (choice 3A), relative to the model's own estimate of the current position.
- **Horizons compared: 250 ms, 500 ms and 1 s** (choice 2). Same folds, noise draws and threshold rule
  as method 2. It trains on every step from close start to 3.75 s, since forecasting has targets everywhere.
- **Prediction (written before running):** the world model beats the checker but falls short of
  method 2. Its targets carry 4 mm of noise, and a drop score can't use the subtler cues (grip
  asymmetry, arm sag) unless they change the forecast. Longer horizons fire earlier but catch fewer
  at 5% false alarms.

**Method 3 results (training out-of-fold, 5% false alarms;** `experiments/08b_compare_train.py`, `figures/08_train_catch_vs_time.png`**)**

| Method | Misses caught | Slips @5% (median alarm) | Slips @1% |
|---|---|---|---|
| Checker (gap + follow) | 100% (−500 ms) | 56% (+250 ms) | 49% |
| Method 2: failure predictor | 100% (−700 ms) | **84%** (+150 ms) | 67% |
| Method 3: world model, 250 ms | 92% (0 ms) | 63% (+150 ms) | 43% |
| Method 3: world model, 500 ms | 88% (−100 ms) | 56% (+150 ms) | 43% |
| Method 3: world model, 1 s | 97% (−400 ms) | 59% (+150 ms) | 39% |

- **The prediction was half right.** The world model does fall well short of method 2, but it
  only ties the checker rather than beating it: 56–63% of slips vs 56% (±8 points with 144 slips).
  It fires slightly earlier, though. Head to head, the 250 ms model catches 16 slips the checker
  misses, and the checker catches 5 the model misses.
- **Horizons barely matter for slips.** The 1 s model is the only one that warns before the lift
  (~23% of slips alarmed by lift onset vs ~15% for the checker), and it catches the most misses
  (97%). It also does worst at 1%: longer forecasts are noisier.
- **It misses some misses** (3–12%) that the checker's simple gap rule catches, because its drop
  score only fires when it predicts motion, not on a too-narrow grip.
- Forecast losses sit close to the noise floor of the 4 mm tracked targets (held-out normalized MSE
  0.22–0.28). The world model mostly forecasts the average path, so it only "sees" a slip once
  the cube's motion starts to change, much like the checker.
- Interpretation so far: on this data, a forecast-the-physics model is not better at foresight
  than learning the outcome directly. Method 2 uses cues (grip asymmetry, arm tracking error)
  that predict *whether* a slip will happen long before they change *where* the cube is next.

**Decision 8: world model score option B** (`ProbWorldModel` in `graspwarn/methods/world_model.py`)
- The forecaster also predicts its own uncertainty: a mean and a variance per future step, trained with
  a Gaussian likelihood loss. Same network size otherwise, with the same folds and noise draws as option A.
- Score = the highest probability, over the forecast, that the cube's **true** drop relative to the
  gripper exceeds **1 cm** (pre-stated; 0.5 and 2 cm reported only as a sensitivity check).
  The targets are noisy tracked positions, so the predicted spread includes the tracker's own 4 mm
  noise. That noise is a known sensor spec, so it's subtracted before computing the probability.
- **Prediction (before running):** B gains a few points of slips over A, mostly by not raising
  alarms on uncertain moments like lift onset, but stays far behind method 2.

**Decision 9: world model versions in the final comparison** (2026-12-06)
- **All three option A horizons go in: 250 ms, 500 ms and 1 s.** Option B is dropped: it did worse
  than A at every horizon on training data, and it stays in the log as a negative result.
- Cost: more methods compared on the same 70 test slips raises the chance that one looks better
  just by luck. So the test-set report will show all horizons side by side, with intervals, rather
  than picking the best one after the fact.

**Planned: method 4, physics-informed (milestone 8).** Tests whether built-in physics structure
beats pure learning here.
- **Idea:** estimate the hidden physics from proprioception, then check the friction limit directly.
  Effective cube mass comes from the arm's tracking error (sag) over the first lift steps. Grasp
  off-centring comes from finger asymmetry and the tracked cube's offset from the gripper, which
  sets the torque. The grip's friction capacity comes from the grip command and finger gap.
  Score = 1 / estimated safety factor (capacity ÷ required force, including torque); one threshold
  set at the same 5% false-alarm budget.
- **Informed by methods 2–3:** method 2's edge came from exactly these cues (grip asymmetry, arm
  tracking error), which predict *whether* a slip will happen before the cube moves. The world
  model forecasts the average path, so it only reacts once motion changes. Method 4 makes those
  cues explicit physical quantities, so it should anticipate like method 2 rather than react
  like the world model, if the physics estimate is good enough.
- **Known weak spot:** cube–finger friction isn't directly observable before the lift. Method 4
  either uses the nominal friction range (a prior) or updates it from early micro-slip in the first
  lift steps. Misses are handled by the same gap rule as the checker (the physics check alone
  says nothing about a grip that closed on air).
- **Fitted parameters:** a handful (sag-to-mass gain, friction prior, threshold), fit on training
  data only. Same information rules as every detector (no true mass, friction or COM).
- **Questions:** does it match method 2 with far fewer fitted parameters; does it need less
  training data (learning curves at 50/100/200/all training attempts, vs method 2); does it hold
  up better on the realistic ~5% failure test sets; and does it respond correctly when only a
  hidden factor changes (replaying an attempt with a different mass or friction)?

**Decision 10: method 4 design** (`graspwarn/methods/physics.py`, 2026-12-06)
- First, a check on training data of which hidden factors drive slips (a logistic fit on the true
  factors, standardized): **mass 3.0**, friction −0.5, COM offset 0.1, lift speed 0.0. Slip rate
  climbs from 1% (50–80 g) to 78% (270–500 g). Arm sag (planned minus measured height, after removing
  the speed-dependent controller lag) tracks mass weakly before the lift (r ≈ 0.17, the cube is on
  the table) and well by 250–300 ms in (r ≈ 0.75). Finger asymmetry carries no signal (r ≈ 0).
- **1A, no ground-truth calibration.** Grip force and finger material are fixed, so the safety
  factor falls exactly as estimated mass rises, and the 5% threshold absorbs the sag-to-kg gain.
  The controller-lag model is a per-step quadratic in lift speed, fit without labels or masses.
- **2B, friction prior + micro-slip update.** The micro-slip rule (cube falling behind the
  gripper) is the evidence that friction is lower than assumed. Alarm if the gap, micro-slip or
  mass rule fires, each scaled to 1/3 of the 5% budget on training successes.
- **3B, torque term dropped for now, kept as a planned later ablation.** It barely drives slips
  in this dataset (weight 0.1).
- Fit out-of-fold on the same 5 folds as methods 2–3, plus learning curves (50 / 100 / 200 /
  all training attempts) against method 2.
- **Prediction (before running):** method 4 lands between the checker and method 2 (roughly
  70% of slips). Mass is readable by ~250 ms, but the pre-lift slip catches (~30% for method 2)
  are out of its reach. It needs far less data than method 2 to get there.

## 2026-12-06: Test set, run once

Frozen setup from decision 11; full output in `results/test_results.txt`, figure `figures/10_test_catch_vs_time.png`.

| Method | False alarms | Misses | Slips [95% CI] | Median alarm | Slips @1% |
|---|---|---|---|---|---|
| Checker | 5.7% | 98% | 61% [50–72] | +250 ms | 57% |
| Method 2, window MLP | 5.7% | 100% | **84% [74–91]** | +150 ms | 67% |
| Method 2, GRU | 5.7% | 100% | 73% [61–82] | +200 ms | 53% |
| Method 3, 250 ms | 2.8% | 93% | 63% [51–73] | +150 ms | 51% |
| Method 3, 500 ms | 7.4% | 93% | 61% [50–72] | +150 ms | 49% |
| Method 3, 1 s | 5.1% | 95% | 61% [50–72] | +150 ms | 44% |
| Method 4, physics-informed | 5.7% | 98% | 74% [63–83] | +200 ms | 60% |

- **Test matches training closely** (training out-of-fold: 56 / 84 / 74 / 56–63 / 69%). Nothing was
  overfit to the training split, and the measured false-alarm rates land near the 5% target (2.8–7.4%).
- **Paired on test slips** (only-A / only-B, exact McNemar): window MLP vs checker 17/1 (p = 0.0001);
  method 4 vs checker 9/0 (p = 0.004); every world model vs checker ~6/6 (p = 1); world models vs
  window MLP 0/15–16 (p < 0.0001); GRU vs window MLP 0/8 (p = 0.008); method 4 vs window MLP 3/10
  (p = 0.09). With a Holm correction over the 11 tests, the MLP and method 4 wins over the checker and
  the MLP's wins over the world models and GRU hold. GRU vs checker (p = 0.039 raw) does not.
- **Research question:** the world model does not warn earlier than the checker at matched false
  alarms in a way that catches more slips. Its alarms come ~100 ms earlier among the slips it does
  catch, but by the deadline it has the same catch rate. Learning the outcome directly does much better.
- **Surprises:** the checker missed one test miss (98%), its first ever. At 1% the world models lose
  a third of the misses (60–72%), because their thresholds rise above what a closed-on-air grip produces.
- **Next:** the planned follow-ups (camera tracker, varying the lift command, closed-loop recovery,
  ~5% failure test sets, method 4 torque ablation and counterfactuals) now run against this frozen result.

## 2026-12-06 (later): Making the world model better: decision queue

**Diagnosis from the test run.** (1) It forecasts one average future, but grasps branch (they hold or
they slip), so the average looks safe. (2) Most of what it predicts is the tracker's unpredictable
4 mm noise. (3) It forecasts cube position, while the early cues (arm sag, grip state) live in
proprioception. (4) The plan barely varies (only lift speed), so action conditioning is mostly unused.

**Inspirations, at laptop scale:** [DreamZero](https://dreamzero0.github.io/) (NVIDIA; a 14B video
diffusion "world action model" that jointly generates future video and actions) and
[RoboJEPA](https://robojepa.github.io/) (action-conditioned latent world models that predict future
embeddings from a frozen V-JEPA 2.1 encoder instead of pixels). Ours stay on proprioception and
tracked positions; image-based versions wait for the camera tracker.

**Decisions to make, in order:**
- **Decision 12: fresh test set.** The first test set has now been used, so anything built after it
  needs new held-out attempts. To decide: how many attempts, whether it's one shared set for all new
  methods, and when it gets run.
- **Decision 13: generative world model** (fixes 1 and 3). To decide: the model family (flow
  matching, diffusion, or a simpler mixture-density network), what it generates (cube position,
  finger gap, arm sag), the number of samples, and the score ("fraction of sampled futures where
  the cube drops more than X").
- **Decision 14: richer forecasts for the current model** (fixes 3, partly 1). To decide: which extra
  channels to forecast, the number of mixture outcomes, and how the extra channels enter the score.
- **Decision 15: latent world model** (fixes 2). To decide: the encoder (trained jointly, or frozen
  from method 2), how to stop the latent collapsing (EMA target encoder or a variance penalty), and
  the label-free score (distance from where healthy grasps go, or something else).
- **Decision 16: "what if I act differently?"** (uses 4; joins milestones 6 and 7). To decide: which
  recovery actions to imagine, how the dataset varies the plan so the model can learn them, and the
  success measure (failures turned into successes vs time lost).
- Same rules for all: same information rules and causality tests; training-split cross-validation
  only until the fresh test set; one prediction sentence before each run.

**Decision 11: freeze everything, then one test run** (`experiments/10_final_test.py`, `results/final_frozen.json`)
- Frozen methods: checker; method 2 window MLP and GRU; method 3 world model (option A) at 250 ms,
  500 ms and 1 s; method 4. Learned methods are the mean of their 5 fold models, with thresholds
  from out-of-fold training scores. Rule methods are fit on all training attempts.
- Thresholds (5% / 1%) and the test noise seed (20261207) were committed **before** any test
  attempt was scored. No method, threshold or choice changes after the test run; anything learned
  from it goes to later experiments.
- The test set has 176 successes, 43 misses and 70 slips (11 unstable excluded). Report: measured
  false-alarm rate, catch rates with 95% intervals, median alarm time, and paired comparisons
  (exact McNemar test on the slips one method catches and the other doesn't).

**Method 4 results (training out-of-fold;** `experiments/09_physics_checker.py`, `figures/09_learning_curves_train.png`**)**

| Training attempts used | Checker | Method 4: physics-informed | Method 2: failure predictor |
|---|---|---|---|
| 50 | 52% | 50% | 44% |
| 100 | 52% | 52% | 58% |
| 200 | 56% | 53% | 72% |
| all (~545) | 56% | **69% (+200 ms)** | **84% (+150 ms)** |

(Slips caught at 5% false alarms. All three catch 100% of misses at every size. At 1% with all
data: checker 48%, method 4 58%, method 2 63%.)
- **Prediction half right again.** With all data it lands between the checker and method 2, as
  predicted (69% vs ~70%). But it is **not** more data-efficient: it only pulls away from the
  checker with all ~545 attempts, while method 2 already leads at 200.
- **Why it's data-hungry despite few parameters:** the mass rule alone catches only 28% of slips
  (8% with 200 attempts). Successes include cubes up to ~0.3 kg, which also sag, so a heavy-but-held
  cube and a slip-to-be overlap. With an equal 1/3-of-5% split, the mass rule's scale is the ~98th
  percentile of success sag, which rests on the 2–3 most extreme successes. With 200 attempts that
  estimate swings (2.1–3.2 mm across folds vs 1.8–2.0 with all data). The number of parameters isn't
  the bottleneck; estimating an extreme tail from few successes is.
- The two rules are complementary: micro-slip alone 54%, mass alone 28%, together 69%. The mass
  rule mostly adds slips the cube's motion hasn't revealed yet.
- So most of method 2's edge over the checker isn't explained by "notice the heavy cube": the
  explicit physics version recovers about half of the 28-point gap.
- Fixed in passing: importing `methods.physics` before `detectors` hit a circular import (the lazy import is now inside the class).

**Option B results (training out-of-fold, 5% false alarms): worse than option A. The prediction was wrong.**

| World model | A: largest predicted drop | B: P(true drop > 1 cm) | B sensitivity (0.5 / 2 cm line) |
|---|---|---|---|
| 250 ms | 63% of slips | 29% | 13% / 65% |
| 500 ms | 56% | 38% | 24% / 63% |
| 1 s | 59% | 51% | 36% / 58% |

- B catches misses slightly better at longer horizons (99–100%) and, at 1 s, warns before the
  lift on ~20% of slips. But during the lift it fires ~100 ms later than A: its curve only rises
  once the predicted mean drop passes the 1 cm line, which is mostly after the deadline.
- **Why it doesn't help:** the uncertainty it predicts is mostly the tracker's own noise and is
  about the same for successes and slips (250 ms: 4.6 vs 4.7 mm; 1 s: 12 vs 18 mm). So the
  probability is nearly a fixed squashing of A's predicted drop around the 1 cm line. That throws
  away resolution: above the line almost everything scores ≈ 1, so the 5% threshold has to sit
  near 1, where slips and the noisiest successes tie. A, by contrast, lets the threshold fall
  wherever the successes put it.
- The 2 cm line recovers A's level (58–65%) but doesn't beat it. It's reported only as
  sensitivity, not adopted, since the line was fixed in advance. B adds nothing A doesn't have.

**Planned: closed-loop recovery (milestone 7).** So far a "catch" only means the alarm fired before
the deadline. Nothing reacts, and the cube still falls. Later experiment: when a detector alarms, the
robot actually responds (stop lifting, set the cube down, re-grasp). Measure how many failures become
successes, how much time false alarms cost, and whether 300 ms after lift onset really is still
early enough to recover.
- **Main dataset generated** (`experiments/05_dataset.py`, seed 20261205, `runs/05_main/`, not in git):
  1,000 attempts. The split was assigned by attempt before simulating: 700 train / 300 test.
  Overall: 618 success, 139 miss, 214 slip, 29 unstable, so **36.4% failures with slips 61% of them**.
  Train 35.2% vs test 39.1%, a gap of about 1.2 standard errors (chance). Hidden-factor medians
  match across splits. The test set has 70 slips and 43 misses, so a catch rate near 50% carries
  roughly ±12 points (slips) / ±15 points (misses) of 95% uncertainty. Methods have to differ by
  more than that to be told apart; comparing methods on the same attempts tightens it a bit.
- **Correction:** the state recorded at the first lift step is already 50 ms after onset.
  Earlier "ms after lift" figures in this log (including the timings above) are 50 ms too
  early; `evaluate.ms_since_lift` uses the correct convention.

## 2026-12-24: Decision 12: a fresh, sealed test set

**Decision 12** (my choice, from Claude's options):
- **Size: 1,000 attempts** (~11 min to simulate). Assuming the main dataset's outcome mix, that's
  ~230 slips and ~590 successes: a slip catch rate near 50% carries about ±6 points, the 5%
  false-alarm rate can be checked to about ±1.8 points, and a paired comparison can detect roughly
  a 10-point gap. The old 300-attempt set could only detect ~20 points, which is why the world
  models' tie with the checker (6 vs 6 slips only one of them caught) was inconclusive. Rejected:
  300 (repeats that problem); 2,000 (fine, but smaller gains per extra attempt).
- **One shared set, opened once**, after decisions 13–15 are frozen and committed. Every method is
  compared on the same attempts with paired tests, and no design choice can react to its results.
  The 7 methods frozen in decision 11 get scored on it too, which tests whether the first test
  result replicates on new attempts. Rejected: a separate set per new model (3x the simulation and
  no shared comparison); one set scored as each model freezes (later models would be designed
  knowing how earlier ones did on it).
- **Simulated now, then sealed**, so later code changes can't move it away from the conditions the
  training data was made under. The simulator and labelling code have not changed since the main
  dataset was generated.

**How it's sealed** (`experiments/12_fresh_test.py`, `tests/test_sealed_test_set.py`)
- New seeds: master seed 20261224, environment reset seeds 100000–100999 (earlier sets used 0–999).
  Same hidden-factor ranges, nominal plan and simulator code as the main dataset. All 1,000
  attempts are held out; there's no training part.
- The generator prints progress only, no outcome counts. `graspwarn.store` refuses to load or list
  the set unless `GRASPWARN_UNSEAL=12_fresh_test` is set, and a test fails if any other script
  names it. The final-run script gets added to that test's allowlist only once it's written.
- `results/12_fresh_test_seal.json` (committed) holds a SHA-256 fingerprint of every file and the
  hashes of the generation code; a test checks both still match.
- No prediction is logged now, because nothing is measured; predictions for the final comparison
  get logged when the compared methods are frozen.
- Note in passing: the pilot, tuning and main sets all reset the environment with seeds starting
  at 0. That seed doesn't set the cube pose or any hidden factor (those come from each set's own
  random generator), so their attempts still differ.

## 2026-12-26: Decision 14: richer forecasts for the world model

**Decision 14** (my choices, from Claude's options):
- **14a, channels:** forecast cube position (as before) + **arm sag** (planned minus measured
  gripper height) + **finger gap**. Rejected: sag only; all 16 per-step readings (mostly the known
  plan or tracker noise).
- **14b, futures:** train **1 future and 2 futures** (a "holds / falls" mixture) and compare.
  Rejected: 3-5 futures (only ~150 training slips to learn them from).
- **14c, score:** still the **largest predicted cube drop**. With 2 futures it is the weighted
  average of each future's largest drop. Alarming directly on predicted sag and gap as well is a
  training-only sensitivity check, not a candidate for the final run.
- **14d, horizon:** train 250 ms, 500 ms and 1 s, then carry **one per number of futures** forward,
  picked by training cross-validation alone.

**Fixed before running**
- Horizon rule: most slips caught out-of-fold at 5% false alarms; ties go to the earlier median
  alarm, then to more slips at 1%.
- Same inputs, network size, folds, noise draws and training recipe as the old world model, so
  "1 future" against the old model at the same horizon shows what the extra channels do.
- 1 future is trained on squared error, as before. 2 futures needs a likelihood loss with a learned
  spread (one per future, step and channel; it does not depend on the input). That changes the loss
  as well as the branching, so there is a **control: 1 future with the same likelihood loss**. It's
  there to explain the result and is not a candidate.
- The mixture is over whole trajectories: one weight per future, not one per step.
- **Prediction (Claude's):** the extra channels will lift the world model above the checker but not
  up to method 2, and the second future will add little on top.

**Results (training out-of-fold;** `experiments/14b_compare_rich.py`, `results/14_rich_world_model.json`,
`figures/14_train_catch_vs_time.png`**): no improvement over the best old world model.**

| Slips caught at 5% false alarms (144 slips) | 250 ms | 500 ms | 1 s |
|---|---|---|---|
| Old world model (cube only) | **63%** | 56% | 59% |
| 1 future, + sag + gap | 62% | **63%** (picked) | 58% |
| 2 futures, + sag + gap | 57% | **63%** (picked) | 59% |
| Control: 1 future, likelihood loss | 64% | 65% | 60% |

For reference: checker 56%, method 2 84%.
- **Best against best it's a tie:** 91 of 144 slips for the old model at 250 ms and for both picks.
  Paired (only new / only old): 1 future 6 / 6, 2 futures 9 / 9.
  At 500 ms the new channels do beat the old model (12 / 1), but that was the old model's weakest
  horizon, and there is no gain at 250 ms (5 / 6) or 1 s (6 / 7).
- Both picks lead the checker (14 / 3, p = 0.013; 16 / 5, p = 0.027) and trail method 2 badly
  (2 / 32; 1 / 31). The p-values are uncorrected, and the horizon was picked on this same data, so
  the lead over the checker is probably flattered. The old model led it here too and then tied on test.
- **The second future works as designed but doesn't help.** With no labels, the two futures split
  into "holds" (~0 cm) and "falls" (~7 cm within 500 ms). But 150 ms into the lift the median
  weight on "falls" is only 0.17 for slips against 0.07 for successes. The model knows what falling
  looks like; it can't tell early enough which grasps will fall. So the "average looks safe"
  diagnosis was not the main problem.
- Misses: 90% (1 future) and 97% (2 futures); checker and method 2 catch 100%.
- **Sensitivity, also alarming on predicted sag and gap:** 1 future 69 / 60 / 57%, 2 futures
  66 / 62 / 60% (250 ms / 500 ms / 1 s). Best is 69%, level with method 4. Not adopted, as agreed.
- **Prediction:** right that it stays above the checker and below method 2, and that the second
  future adds little. Wrong on the reason: the extra channels didn't lift it above the old model.
- **Untested explanation for the gap to method 2.** Both see the same inputs, so the information is
  there. Method 2 trains only on the decision window (21 steps) and only on telling outcomes
  apart. The world model trains on 76 steps per attempt, most of them after the deadline, and most
  of its error comes from how far a falling cube travels.
- Caveat: several runs were still improving slightly at the 40-epoch cap (kept to match the old
  model's recipe), so slightly longer training might help a little.
- Bug caught: the sensitivity check first summed over all timesteps (a mask missing one axis) and
  gave an impossible scale. Fixed, with a shape check. The main table never used that code.

## 2026-12-26 (later): Follow-up to decision 14: train on the decision window only

**Question.** Method 2 sees the same sensor inputs but catches 84% of slips against the world model's 63%.
Is that because the world model trains on 76 steps per attempt, mostly after the deadline, while
method 2 trains only on the 21 steps where an alarm counts?

**Fixed before running** (`WINDOW_ONLY=1 experiments/14_rich_world_model.py`, `experiments/14c_window_only.py`)
- Only the training steps change: forecasts start from close start to the deadline (21 steps). They
  still look the full horizon ahead. Same variants, horizons, folds, noise draws and score.
- The epoch cap goes from 40 to 145, so the number of weight updates allowed stays the same.
- Each configuration is compared with its all-steps twin at the same horizon. This is a training-data
  diagnosis; nothing enters the final run without a separate decision.
- **Prediction (Claude's):** window-only training will help, but will not close the gap to method 2.

**Results (training out-of-fold;** `results/14c_window_only.json`**): helps the 2-future models by about
8 points, does nothing consistent for 1 future, and leaves most of the gap to method 2.**

| Slips caught at 5% false alarms, all steps -> window only | 250 ms | 500 ms | 1 s |
|---|---|---|---|
| 1 future | 62% -> 62% | 63% -> 58% | 58% -> 60% |
| 2 futures | 57% -> **67%** | 63% -> 65% | 59% -> **70%** |
| Control: 1 future, likelihood loss | 64% -> 64% | 65% -> 62% | 60% -> 65% |

- **Seed check** (added after seeing the 70%: two more seeds, 2 futures only, same folds):

  | 2 futures | All steps | Window only |
  |---|---|---|
  | 250 ms | 57 / 57 / 57% | 67 / 67 / 63%, mean **66%** |
  | 1 s | 59 / 58 / 57% | 70 / 65 / 65%, mean **66%** |

  Window-only wins in every seed, so the gain is real on this data. The 70% was a lucky draw.
- First seed, paired (only window / only all steps): 16 / 2 at 250 ms (p = 0.0013) and 19 / 3 at 1 s
  (p = 0.0009). Both survive a Holm correction over the 9 twin comparisons. No other twin does.
- **In context:** ~66% is about 10 points above the checker (56%) but only ~3 above the old world
  model's best (63%, one seed), and ~18 below method 2 (84%).
- So the second future does matter once training focuses on the window. That revises the decision 14
  conclusion that it adds nothing.
- **Prediction:** right that it wouldn't close the gap. Half right that it would help (2 futures only).
- **What's left to explain:** the inputs and the training steps now match method 2, and most of the gap
  remains. The main remaining difference is the target: forecasting motion, not telling outcomes apart.
- For decision 15: train the latent model on the decision window, and check seeds before trusting
  differences of ~5 points.
- The training script now keeps each epoch's weights instead of retraining; it reproduces the
  earlier scores exactly.

**Decision 14, final-run picks** (2026-12-27, my choice):
- **2 futures: window-only, 1 s** (`method3richwin_two_h20`, original seed). It replaces the all-steps
  500 ms pick. 250 ms and 1 s tie across seeds (66% each); 1 s is what the horizon rule selects on
  the original seed. Expect ~66%, not that seed's 70%.
- **1 future: unchanged**, all steps, 500 ms (`method3rich_one_h10`).
- This choice was made on training data only. Both get frozen with thresholds, and a prediction, before
  the sealed test set is opened.

## 2026-12-27: Decision 15: latent world model (small RoboJEPA-style)

**Decision 15** (my choices, from Claude's options):
- **15a, summary:** the encoder is trained from scratch together with the predictor (A). Rejected: method
  2's network, frozen (it was trained on labels); compress-and-rebuild pretraining (has to store the
  tracker noise).
- **15b, collapse:** both safeguards (C): predict the output of a slowly updated copy of the encoder,
  and penalize summaries that don't vary or whose numbers duplicate each other.
- **15c, alarm:** distance of the predicted summary from where successful grasps are at that step and
  lift speed (A). Training-only check, not a candidate: decode the summaries to cube height and
  alarm on the predicted drop.
- **15d:** horizons 250 ms, 500 ms and 1 s, trained on the decision window only, 3 seeds each. One
  horizon gets picked by its average over the seeds.

**Fixed before running** (`graspwarn/methods/latent_world_model.py`, `experiments/15_latent_world_model.py`)
- The encoder sees only sensed channels and commands from the last 500 ms. Time and plan go to the
  predictor instead, so the summary can't score well by being a clock.
- For the same reason, the variation penalty applies to what is left of the summary after removing
  what the step and lift speed explain (per-step quadratic in speed). Alarm distances use the same
  correction, with a per-step covariance (Mahalanobis distance).
- "Healthy" = the model's own predictions for training successes. No failure example is used anywhere.
- 16 numbers per summary, hidden size 64, copy decay 0.99, penalty weights 25 / 25 / 1 (match, vary,
  don't duplicate: the usual VICReg values), 100 epochs. The epoch count is fixed in advance, because
  the held-out loss has a moving target and can't be compared between epochs. No tuning.
- **Diagnostic (not a candidate):** the same distance on the *current* summary, with no forecast. It shows
  whether looking ahead adds anything.
- Horizon rule: most slips caught at 5% false alarms, averaged over seeds; ties go to the earlier
  alarm, then to more slips at 1%.
- **Prediction (Claude's):** distance from healthy will beat the checker but not method 2, and land
  near method 4, because a heavy cube that holds also looks unusual.

**Results (training out-of-fold, 3 seeds;** `results/15_latent_world_model.json`,
`figures/15_train_catch_vs_time.png`**): 70% of slips at 250 ms, the best world model so far by a hair.**

| Slips caught at 5% false alarms, mean of 3 seeds | 250 ms | 500 ms | 1 s |
|---|---|---|---|
| **Distance of the forecast from healthy (candidate)** | **70%** (72 / 67 / 72), picked | 60% | 51% |
| Diagnostic: same distance, no look-ahead | 65% | 60% | 57% |
| Diagnostic: decoded cube drop | 58% | 40% | 30% |

For reference: checker 56%, 2 futures ~66% over seeds, method 4 69%, method 2 84%.
- **Clearly beats the checker** (only latent / only checker: 26/2, 24/8, 26/2; p <= 0.007 each seed). It is
  level with method 4 (17/13, 16/20, 15/11) and with the 2-future model (14/11, 9/14, 11/8), and
  behind method 2 (8/25, 5/30, 6/23). p-values are uncorrected and the horizon was picked on this data.
- Catches 100% of misses in every seed, which the position-forecasting world models did not.
- At 1% false alarms it drops to 51%, below method 4 (58%) and method 2 (67%).
- **No collapse:** every number in the summary varies (minimum spread ~1.0, the target) and about
  13 of 16 dimensions are in use. The forecast explains 85% of the variation in the summary at 250 ms,
  against ~24% for "it stays as it is". That includes easy variation from time and lift speed.
- **The alarm rule matters more than the summary.** From the same model, distance from healthy
  catches 70% and the decoded cube drop 58%.
- **Looking ahead helps a little, and only briefly:** +5 points at 250 ms, none at 500 ms, and it
  hurts at 1 s. With 3 seeds, +5 is suggestive, not settled.
- **Prediction:** right on the ranking (above the checker, below method 2, level with method 4), wrong
  on the reason. False alarms are not heavy cubes (median 0.14 kg vs 0.13 for all successes). They
  are **off-centre grasps that hold**: 1.6-1.8 times the usual aiming error, and over half of them
  alarm before the lift starts. They look odd and are fine. (True mass and aiming error were used for
  this analysis only.)
- The false alarms are also unstable: 43 different successes across the 3 seeds, only 7 in all three.

**Decision 15, final-run pick** (2026-12-27, my choice): the latent world model at **250 ms**, distance of
the forecast from healthy, original seed (`method5_h5`). Expect ~70% (the 3-seed mean), not that seed's
72%. Chosen on training data only; its threshold and a prediction get committed before the sealed test
set is opened.

## 2026-12-27 (later): Decision 13: generative world model (small DreamZero-style)

**Decision 13** (my choices, from Claude's options; Claude suggested skipping it, I chose to build it):
- **13a, model:** flow matching (A): a network learns to move random noise step by step into a
  plausible future. Rejected: classic diffusion (more steps and settings, no clear benefit at this
  size); 5-10 mixture futures (decision 14 again).
- **13b, what it generates:** the same five signals as decision 14 (A). Rejected: cube height, sag and
  gap only; generating the actions too (the arm follows a fixed script, so nothing to learn yet).
- **13c, alarm:** average over 64 generated futures of each one's largest cube drop (A), the 2-future
  model's rule. Training-only check, not a candidate: the share of futures that drop more than 3 cm.
- **13d:** 250 ms, 500 ms and 1 s, decision window only, 3 seeds each, one horizon picked by its average.

**Fixed before running** (`graspwarn/methods/generative_world_model.py`, `experiments/13_generative_world_model.py`)
- Same inputs, folds and noise draws as decision 14's window-only runs, and the same cap on weight
  updates. Epochs are picked by held-out loss, using the same held-out noise every epoch.
- The generating network is 128 wide (the other models use 64), because it has to turn noise into whole
  trajectories. 20 generation steps. The 64 starting noises are fixed, so scores are repeatable.
  Targets are scaled per step as well as per signal, so late, large drops don't swamp the rest. No tuning.
- Horizon rule: as in decision 15.
- Realism check: does the share of generated futures that fall match how often cubes really fall?
- **Prediction (Claude's):** the generated futures will look realistic, but it will land near the 2-future
  model (~66%), well below method 2, because telling early which grasps will fall is the hard part.

**Results (training out-of-fold, 3 seeds;** `results/13_generative_world_model.json`,
`figures/13_generative.png`**): 62% of slips at its best horizon, below the two simpler new models.**

| Slips caught at 5% false alarms, mean of 3 seeds | 250 ms | 500 ms | 1 s |
|---|---|---|---|
| **Average drop over 64 futures (candidate)** | 59% (61 / 61 / 56) | **62%** (63 / 59 / 64), picked | 59% (62 / 57 / 58) |
| Diagnostic: share of futures dropping > 3 cm | 55% | 64% | 60% |

For reference: checker 56%, original world model's best 63% (1 seed), 2 futures ~66%, latent ~70%, method 2 84%.
- **Little better than the checker:** only generative / only checker 18/7, 13/8, 15/3 (p = 0.04, 0.38, 0.008).
  Behind the 2-future model (1/11, 1/17, 3/12), the latent model (5/18, 3/22, 4/16) and method 2
  (2/32, 0/36, 2/31) in every seed. The 2-future and latent references are their original seeds, which
  were luckier than their averages. p-values are uncorrected.
- Misses 93%, and 41% of slips at 1% false alarms; both are worse than the checker.
- **The futures are roughly realistic, but hedge on the unclear cases.** At 500 ms, 24% of futures drop
  more than 3 cm and 26% of cubes really do. When it is confident it is right (says 1%, truth 2%; says
  97%, truth 96%). In between it is too optimistic: says 13%, truth 22%; says 47%, truth 58%. At 1 s
  it errs the other way.
- **So realistic futures aren't enough.** 150 ms into the lift, the median slip gets a 23% chance of
  falling within 500 ms. As with 2 futures, the weak point is telling early which grasps will fall.
- The 3 cm share does about as well as the average (64% vs 62%). The tie problem I warned about
  didn't materialise.
- **Prediction:** right that the futures look realistic and that it sits well below method 2. It landed a
  little under the ~66% I expected.
- Caveat: the best epoch is close to the 145-epoch cap in most runs, though the loss had nearly
  flattened, so longer training might help slightly. The network and training were not tuned.

**Decision 13, final-run pick** (2026-12-27, my choice): the generative world model at **500 ms**, average
drop over 64 futures, original seed (`method6_h10`). Expect ~62% (the 3-seed mean). It is included for
the DreamZero-style comparison, not because it led on training data. That completes the lineup: the 7
methods frozen in decision 11 plus 1 future (500 ms), 2 futures (window-only, 1 s), latent (250 ms)
and generative (500 ms), 11 in all. Still to do before opening the sealed set: name the main
comparison, set and commit thresholds, log a prediction.

## 2026-12-28: Decision 17: the final run, frozen

**Decision 17** (my choice): **two main comparisons**, latent model vs checker and latent model vs method 2.
Claude first proposed only the checker. I pointed out that leaving method 2 out of the headline would be
unfair, since it may beat both.

**Fixed before opening the sealed set** (`experiments/17_final_run.py`, `results/17_final_frozen.json`)
- **11 methods.** The 7 from decision 11 keep their weights, rule parameters and thresholds unchanged. The 4 new
  world models get thresholds from out-of-fold training scores. Every weight file is fingerprinted.
- **Measure:** slips caught by the deadline at the 5% setting; exact McNemar test on the same attempts,
  Holm-corrected over the two main comparisons.
- **A win needs both** significantly more slips caught and no significant rise in false alarms.
- **Secondary:** the other nine methods vs the checker, Holm-corrected over the nine. Diagnostic: the latent
  model with no look-ahead.
- **Descriptive only:** every method re-thresholded to exactly 5% on the fresh successes, to see whether a gap
  comes from drifting false-alarm rates.
- The run refuses to start if anything is uncommitted, a weight file or the sealed data has changed, the set
  isn't explicitly unsealed, or results already exist.
- **Rehearsed on data already used:** the pipeline reproduces all 7 published first-test results exactly,
  and all 11 methods run end to end on training attempts.
- **Prediction (Claude's):** the latent model beats the checker and loses clearly to method 2; the first test's
  results replicate, with method 2 best overall.
- Worth stating next to the second comparison: method 2 learns from labelled failures, while the latent model
  uses only examples of success.

**Results: the final run** (opened once, 2026-12-28; `results/17_final_results.json`, `figures/17_final_results.png`).
1,000 fresh attempts: 614 successes, 133 misses, 211 slips, 42 unstable (excluded).

| Method | False alarms | Misses | Slips [95%] at the 5% setting | Slips at 1% |
|---|---|---|---|---|
| Method 2, window MLP | 6.5% | 100% | **79%** [73-84] | 59% |
| **Latent world model, 250 ms** | 4.9% | 100% | **73%** [67-79] | 62% |
| Method 2, GRU | 4.6% | 100% | 72% [66-78] | 51% |
| 2 futures, window-only, 1 s | 4.1% | 96% | 64% [57-70] | 55% |
| Method 4, physics | 4.9% | 100% | 63% [56-69] | 53% |
| Generative, 500 ms | 5.2% | 89% | 61% [54-67] | 47% |
| 1 future, 500 ms | 5.7% | 87% | 60% [53-67] | 47% |
| Original world model, 250 ms / 500 ms / 1 s | 3.7 / 6.0 / 4.9% | 90 / 92 / 95% | 60 / 57 / 58% | 49 / 45 / 41% |
| Checker | 4.2% | 100% | 55% [48-61] | 50% |

- **Main 1, latent vs checker: the latent model wins.** 45 slips only it caught vs 6 (Holm p = 4e-8), with no
  significant rise in false alarms (26 vs 22).
- **Main 2, latent vs method 2: method 2 wins, narrowly.** 9 vs 21 (Holm p = 0.043); false alarms 14 vs 24
  (p = 0.14). Part of its lead comes from alarming more: with both set to exactly 5% on these attempts it
  is 73% vs 77% (12 vs 19, p = 0.28). At the 1% setting there is no clear difference (62% vs 59%, 13 vs 8, p = 0.38).
  Those two checks are descriptive. They don't replace the planned result, but they say it's fragile.
- **Secondary, vs the checker (Holm over nine):** method 2 MLP and GRU, method 4, and 2 futures (29 vs 9,
  p = 0.01) win. The original world models, 1 future and the generative model don't show a clear difference.
- **Looking ahead helps:** latent vs the same model with no look-ahead, 73% vs 64% (19 vs 1, p = 4e-5). At exactly
  5% false alarms the gap shrinks to 73% vs 69% (15 vs 6, p = 0.08); at 1% it is large (62% vs 42%).
- **First-test results:** the ranking of the 7 old methods replicates, but every one scores lower (method 2 84% -> 79%,
  method 4 74% -> 63%, checker 61% -> 55%). The first test had only 70 slips.
- **Prediction:** right that the latent model beats the checker, loses to method 2, and that method 2 is best.
  "Loses clearly" was too strong.
- Latent and method 2 miss different slips: together they catch 175 of 211 (83%), though using both would
  also raise false alarms.
- **This test set is now used up.** Anything built from here needs a new one.

**Answer to the research question:** yes, for one design. A small world model can warn of slips better than a
simple checker at the same false-alarm rate, if it forecasts a learned summary and alarms on distance from
healthy grasps. Forecasting positions mostly doesn't. A direct failure predictor is still slightly ahead, but it needs
labelled failures and the latent model doesn't.

## 2026-12-31: Decision 16: the models that choose a recovery

**Decision 16, models** (my choices, all as recommended):
- **16e, what the world model predicts:** what the sensors will read at 4 moments up to the end of each option. The chance of
  success is read off that forecast. It never uses outcome labels. Rejected: stretching the latent model; simulating every step.
- **16f, options:** one network per model, told whether the option re-grasps and whether it squeezes. Method 2 gets the same
  inputs, data and tuning effort. Rejected: a network per option.
- **16g, tests, all committed in advance:** (1) all training data; (2) 500, 1,000 and 2,000 attempts; (3) an unseen
  combination: trained without re-grasp + squeeze, then has to judge it. A simple rule without learning is always included.

**Fixed before training** (`graspwarn/methods/recovery_models.py`, `experiments/16c_recovery_models.py`)
- Inputs for both: the last 500 ms of the usual features, plus the two flags. Same network body.
- World model: 2 or 4 possible futures. Each gives cube position relative to the gripper, cube height and finger gap, 500 ms after the
  decision, 1.5 s and 4 s into the final lift, and at the end. P(held) = share of imagined endings that pass the usual held
  rule. On training data, applying that rule to sensor readings matches the true outcome 99.9% of the time.
- So the last moment of the world model's target almost contains the outcome. It is label-free, but it is not a very different task.
- Tuning: 6 configurations each, chosen by each model's own 5-fold held-out loss within the setting's own data, with the same step
  budget (3,000). The 5 fold networks are averaged. 3 runs per setting; each small-data run draws a different subset.
- Each model picks the option with the highest P(held) minus cost.
- Simple rule: fingers closed narrower than the cube -> re-grasp; cube not following -> squeeze; else continue (checker with
  its frozen 5% threshold).
- **Main measure:** average score on the 500 development attempts. A difference counts if the 95% bootstrap interval over
  attempts, on scores averaged over the 3 runs, excludes 0. Development data only: the final claim needs a sealed set.
- **Unseen combination:** re-grasp + squeeze is the best choice in only ~5% of attempts, so the score can barely show a difference.
  The main measure there is the error of the predicted hold chance for that option (Brier score). The score is reported too.
- **Prediction (Claude's):** with all data the two tie at about 0.80 and both beat the rule. With 500 attempts the world model leads.
  Both do clearly worse on the unseen combination, the world model a little less.

**Results (development set, 500 attempts;** `results/16d_recovery_models.json`, `figures/16d_recovery.png`**): method 2 chooses
recoveries better than the world model. Both beat the simple rule once they have all the data.**

| Average score | 500 | 1,000 | 2,000 | all 6,000 | unseen combination |
|---|---|---|---|---|---|
| World model | 0.662 | 0.662 | 0.779 | **0.826** | 0.824 |
| Method 2 | 0.662 | 0.710 | 0.829 | **0.843** | 0.839 |
| World model minus method 2 (95%) | 0 | -0.048 (-0.063, -0.035) | -0.050 (-0.075, -0.025) | **-0.017 (-0.030, -0.004)** | -0.016 (-0.030, -0.002) |

Always continue 0.662, simple rule 0.778, perfect choices 0.911 (not reachable).
- **Test 1, all data: method 2 wins** by a small margin that counts under the rule set beforehand. It also leads at all four other cost
  settings (by 0.014-0.043). Against the simple rule: world model +0.048 (0.025, 0.073), method 2 +0.065 (0.039, 0.092).
- **Test 2, less data: method 2 wins** at 1,000 and 2,000. At 500 both always continue, so neither has learned anything
  useful. The world model needs about 2,000 attempts to match the rule.
- **Test 3, unseen combination: a tie on the main measure.** Error of the predicted hold chance (Brier) 0.152 vs 0.147, difference
  +0.005 (-0.002, 0.012). Both are worse than always guessing its true 90% rate (0.092). The score hardly
  drops for either, because the option is rarely needed.
- **Where the world model loses: slips.** In the 67 attempts where continuing fails and squeezing works, it gives continuing a 50% chance (method 2 25%, truth
  0%) and a plain re-grasp 65% (43%, truth 13%). A likely reason: it spends its effort predicting 20 sensor numbers, and few of them decide the choice. Not tested.
- **Diagnostic added afterwards:** with all data the world model's best point was at the 3,000-step limit, so both got 12,000 steps. The world
  model rises to 0.831, method 2 is unchanged (it had stopped by 1,150). The gap becomes -0.012 (-0.024, 0.000), borderline. On the unseen
  combination the score is level (-0.003), and the world model's hold-chance error is now lower (-0.012, 95% -0.019 to -0.005).
  That is the first hint of an advantage in generalising, but it was found after looking, so it needs a fresh test.
- **Prediction: mostly wrong.** Right that both reach roughly 0.80+ and beat the rule with all data. Wrong on the tie, on the world model leading
  with little data, and on the score dropping for the unseen combination.
- **More data still helps:** from 2,000 to 6,000 attempts the world model gains 0.047 and method 2 0.014.
- **Limits:** development data, one task, one decision time. The rule's threshold was set for alarms, not for this score, so a tuned rule could do
  better. No sealed set was made.

**Follow-up: does more data close the gap?** (my choice, 2026-12-31). Fixed before generating:
- 14,000 more one-option attempts, so 20,000 in total (the first 6,000 are unchanged). Same models, same 6 configurations each, 3 runs.
  Step budget 24,000 for both, since the world model needed more steps with more data.
- **New development set:** 1,000 fresh attempts with all options replayed (`dev2`), because the gap is ~0.01 and 500 attempts are too few.
- **Main question:** world model minus method 2 at 20,000 attempts, on dev2. World model ahead: the 95% interval is above 0. Gap closed: the
  interval includes 0 and the difference is smaller than 0.005 either way. Otherwise: not closed.
- **The hint from above:** the saved 6,000-attempt models (12,000 steps), scored on dev2 without retraining. It holds up if the
  world model's hold-chance error on the unseen combination is lower again, with the interval excluding 0. The same at 20,000 is reported too.
- What follows: if the gap closes, FarmShare is worth it for 100,000+ attempts. If not, no more data for this version.
- **Prediction (Claude's):** the gap shrinks but does not close (about -0.01). The hint holds up, but smaller.

**Results (dev2, 1,000 fresh attempts;** `results/16e_more_data.json`, `figures/16e_more_data.png`**): the gap did not close. The world model
is clearly better at predicting the combination it never tried.**

| | 6,000 attempts | 20,000 attempts |
|---|---|---|
| Score: world model | 0.827 | **0.848** |
| Score: method 2 | 0.846 | **0.860** |
| World model minus method 2 (95%) | -0.019 (-0.028, -0.011) | **-0.012 (-0.018, -0.006)** |
| Unseen combination, score: world model / method 2 | 0.834 / 0.836 | 0.852 / 0.852 |
| Unseen combination, hold-chance error (Brier): world model / method 2 | 0.138 / 0.153 | 0.114 / 0.155 |
| Difference in that error (95%), below 0 favours the world model | **-0.015 (-0.020, -0.010)** | -0.040 (-0.050, -0.032) |

Always continue 0.667, simple rule 0.755, perfect choices 0.904. The 6,000 column is the saved 12,000-step models.
- **Main question: not closed**, by the rule fixed beforehand. Both models gained from more data (world model +0.021, method 2 +0.014), but the
  change in the gap, +0.007 (-0.002, 0.016), is not clear. So we cannot say that more data favours the world model.
- **The hint holds up** on fresh attempts, with models trained before those attempts existed. With 20,000 attempts the advantage is larger:
  the world model's error falls from 0.138 to 0.114, method 2's does not improve.
- **What that advantage does not show:** the choices are no better (score difference 0.000, -0.006 to 0.006), because re-grasp + squeeze is rarely the
  best option. Its error is also still above always guessing the option's true 88% rate (0.102), a rate neither model could know.
  It is one held-out option in one task.
- **Prediction: mostly right.** The gap did not close and is about -0.01; the shrinking itself is not established. The hint held up, but not smaller.
- **What follows, as fixed beforehand:** no more data for this version, so no 100,000-attempt run on FarmShare.
- **Limits:** development data, no sealed set. The world model's best steps (up to 22,600) came close to the 24,000 limit in some runs, so
  longer training might add a little.

## 2026-12-29 (later): Decision 16: choosing a recovery

**Question:** when a grasp may be failing, can a world model pick the right recovery better than method 2 can?

**Feasibility check first** (exploratory, 90 training attempts: 45 slips, 15 misses, 30 successes; each replayed with a
different action from some step on; throwaway script, outcomes judged by "held at the end")

| Action | slips saved | misses saved | successes kept |
|---|---|---|---|
| lift slower (0.03 m/s) | 0% | 0% | 100% |
| squeeze hard (command -1) from 50 / 300 / 750 ms after lift onset | 80 / 51 / 29% | 0% | 100% |
| medium squeeze (-0.10) at 300 ms | 22% | 0% | 100% |
| set down, look again, re-grasp, same grip | 27% | 73% | 93% |
| the same, squeezing hard | 91% | 93% | 100% |

- Acting early matters: the same squeeze saves 80% at 50 ms and 29% at 750 ms. First direct evidence that early
  warning is worth something.
- Lifting slower never helped. Dropped.
- Squeezing and re-grasping save partly different slips (18 only squeeze, 7 only re-grasp, 5 both).
- Re-grasping with a hard squeeze fixes nearly everything, so without costs there is nothing to choose.

**Decision 16** (my choices, all as recommended):
- **16a, options:** continue; squeeze hard; re-grasp; re-grasp and squeeze hard. Rejected: only continue / re-grasp; adding a
  medium squeeze.
- **16b, score:** held cube = 1, minus 0.2 for squeezing hard (could damage a fragile object), minus 0.1 for re-grasping
  (~5.5 s lost). Other costs reported too. Rejected: capped use of each action; success rate only.
- **16c, when:** one decision, 300 ms after lift onset. Training data uses varied switch times. Rejected: any moment; 50 ms.
- **16d, data:** 6,000 new attempts with one random option each, as a real robot could log. For evaluation every option is
  replayed on each attempt. Rejected: replaying all options in training; 2,000 attempts.

**Details fixed by Claude** (`graspwarn/recovery.py`, `experiments/16_recovery_data.py`)
- Half the training attempts decide at the 300 ms deadline, half at a random step from the start of closing up to it.
- Development set: 500 further attempts, all 4 options, decided at 300 ms. Not for final claims: a sealed test set comes once
  the methods are frozen.
- The second look at the cube has a fresh, independent 1 cm aiming error. A camera with a constant bias would make re-grasping
  less useful. The new aim point is only known after re-grasping starts, so models can't use it when deciding.
- Every lift, first or second, is watched for 7.5 s. "Held" is the usual end-of-hold rule. Heavy creep is not penalised.
- **Simulator finding:** a plain reset leaves contact data from the previous attempt. In 80 attempts, repeats of the original code
  differed by up to 1 mm before the deadline, and 1 of 80 outcomes flipped when the preceding attempt differed. Rebuilding the
  scene before each run makes repeats exact, so all options really share one past. Earlier datasets were made without this. Their attempts are
  still valid draws, but a few borderline ones depend on run order.

**Prediction (Claude's), before generating:** no fixed habit scores above 0.70, perfect choices score about 0.90, and
squeezing is the best choice for most slips while re-grasping is for most misses.

**The data** (`experiments/16b_describe_recovery.py`, `results/16b_recovery_data.json`; ground truth only, no models yet).
Development set, 500 attempts, decided at 300 ms:

| If carried on, it would be a | attempts | continue | squeeze | re-grasp | re-grasp + squeeze |
|---|---|---|---|---|---|
| success | 310 | 100% held | 100% | 89% | 92% |
| slip | 105 | 0% | 64% | 23% | 91% |
| miss | 64 | 0% | 0% | 70% | 75% |
| unstable | 21 | 100% | 100% | 86% | 100% |
| **score, costs included** | 500 | **0.66** | 0.60 | 0.63 | 0.60 |

- **Perfect choices score 0.91, the best fixed habit 0.66** (always continue): room of 0.25 (95% bootstrap 0.22-0.28). It stays
  0.18-0.25 at the other non-zero costs tried. With no costs it shrinks to 0.06, because re-grasp + squeeze nearly always works.
- No model can reach 0.91: part of it is luck, since the second aiming error isn't known when deciding.
- Knowing only success / slip / miss and always answering continue / squeeze / re-grasp would score about 0.83.
- Best option for slips: squeeze 58, re-grasp 24, re-grasp + squeeze 18, nothing works 5. For misses: re-grasp 45, re-grasp +
  squeeze 5, nothing works 14.
- Re-grasping a good grasp loses it about 1 time in 10, so false alarms now have a real price.
- Training set: 6,000 attempts, one option each. Squeezing holds 86% when started 50-250 ms after lift onset and 78% at 300 ms.
- **Prediction: right** on all three parts.

## 2026-12-29: Decision 18, second version: the other failures are removed

**Question:** the same as before, but unlabelled failures now don't exist in the training data (18a, option A). This is
the "failures are simply rare" case: every success really is one.

**Fixed before running** (label counts, picks, weighting and the main comparison at 20 labels are unchanged)
- Both models train on all successes plus the labelled failures only. That includes input scaling and method 2's
  choice of epoch. All held-out attempts are still scored, so every slip counts in the evaluation.
- The latent model's forecaster is **retrained** for every label count and pick, since it learns from the motion of
  whatever attempts exist. Its healthy range uses successes only. Same recipe as decision 15 (250 ms). Picks 0-4
  use training seeds 0, 7, 11, 0, 7. With 0 labels there is one run per seed.
- About 354 successes per training fold, so 20 failures is a ~5% failure rate, close to real use.
- Thresholds need no clean-data assumption this time: every training success is genuine.
- "All" is the original setup, so the earlier runs are reused. Check: the new code with "all" has to
  reproduce them.
- **A win at 20 labels** means significantly more slips caught (exact McNemar, p < 0.05) in at least 3 of 5 picks,
  never significantly fewer, and no significant rise in false alarms.
- Training split only.
- **Prediction (Claude's):** the latent model holds up at about 55-60% of slips with 0 to 20 labels, a bit below its
  usual 70% because it rarely or never sees a failure's motion. Method 2 gets about 45% at 20 labels and overtakes
  it between 50 and 100.

**Results (training out-of-fold;** `results/18c_few_labels_removed.json`, `figures/18c_few_labels_removed.png`**): there is
a crossover. The latent model clearly leads with 5-10 failures, but not by our rule at 20, and it is not clearly
better than the plain checker anywhere in that range.**

| Failures available per fold | 0 | 5 | 10 | **20** | 50 | 100 | all |
|---|---|---|---|---|---|---|---|
| Latent world model, slips at 5% | 46% | 52% | 60% | **62%** (57-74) | 62% | 65% | 70% |
| Method 2, slips at 5% | - | 20% | 38% | **55%** (35-74) | 69% | 75% | 84% |
| Method 2, fixed 20 epochs (added afterwards) | - | 30% | 49% | **64%** | 74% | 79% | - |
| Latent, slips at 1% | 23% | 29% | 39% | 41% | 40% | 38% | 51% |
| Method 2, slips at 1% | - | 14% | 28% | 46% | 60% | 62% | 68% |

Checker (needs no failures): 56% at 5%, 49% at 1%.
- **At 20 labels, not a win by the rule set beforehand.** The latent model is significantly ahead in 3 picks, behind in 1
  and level in 1 (only latent / only method 2: 9/33, 29/6, 11/21, 47/9, 32/10). False alarms are equal.
- **At 5 and 10 labels it wins:** significantly ahead in 5 of 5 and 4 of 5 picks, never behind.
- **Method 2's stopping rule held it back again** (it stopped after 1-4 epochs up to 20 labels). With a fixed 20 epochs, a check
  added after seeing the results, the latent model still leads at 5 (5 of 5) and 10 (4 of 5), but at 20 they are level
  (1 of 5).
- **Against the checker:** at 5-20 labels the latent model's gap is significant in only 2 of 15 runs (one at 10, one at
  20). With no failures at all it is below the checker (46%), and at the 1% setting the checker beats it at every count
  except "all". It clearly beats the checker from 100 failures up, where method 2 is better still.
- **The latent model does benefit from failures.** It never uses their labels, but its forecaster learns from their motion:
  46% with none, 70% with ~190. So "needs no failure examples" is true of its alarm, not of its training.
- **Method 2 depends on which failures it happens to see:** 35-74% at 20 labels.
- **Prediction: mostly right.** Latent at 0-20 labels: 46-62% (I said 55-60%, too high at 0 and 5). Method 2 at 20: 55%
  (I said 45%). The crossover came earlier than I said: between 20 and 50, or about 20 with fixed epochs.
- Checks: the new code with all failures reproduces both original models (latent to 1e-12, method 2 exactly).
- **Limits:** the evaluation still has our usual mix of slips, only training is starved of failures. The 5 picks come from
  one dataset, so they are not independent. The number of successes was fixed at ~354.
- No sealed set simulated: the main comparison is not a win.

**Both versions together:** the latent model beats method 2 only when failures are very rare *and* none of them are
hidden among the successes. There, a simple checker does about as well.

## 2026-12-28 (later): Decision 18: few labelled failures

**Question:** as labelled failures get scarce, when does the latent world model overtake method 2?

**Decision 18** (my choices; Claude recommended A for the first):
- **18a, the other failures:** they are **mistakenly counted as successes** (C), the "nobody noticed" case.
  Rejected: remove them; keep them unlabelled.
- **18b, label counts:** 5, 10, 20, 50, 100 and all ~190 per training fold, 5 random picks each, plus 0 for the
  latent model.
- **18c, help for method 2:** each labelled failure counts more when they are rare (weight = attempts
  counted as successes / labelled failures).
- **18d, main comparison:** 20 labelled failures. A win needs significantly more slips caught and no
  significant rise in false alarms.

**Fixed before running** (`experiments/18_few_labels.py`)
- Method 2 uses its usual network and recipe. Its epoch count is picked by held-out loss on the same
  corrupted labels, so it never sees which "successes" are really failures.
- The latent model's forecaster never used labels, so it doesn't change. Only its healthy range is refitted, now
  including the hidden failures. Averages cover its 3 trained seeds.
- Smaller label sets are subsets of larger ones. Both models get the same picks.
- **Thresholds, a consequence of 18a:** they come from training successes, and about a quarter of those are
  now hidden failures. The main numbers use genuine successes, so both models are compared at a true 5%
  false-alarm rate, as in every earlier experiment. That assumes a clean set of successes for calibration.
  Numbers with thresholds from the corrupted pool are reported next to them.
- Checks: the new, faster training code has to match the original method 2 code. An exact match of the final
  scores turned out to be too strict (single-precision rounding grows during training and shifts the
  best epoch), so the weights are compared in double precision and the results by catch rate.
- Training split only. A new sealed set comes later, once this is frozen.
- **Prediction (Claude's):** hidden failures pull the latent model well below its usual 70%, because they stretch
  what counts as healthy. It still leads at 5 and 10 labels, and method 2 overtakes it somewhere
  between 20 and 50.

**Results (training out-of-fold;** `results/18_few_labels.json`, `figures/18_few_labels.png`**): the latent model
never overtakes method 2, and hidden failures cripple it.**

| Labelled failures per fold (rest counted as successes) | 0 | 5 | 10 | **20** | 50 | 100 | all |
|---|---|---|---|---|---|---|---|
| Latent world model, slips at 5% | 12% | 12% | 12% | **13%** | 14% | 17% | 70% |
| Method 2, slips at 5% | - | 13% | 21% | **27%** (14-40) | 24% | 60% | 84% |

For reference: checker 56%, set up on clean data.
- **At 20 labels, the main comparison, method 2 wins** in 4 of 5 picks (12/40, 12/37, 10/53, 13/28, 14/19; only latent
  / only method 2). At 5 labels they tie. From 10 up, method 2 is ahead on average at every count.
- **Neither is usable up to 50 labels:** both are far below the plain checker. Only method 2 recovers to the
  checker's level at 100.
- **Why the latent model collapses:** only its healthy range changes between columns (same forecaster, same
  thresholds rule), so the hidden failures in that range are the cause. With 20 labels, about 28% of its
  "successes" are failures, which makes failing look normal.
- **Method 2 copes better** because the labelled failures still point the right way, even when similar attempts are
  called successes. Its picks vary a lot (14-40% at 20 labels). Up to 50 labels its epoch rule stopped
  after 1 epoch in 17 of 20 runs, since held-out loss on corrupted labels is a poor guide. So its numbers there
  are probably too low, and a better rule would widen its lead.
- **Thresholds from the corrupted pool are hopeless for both:** 3-8% of slips up to 100 labels. The alarm level is
  set so high that almost nothing triggers it. The main numbers assume a clean calibration set.
- **Prediction: wrong** on the crossover (there is none). Right that hidden failures hurt the latent model, but far
  more than expected.
- **How far this goes:** 35% of our attempts fail, so uncounted failures flood the healthy set. At a realistic ~5%
  failure rate there would be far fewer to hide. This does not test the case where failures are simply rare
  (18a, option A), or a healthy range that ignores outliers.
- Retraining method 2 with identical data and seed but different rounding gave 78% instead of 84% (one run,
  unweighted), so single-run gaps of ~5 points are not reliable for it either. The 5 weighted runs gave 83-86%.
- **No sealed set was simulated.** There is no training-data win to confirm.

## 2026-12-03: Redesign: failures emerge from hidden factors

**Why.** Experiments 01–02 picked failures by hand ("aim 6 cm off", "friction = 0.05"), so the
outcome was fixed before the attempt started. Worse, the robot aimed at the *true* cube pose.

**Design decisions**
- Every attempt runs the same nominal plan: same aim logic, same phase timings, full grip (−1).
  The robot aims at its *estimated* cube xy.
- Hidden factors drawn per attempt (`graspwarn/randomize.py`):

  | factor | range | why this option |
  |---|---|---|
  | perception error | Gaussian σ = 1.0 cm per axis | typical RGB-D error; a few % misses, many off-centre grasps |
  | cube mass | 0.05–0.5 kg, log-uniform | up to near grip capacity; ratio to grip is what matters |
  | friction | fingers fixed 0.6; cube 0.1–0.6 | PhysX averages the pair, so the default fingers (2.0) would swamp cube friction |
  | COM offset | uniform ±0.75 cm per axis | torque that interacts with off-centre grasps |
  | placement | xy ±10 cm; yaw uniform [−45°, 45°) | PickCube's range; the full yaw range for a cube |
  | lift speed (action) | uniform 0.06–0.24 m/s, height 15 cm | continuous action dimension for the later action-use test |

- Deferred to separate later experiments: disturbances (pushes) and actuation noise (grip force,
  controller lag), so each failure source can be attributed.
- Main dataset: tune ranges to about 30% failures with slips ≥ half of them (an inflated rate,
  for statistical power). About 1,000 attempts, split 70/30 **by whole attempt**. Later: smaller
  realistic test sets at about 5% failures, to check the method ranking holds.
- Information rules (`graspwarn/observe.py`, `tests/test_information_rules.py`): ground truth only
  for labels; detectors see robot-knowable data only, and only steps 0..t.
- Who does what: I write labels, detectors and the evaluation rule. Claude writes the
  simulation, plumbing, dashboard and plots, and reviews my core logic.

**Plumbing built (Claude)**
- `AttemptParams` now separates plan fields from hidden ones. The robot aims at
  `est_cube_xy = true + perception_error` (before, it aimed at the true pose).
- Observations use distinct names (`tracked_cube` vs ground-truth `cube`). Detectors are streaming
  scorers (`graspwarn/detectors.py`) fed prefix-only copies via `observe.stream()`.
- The information-rules test passes (8 checks). It was shown to catch a broken prefix boundary.
  It *cannot* catch side channels (globals, file reads); a source lint plus code review covers those.
- `label_outcome_v0` (Claude's) is kept for comparison. `graspwarn/labels.py` is a stub for my
  version. `python -m graspwarn.relabel <exp>` relabels stored runs without re-simulating.

**My prediction (written 2026-12-04, BEFORE the pilot), verbatim:**
> swing mode, 5-15% misses, 0-2% slips, yaw surprises me

How I got there (worked through with Claude):
- Sliding straight down: worst case is μ_eff 0.35, N ≈ 28 N per finger, 0.5 kg, lift acceleration
  ≈ 2.4 m/s². Friction available 2μN ≈ 19.6 N vs load m(g+a) ≈ 6.1 N, a safety factor of about 3.2.
  So sliding should be rare.
- Swinging (torque): fingertips resist about 2μN·(2/3)r of twist; gravity applies m·(g+a)·d, where
  d = x aim error + x COM offset (σ_d ≈ 1.09 cm). Worst cube: critical d ≈ 2.1–2.7 cm, so 1–5% slip
  if r = 1 cm, but 20–34% if r = 0.5 cm. Averaged over all cubes (Monte Carlo of this formula):
  ~0% (r = 1 cm) to ~2% (r = 0.5 cm). Light cubes almost never swing loose.
- Misses: the yaw-dependent margin averages ~1.45 cm, against a 1 cm aim error, so 5–15%.
- So the model predicts total failures of ~5–17%, mostly misses: well below the 30% / slips ≥ half target.

**Pilot (2026-12-04, 100 attempts, `experiments/03_pilot.py`, labels = v0 since mine isn't written yet)**

| | predicted | got |
|---|---|---|
| misses | 5–15% | **18%** |
| slips | 0–2% | **0%** |
| failure rate | ~5–17% | **18%** (target ≈ 30%) |
| slip share of failures | low | **0%** (target ≥ 50%) |

- Slips matched the prediction: none. That means the "swing mode" claim is *untested*. 0 of 100 is
  also what a true 2% rate gives 13% of the time (0.98¹⁰⁰), so this pilot can't tell 0% from 2%.
- Misses came in a bit above the predicted range. At n = 100 the noise is ±3.6 points, so 18% is
  within about 1σ of 15%; the pilot can't distinguish them.
- **Surprise: yaw, as I guessed, but via a mechanism neither of us predicted.** Misses are driven by
  *x* aim error × yaw, not by y error. With |yaw| > 20°, every attempt with |x error| > 1.5 cm missed
  (7/7, plus 4/4 above 2 cm). With |yaw| ≤ 20°, x errors of 1.5–2 cm never missed (0/5). Small
  cells, but a clean split. In the misses the cube slid 1.2–2.3 cm and rotated 8–30° while the
  fingers closed. The fingers pinch the cube's tapered corner and squeeze it out sideways, like
  pinching a wet seed. The earlier "x miss needs > 3 cm" estimate ignored yaw.
- Every miss but one ends the close phase with a finger gap of 0, *before* the lift. So these misses
  are trivially detectable from proprioception and won't separate the methods. We still need slips.

**Next:** retune toward slips (only the mass/friction/grip side, per my own model), with a new
prediction, before generating the 1,000.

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

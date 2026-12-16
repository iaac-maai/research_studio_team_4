# Predicting movement

This page explains the prediction work in plain language: what the robot
predicts, how, what we tested and what we found. Everything here is
**simulation**: no real robot, camera or sensor was used.

## The idea in one paragraph

A tennis player does not run to where the ball *is*, but to where it *will
be*. We asked the same of our robot arm. The arm stays fixed in place. Something
moves near it (a person, a ball-like object, or a tray on a conveyor belt). The
robot watches it, predicts where it will be in the next seconds, and uses that
prediction: to stay out of a person's way, or to reach a moving tray.

## How the robot "watches"

There is no real camera. A small piece of code (`Sensor` in
[prediction.py](../prediction.py)) **pretends to be one**:

- 10 times per second it reads where the moving thing is in the simulation,
- adds a small random error (about 3 cm), as a real sensor would,
- and only ever sees the past and present, never the future (a test checks this).

The predictions only get these noisy readings. The true position is used
afterwards, only to score how good a prediction was.
The 10 Hz and 3 cm values are **assumptions**, not measured from a real sensor.

## The prediction models

The models in this section are **formulas**: rules we wrote ourselves, not
trained on data. A separate model that **learns from examples** (a small AI)
is explained in [ai_prediction.md](ai_prediction.md).

| Model | In plain words | Added by |
|---|---|---|
| `snapshot` | "It stays where I last saw it." | Emma |
| `constant_velocity` | "It keeps moving at the same speed." | Emma |
| `kalman` | Same idea, but smarter about sensor noise and about how unsure it is. | Emma |
| `reachable` | "It could be anywhere it can reach at top speed." The safe worst case. | Emma |
| `slowing` | The tennis formula: position + speed x time + 1/2 x braking x time^2. It also knows a braking object stops instead of rolling backwards. | Amelia |

Each model gives a best guess **and** how unsure it is. Emma's part (the first
four, and using prediction to keep the arm away from a person) is described in
the main [README](../README.md#predicting-the-person-predictionpy).

## The moving things

All of them move left and right along the floor (one direction only).

| Name | What it does |
|---|---|
| `walk` | a person walking back and forth at a steady pace, with pauses |
| `random` | a person walking unpredictably: random speeds, stops and turns |
| `rolling` (new) | like a ball: pushed, slows down steadily, stops, waits, is pushed again |
| tray on a belt | in the catching task: a tray sliding back and forth at a fixed speed |

`rolling` brakes at 0.3 to 0.6 m/s^2 (`ROLL_DECEL_RANGE` in config.py, an
assumption). Each roll lasts about 1.7 s.

## Test 1: how accurate is each model?

Script: [prediction_eval.py](../prediction_eval.py). It lets each model predict
0.5, 1 and 2 seconds ahead, many times, and compares with where the thing really
went. **Lower error = better.**

Settings: seeds 1 to 10, sensor 10 Hz with 3 cm noise, a prediction every 0.5 s
from 2 s to 60 s (1,170 predictions per cell). Files:
`results/prediction_eval_{walk,random,rolling}_20261215_1455*.csv`.

Average error 1 second ahead (metres):

| Model | walk | random | rolling |
|---|---|---|---|
| snapshot | 0.45 | **0.30** | **0.20** |
| constant_velocity | 0.37 | 0.44 | 0.24 |
| slowing | 0.50 | 0.66 | 0.33 |
| kalman | **0.34** | 0.43 | 0.24 |
| reachable | 0.45 | **0.30** | **0.20** |

What this says:

- For a steady walker, `kalman` and `constant_velocity` are best in the short term.
- For motion that stops and turns a lot, "it stays where it is" is as good or better.
- The new `slowing` model is the least accurate here. The formula itself is
  right (with perfect readings, inside one roll, its error was 0.004 m), but
  rolls are short (about 1.7 s) and the model needs about 1 s of readings to
  estimate the braking. Most of the time that second includes the push itself.
  This check was a quick diagnostic and its numbers were not saved to a file.
- `snapshot` and `reachable` have the same error because both guess the last
  position. They differ in how wide a safety zone they draw around it.

## Test 2: catching a moving tray

Script: [moving_goal.py](../moving_goal.py). The arm holds a box above table A
and must bring it over a tray that slides back and forth on table B. It can aim
two ways (`--aims`):

- `now`: aim where the tray is **now** (this uses the true position, no sensor),
- `predicted`: aim where the prediction says the tray **will be** when the arm
  arrives. The arm estimates how long it needs to get there (joint distance /
  joint speed, a lower bound) and asks the prediction for that moment. The
  prediction is kept inside the belt's range, but it does not know the tray
  turns back at the ends.

Settings: seeds 0 to 19, belt speeds 0.2 and 0.4 m/s, planner RRT-Connect,
prediction `kalman`, sensor 10 Hz with 3 cm noise, computing time **not**
counted against the clock (`--free-compute`), 30 s limit, joint speed 0.9 rad/s.
File: `results/moving_goal_aim_now_vs_predicted_rrt_20seeds_20261215.csv`.

```
python moving_goal.py --runs 20 --first-seed 0 --speeds 0.2,0.4 --planners rrt_connect --aims now,predicted --free-compute
```

| Belt speed | Caught (now) | Caught (predicted) | Median time (now) | Median time (predicted) | Prediction faster / slower |
|---|---|---|---|---|---|
| 0.2 m/s | 20/20 | 19/20 | 16.7 s | 17.3 s | 7 / 12 seeds |
| 0.4 m/s | 19/20 | 20/20 | 15.3 s | 17.2 s | 9 / 10 seeds |

Comparing each seed with itself (the 19 seeds where both caught the tray):
the median difference was +0.8 s at 0.2 m/s (95 % interval -0.6 to +2.7 s,
sign test p = 0.36) and +0.1 s at 0.4 m/s (interval -2.6 to +1.6 s, p = 1.00).

**Result: no measurable difference.** Aiming at the predicted spot was not
reliably faster or slower than aiming at the tray's current spot.

Likely reasons:

- **The planner is random.** RRT-Connect finds a different path each time, so
  the time to catch depends more on the path than on where the arm aims.
- **The arm is slow compared with the belt.** It needs about 4 to 5 s to get
  across; by then the tray has often reached the end and turned back, which the
  prediction does not know.
- **20 seeds per speed is still a small sample** for differences this noisy.

Some single runs differ a lot (seed 1 at 0.2 m/s: 15.7 s with prediction vs
25.5 s without; seed 6 at 0.4 m/s: 21.0 s vs 13.1 s). These are the extremes,
not typical.

## GIFs

[catch_demo.py](../catch_demo.py) runs both ways of aiming with the same seed
and draws them side by side (left: aim now, right: aim predicted). A zoom of the
belt shows the tray (green), where the arm aims (pink) and the sensor readings
(grey dots).

```
python catch_demo.py --seed 1 --speed 0.2 --playback 2                 # -> results/catch_demo_seed1_v0.2.gif
python catch_demo.py --seed 6 --speed 0.4 --export-json results/catch_demo_seed6_v0.4.json   # data only
```

- Writing a GIF needs Pillow (optional). It draws with pygame.
- `--export-json` saves the two runs as data (already in metres) so the drawing
  can be done in another tool. `results/catch_demo_seed1_v0.2.json` and
  `results/catch_demo_seed6_v0.4.json` are in the repository.
- **GIFs are not in the repository**: `.gif` files are ignored by git. Share
  them another way.
- Seed 1 and seed 6 were **chosen** as the best and one of the worst cases.
  Say so when showing them.

A further set of 20 small GIFs (5 models x 4 belt speeds, seed 0) was made
outside the repository for presentations; its scripts are not in the
repository either.

## What is not done

- **The trained (AI) model is not used by the arm yet.** A learned predictor
  now exists (ridge regression, see [ai_prediction.md](ai_prediction.md)) and
  was compared against these formulas, but neither the catching task nor the
  person-avoidance uses it. It also does not know the task a person is doing
  (e.g. drywall), which is future work.
- The catching task only uses the default scene, not the six team layouts.
- The prediction does not know the tray turns back at the end of the belt.
- Motion is one-dimensional (left and right only).
- Real sensors and the real UR10e are not involved.

## Known problem with the test setup

On the computer used for these runs, SciPy and matplotlib do not work with the
installed NumPy (2.5.4), so tests that need SciPy fail at import. This is an
installation problem, not a code problem. The tests for the new prediction work
pass.

## Where things are

| What | File |
|---|---|
| Sensor and prediction models | [prediction.py](../prediction.py) |
| Accuracy test | [prediction_eval.py](../prediction_eval.py) |
| Moving people and the `rolling` object | [human.py](../human.py) |
| Catching task, `--aims now,predicted` | [moving_goal.py](../moving_goal.py) |
| GIFs and data export | [catch_demo.py](../catch_demo.py) |
| Trained (AI) model: left/right, and its demo GIF | [learned_prediction.py](../learned_prediction.py), [learned_demo.py](../learned_demo.py) |
| Trained (AI) model: top view of a walking worker, slide GIFs | [topview_prediction.py](../topview_prediction.py) |
| Settings (`PREDICTION_*`, `ROLL_DECEL_RANGE`, `MOVING_GOAL_*`) | [config.py](../config.py) |
| Tests | `tests/test_prediction.py`, `tests/test_human.py`, `tests/test_moving_goal.py`, `tests/test_learned_prediction.py`, `tests/test_topview_prediction.py` |

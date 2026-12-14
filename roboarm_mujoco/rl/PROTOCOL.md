# Experiment protocol: RL vs RRT-Connect

Status: **draft, used for pipeline checks only; no reportable results
yet** (see the change log). Items marked
**TO CONFIRM** need a team decision before results are reported.

Research question: can reinforcement learning find efficient,
collision-free trajectories for the planar arm, and how does it compare
with classical motion planning (RRT-Connect)?

This protocol is fixed *before* experiments are run. Any change after
results exist must be recorded in the change log at the bottom.

---

## 1. Tasks

### T1 - Reach (first task)

- The arm starts at a joint configuration `q_start` and must reach a goal
  configuration `q_goal` (3 joint angles, rad).
- Both `q_start` and `q_goal` lie within the joint limits and are
  collision-free. The goal is given in joint space. A tool-space goal
  can be added later as T1b.
- The gripper stays open and the box stays on its table, where it
  counts as an obstacle. No grasping.
- Start/goal pairs are sampled from a task seed (section 3). The same
  pairs are given to RL and RRT-Connect.

### T2 - Pick and place (later)

This is the full task that `roboarm/benchmark.py` already measures for
RRT-Connect. It is not in scope until T1 results exist.

---

## 2. Episode outcomes

Every episode or query ends in exactly one of these outcomes.

| Outcome | Definition |
|---|---|
| **success** | At some control step, `max_i |wrap(q_i - q_goal_i)| <= 0.05 rad` and no collision happened earlier in the episode. |
| **collision** | `in_collision()` is True at any control step before success. The episode ends immediately. |
| **timeout** | Neither of the above within the step budget (RL), or the planned path has been fully executed without reaching the goal tolerance (RRT). |
| **no_solution** | RRT-Connect only: the planner returns no path within its iteration budget. |
| **error** | Exception or invalid output (NaN, wrong shape). Reported, never silently dropped. |

The goal tolerance (**0.05 rad per joint, proposed, TO CONFIRM**; see
section 7) applies to both methods. Because the arm is long (up to about
5.06 m from shoulder to tool), 0.05 rad at the shoulder can move the tool by
up to about 0.25 m. The final tool distance to the goal is therefore
recorded as well (`final_tcp_error_m`, section 5).

**Collision rules come from the backend only.** Both methods are judged
by the same `in_collision()` of the robot backend, as agreed in the team
rules. Proposed (**TO CONFIRM**): the first runs use the MuJoCo
`RobotSim`, which passes `test_contract.py`. A kinematic (roboarm-based)
adapter can be added later, once it exists and passes the same contract
test (owner not decided yet).

The RRT path is not judged by RRT's own checker. It is **executed through
the same `step()`** and checked step by step, like the RL policy. A path
that RRT considers valid but that collides when executed counts as
**collision**.

### Budgets

| | Budget |
|---|---|
| RL episode | **200 control steps** = 4.0 s simulated time at 0.02 s/step (**TO CONFIRM**) |
| RRT-Connect query | `MAX_ITERATIONS = 15000` samples, `RRT_STEP_SIZE = 0.30 rad`, shortcutting `400` iterations (values from `roboarm/config.py`) |
| RRT execution | No step limit; the executed path ends when the last waypoint is reached |

Both methods use the joint speed limit enforced by the backend's
`step()`, so the motions they produce are comparable.

Because RRT execution has no step limit and RL has, RRT results also
report the number of executed steps and **success within the RL step
budget** (same budget as RL), so both methods can be compared on equal
time. Before the budget is fixed, it is checked against the length of
RRT executions on the hardest layouts (section 7, item 2).

---

## 3. Seeds

The seeds are fixed so every number can be reproduced.

| Purpose | Seeds |
|---|---|
| PPO training runs | `0, 1, 2` (3 independent runs; the seed sets SB3, NumPy and env RNG) |
| Training task sampling | drawn from the training seed by the environment |
| Evaluation tasks | `1000 ... 1099` (100 start/goal pairs per layout) |
| RRT-Connect planner RNG | equal to the evaluation task seed |

Evaluation seeds are never used during training.

---

## 4. Layouts: training vs held-out

Layouts are CSV files in `roboarm_mujoco/environments/` (environments
person), read only with `environments/layout.py: load_layout(path)`.

| Split | Purpose | Layouts |
|---|---|---|
| **train** | PPO learns here | `easy` (proposed by the environments person, agreed by the RL person; **TO CONFIRM** with the team) |
| **test, same layout** | new start/goal pairs on the training layout | same file(s) as train, evaluation seeds |
| **test, held-out** | layouts never seen in training (**generalisation**) | `one_obstacle`, `cluttered`, `default`, `narrow_passage`, `cluttered_hard` (**TO CONFIRM** with the team) |

Order of difficulty, from easy to hard: `easy`, `one_obstacle`,
`cluttered`, `default`, `narrow_passage`, `cluttered_hard`. This is the
order measured for RRT-Connect in `environments/README.md` section 5; it
may differ for RL. Held-out results are reported **per layout in this
order**, not only as one average, so performance can be followed as
difficulty rises.

Limitation of this split: `easy` has no obstacles, so a policy trained
only there never learns to avoid one, and low held-out success is
expected. It is kept as the first baseline. A second split (train on
`easy`, `one_obstacle`, `cluttered`; hold out `default`,
`narrow_passage`, `cluttered_hard`) is planned and decided after the
first results.

RRT-Connect needs no training, so it is evaluated on all test layouts
with the same tasks.

---

## 5. Metrics

All metrics are computed from the **executed** trajectory, i.e. the
sequence of states returned by `step()`/`get_state()`, for both methods.

| Metric | Definition | Unit | Over |
|---|---|---|---|
| success rate | successes / episodes, with 95 % Wilson interval | % | all episodes |
| collision rate | collisions / episodes | % | all episodes |
| timeout / no_solution rate | reported separately | % | all episodes |
| joint-space path length | `sum_t ||q_{t+1} - q_t||_2` | rad | successful episodes |
| tool path length | `sum_t ||tcp_{t+1} - tcp_t||_2` | m | successful episodes |
| execution time | control steps to success x 0.02 s | s (simulated) | successful episodes |
| final tool error | `||tcp_final - tcp(q_goal)||_2` at the end of the episode | m | all episodes |
| RRT executed steps | control steps used to execute the RRT path | steps | RRT queries with a path |
| RRT success within RL budget | success reached within the RL step budget | % | all RRT queries |
| inference / planning time | RL: wall-clock of policy forward passes per episode (and per step). RRT: wall-clock of planning + shortcutting per query | s (wall-clock) | all episodes |
| generalisation gap | success rate (train layout) - success rate (held-out layouts) | percentage points | per method |

Path lengths are compared in two ways:
1. over each method's own successful episodes
2. **paired**: only over tasks that *both* methods solved (fairer)

### Training cost (RL only, reported separately)

This is never added to the inference time. Report:

- total environment steps
- wall-clock training time
- hardware (CPU/GPU model)
- number of training runs (seeds)
- learning curve (mean episode reward and success rate vs steps)

---

## 6. What every result file records

Each run writes a CSV to `roboarm_mujoco/rl/results/` with a timestamp
in the file name, so earlier results are never overwritten. Each file
records:

- method (`ppo` / `rrt_connect`) and its parameters
- backend (`kinematic` / `mujoco`), layout file, task seeds, training seed
- PPO hyperparameters, total training steps, model file
- git commit hash and package versions (gymnasium, stable-baselines3, torch, numpy)
- one row per episode: outcome, the metrics above, units in column names
  (`_rad`, `_m`, `_s`)

---

## 7. Open decisions (TO CONFIRM)

Each item has a proposal from the RL person (2026-11-30). None is final
until the team agrees.

1. **Goal tolerance.** Proposal: keep 0.05 rad per joint as the success
   rule, and also record `final_tcp_error_m`. Tighten later if the tool
   error turns out to be large.
2. **RL step budget.** Proposal: 200 steps (4 s) for training. At the
   2 rad/s speed cap each joint can turn up to 8 rad in 4 s, more than its
   full range, so a direct move always fits. Paths with detours on the hard
   layouts may need more; this has not been measured. Before fixing the
   budget, a short RRT-Connect execution run on the evaluation tasks
   (with the RL person's OK) checks how many steps RRT paths take. If they
   often exceed about 150 steps on the hard layouts, raise the budget to
   300 steps (6 s).
3. **Layouts.** Proposal: train on `easy`; held out `one_obstacle`,
   `cluttered`, `default`, `narrow_passage`, `cluttered_hard`, reported per
   layout (section 4). A second split is planned after the first results.
4. **First PPO run.** Proposal: 200 000 steps per seed, seeds 0, 1, 2, on
   `easy`, labelled **pipeline check, not a result**. Increase (about
   1 000 000 steps) only if the learning curve is still rising at the end.
5. **Backend.** Proposal: the MuJoCo `RobotSim` for the first runs
   (results labelled `backend=mujoco`), since the kinematic adapter does
   not exist yet and its owner is not decided.
6. **Contract.** Proposal: `reset(layout_csv=..., seed=...)` is part of the
   agreed interface (checked by `test_contract.py`), because the RL
   environment needs both arguments.

## Change log

- 2026-11-29: first draft.
- 2026-11-30: proposals added to every open decision (section 7: tolerance,
  step budget, layouts, first PPO run, plus new items 5 backend and
  6 contract). Held-out layouts and their difficulty order filled in
  (section 4). New metrics: `final_tcp_error_m`, RRT executed steps, RRT
  success within the RL budget (sections 2 and 5). Removed the note about
  `environments/` not existing yet (it is merged). Still a draft: no
  experiment has been run.
- 2026-12-02: first PPO pipeline check, **not a result**: `easy`, seed 0,
  200 704 steps, 230 s, kinematic backend, folder
  `ppo_pipeline_check_easy_seed0_20261202_121532`. Evaluation seeds
  1000-1099: PPO success 2/100, collision 1/100, timeout 97/100; going
  straight to the goal (no learning) 95/100, collision 5/100. Its
  `config.json` says `uncommitted_changes: false`, which is wrong:
  `train_ppo.py` was not committed yet. The check is fixed.
- 2026-12-02: observation changed after that run. On other tasks
  (seeds 5000-5099) its policy stopped about 0.44 rad (median) from the goal.
  Possible cause, not proven: the angles left to the goal were divided by the joint
  range (about 3 to 5 rad), so small distances were hard to see. They are now divided by
  0.5 rad and capped at -1..1 (`GOAL_SCALE`). Models from before this change
  must not be used with the new environment.
- 2026-12-02: first split with the new observation (`GOAL_SCALE` 0.5), 3 seeds:
  **pipeline check, not a result**. Kinematic backend; train on `easy` only;
  200 704 steps per seed (240-304 s each), seeds 0, 1, 2, SB3 PPO defaults;
  code `8c26b7c`, no uncommitted changes. Folders
  `ppo_goal_scale_easy_seed{0,1,2}_20261202_12*` (seed 2: `..._123639`; the
  extra seed-2 run `..._124414` had uncommitted changes and is not used).
  Compared on evaluation seeds 1000-1099, all six layouts:
  `compare_20261202_125348/report.md` (code `ca7b0ca`, clean). Success %,
  PPO seeds 0 / 1 / 2, going straight, RRT-Connect: `easy` 94 / 92 / 89,
  95, 100; `cluttered_hard` 12 / 10 / 9, 17, 97 (RRT within 200 steps: 75).
  PPO never beats going straight; on `cluttered_hard` 88-91 of 100 PPO
  episodes end in collision. Expected: `easy` has no obstacles to learn from.
  `compare_20261202_124246` is an earlier run of the same comparison, made
  with uncommitted changes; use `..._125348`.
- 2026-12-03: distance sensors added as an option (`--sensors`, 30 numbers
  instead of 12), and training on several layouts (`--layouts`). Planned
  experiment, **not run yet**: the second split (train on `easy`,
  `one_obstacle`, `cluttered`; hold out `default`, `narrow_passage`,
  `cluttered_hard`), 1 000 000 steps per seed, seeds 0, 1, 2, once with and
  once without sensors, everything else equal. The sensors were tested only
  on the kinematic backend; `RobotSim` has no `sense()`. `one_obstacle.csv`
  changed in `main` on 2026-12-02 (ball raised), so earlier `one_obstacle`
  results must be run again.
- 2026-12-03: second split run for **seed 0 only**: **pipeline check,
  not a result** (seeds 1 and 2 not run). Kinematic backend; train on `easy`,
  `one_obstacle`, `cluttered`; 1 001 472 steps each; PPO defaults of SB3
  2.9.2 (lr 3e-4, n_steps 2048, batch 64, gamma 0.99); env `TOLERANCE` 0.05
  rad, `MAX_STEPS` 200, `GOAL_SCALE` 0.5. Without sensors: 3223 s
  (`ppo_split2_easy-one_obstacle-cluttered_seed0_20261203_103559`). With
  sensors: 2291 s (`ppo_split2_sensors_easy-one_obstacle-cluttered_seed0_20261203_113040`).
  Compared with going straight and RRT-Connect (15000 iterations, step
  0.30 rad, 400 shortcut iterations) on evaluation seeds 1000-1099, all six
  layouts: `compare_20261203_121534/report.md`. Success %, PPO /
  PPO + sensors / straight / RRT-Connect:
  `easy` 68 / 56 / 95 / 100, `one_obstacle` 54 / 22 / 59 / 99,
  `cluttered` 11 / 0 / 29 / 91 (training layouts); `default` 12 / 0 / 19 / 98,
  `narrow_passage` 16 / 4 / 44 / 100, `cluttered_hard` 10 / 0 / 17 / 97
  (held out). On this seed PPO stays below going straight on every
  layout, most PPO failures on held-out layouts are collisions, and the
  sensors made it worse. One seed cannot tell whether this holds in
  general. Caveats: all `config.json` files say `uncommitted_changes: true`,
  so the exact code is `0e61cd9` plus unknown local changes. The runs
  were made before `main` was merged into this branch (12:21), so they
  very probably used the **old** `one_obstacle.csv` (ball not raised).
  Both models trained on it, so they must be trained again before any
  `one_obstacle` number is reported.
- 2026-12-09: **geodesic reward** added, branch `rl/geodesic-reward` (with `main`
  merged, which brings `roboarm/geodesic.py` from PR #28; needs scipy).
  `ReachEnv(reward="geodesic")` / `train_ppo --reward geodesic`: the progress term
  measures the distance to the goal along the shortest collision-free route
  (heat method, Crane, Weischedel & Wardetzky 2013; grid 0.08 rad, cells need
  0.01 m above the checker's margin; trilinear interpolation; within one cell
  of the goal the straight line to the exact goal). Everything else is
  unchanged: observation, tasks, success, collision, step cost, PPO settings.
  `"straight"` stays the default. The reward keeps the same form as before,
  `PROGRESS x (distance before - after)`, so only the distance changes (not
  Emma's suggested `gamma x Phi(s') - Phi(s)`, which would also change the
  form). Tasks where the grid does not connect start and goal use the straight
  line for that episode (`info["reward_distance"]`); measured on evaluation
  seeds 1000-1099, about 0 / 3 / 15 % of tasks on `easy` / `one_obstacle` /
  `cluttered` and 12-17 % on the held-out layouts. Smoke test (pipeline only,
  2048 steps): `ppo_smoke_geodesic_easy-one_obstacle-cluttered_seed0_20261209_235058`;
  building the three maps took about 130 s and peak memory was 7.1 GB, so
  geodesic runs go one at a time on a 16 GB laptop.
  Planned (run on 2026-12-10, see the next entry): train on `easy`, `one_obstacle`, `cluttered`,
  1 000 000 steps per seed, seeds 0, 1, 2, no sensors, (a) geodesic reward and
  (b) straight reward again (same code and current `one_obstacle.csv`, as the
  baseline). Then `compare.py` on all six layouts, evaluation seeds 1000-1099,
  against going straight and RRT-Connect. Caveat for the report: with the
  geodesic reward PPO gets the planner's map as a hint during training.
- 2026-12-10: **second split, 3 seeds, straight vs geodesic reward** (the
  plan above). Kinematic backend; train on `easy`, `one_obstacle`,
  `cluttered` (current `one_obstacle.csv`); hold out `default`,
  `narrow_passage`, `cluttered_hard`; no sensors; 1 001 472 steps per run;
  seeds 0, 1, 2; SB3 PPO defaults; env as on 2026-12-03 (`TOLERANCE` 0.05
  rad, `MAX_STEPS` 200, `GOAL_SCALE` 0.5). Code `84ba919`, no uncommitted
  changes. Folders `ppo_split2v2_easy-one_obstacle-cluttered_seed{0,1,2}_*`
  (straight reward; 1978 / 1794 / 2778 s) and
  `ppo_split2v2_geodesic_easy-one_obstacle-cluttered_seed{0,1,2}_*`
  (geodesic reward; 6621 / 4180 / 3291 s). Compared with going straight and
  RRT-Connect (15000 iterations, step 0.30 rad, 400 shortcut iterations) on
  evaluation seeds 1000-1099, all six layouts:
  `compare_20261210_080214/report.md` (code `bc83746`, clean).
  Success %, PPO straight seeds 0 / 1 / 2 | PPO geodesic seeds 0 / 1 / 2 |
  going straight | RRT-Connect:
  `easy` 68 / 42 / 85 | 94 / 88 / 61 | 95 | 100;
  `one_obstacle` 54 / 40 / 54 | 61 / 56 / 53 | 59 | 99;
  `cluttered` 11 / 10 / 17 | 19 / 18 / 15 | 29 | 91 (training layouts);
  `default` 12 / 5 / 10 | 12 / 10 / 9 | 19 | 98;
  `narrow_passage` 16 / 17 / 18 | 26 / 25 / 29 | 44 | 100;
  `cluttered_hard` 10 / 2 / 6 | 6 / 9 / 9 | 17 | 97 (held out).
  Paired sign test, geodesic vs straight reward, over the 300 (training
  seed, task) pairs per layout, counting the pairs where only one of the two
  succeeds (only geodesic / only straight, two-sided binomial p):
  `easy` 82 / 34, p < 0.001; `one_obstacle` 40 / 18, p = 0.005;
  `cluttered` 23 / 9, p = 0.020; `default` 12 / 8, p = 0.50;
  `narrow_passage` 46 / 17, p < 0.001; `cluttered_hard` 14 / 8, p = 0.29.
  Pairing seed i of one reward with seed i of the other is a convention:
  the seeds are independent training runs. Reading: the geodesic reward
  helps PPO on the training layouts and on `narrow_passage`, but on every
  layout both PPO versions stay below going straight and far below
  RRT-Connect, and most PPO failures are collisions (71-98 % of tasks on
  `cluttered` and the held-out layouts). Possible cause, not tested: without
  sensors the policy cannot see the obstacles, so it can only learn the
  training layouts. Caveat: with the geodesic reward PPO gets the planner's
  map as a hint during training.
  URSim replay, **pipeline check, not a result**:
  `paths_ppo_split2v2_geodesic_..._seed0_20261210_000612_easy_20261210_101522`
  (geodesic model seed 0, `easy`, tasks 1000-1009, deterministic policy;
  code `0ca7309` with uncommitted changes). The URSim recordings (`.mp4`)
  are not in the repository (`*.mp4` is in `.gitignore`).

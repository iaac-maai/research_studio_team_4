# Experiment protocol: RL vs RRT-Connect

Status: **draft, not yet used for any experiment.** Items marked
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

The goal tolerance (**0.05 rad per joint, TO CONFIRM**) applies to both
methods.

**Collision rules come from the backend only.** Both methods are judged
by the same `in_collision()` of the robot backend (the kinematic adapter
now, the MuJoCo `RobotSim` later), as agreed in the team rules.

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
| **train** | PPO learns here | `easy` layout (**TO CONFIRM** with the environments person) |
| **test, same layout** | new start/goal pairs on the training layout | same file(s) as train, evaluation seeds |
| **test, held-out** | layouts never seen in training (**generalisation**) | **TO CONFIRM**: at least 3 layouts |

Until `environments/` exists, the kinematic backend uses the default
layout from `roboarm/config.py`. Results from that layout are labelled
`layout=roboarm_default`.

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

1. Goal tolerance: 0.05 rad per joint?
2. RL step budget: 200 steps (4 s)?
3. Which CSV layout is "easy" and which are held out (with the environments person)?
4. Training length for the first PPO run (proposal: 200 000 steps per seed, kept short on purpose).

## Change log

- 2026-11-29: first draft.

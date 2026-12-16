# Research Context

## Setting

IAAC Barcelona, Master's in AI for Architecture and Business Innovation.
Smart Construction Research Studio — Operable Futures.
Team: Emma, Amelia and Karthik.

Working title: Learning Efficient Robot Motion Under Constraints.

The project evolved from CO-BUILD, which explored personalised
human–robot construction assistance. Following midterm feedback,
the research scope narrowed to motion planning under constraints.

## Research question

Can reinforcement learning find efficient, collision-free trajectories
for a robotic arm, and how does its performance compare with classical
motion-planning algorithms?

Extension (agreed by the team on 2026-11-30, widened with the professors
on 2026-12-01): how do both approaches cope when a person moves through the
arm's workspace, and how much does PREDICTING the person's motion help?
Motivation: drywall assembly, where the worker is usually at the robot's
destination. Industry practice (ISO/TS 15066 speed and separation
monitoring) stops the robot when a person is close, which keeps it safe but
blocks the task. We measure what safety costs (tasks finished, contact while
the arm moves, time, waiting) for each strategy. The planning algorithms are
not new (e.g. MARSHA, STAP); the contribution is the drywall use case made
measurable and repeatable.

## Scope

Agreed with the professors on 2026-12-01:

1. An arm that goes from A to B around a moving person, in simulation:
   a 2D planar arm first (static, fully known obstacles), then a SIMULATED
   person walking through the workspace.
2. Classical planning (RRT-Connect; OMPL optional) with replanning and
   safety separations (fixed, speed-dependent, directional), inspired by
   ISO/TS 15066.
3. Prediction of the person's motion from what a sensor would give (their
   past positions), used to keep the arm out of where the person is likely
   to be next.
4. Reinforcement learning compared with classical planning on the same
   tasks, scenes, seeds and metrics.
5. A path towards the lab's real robot, a UR10e: the planar model rescaled
   to the UR10e, paths converted to its 6 joints, run in URSim (the
   manufacturer's simulator) first.

Out of scope for now:
- Running anything on the real UR10e outside the lab's safety procedure
  and supervision; real-robot tests come only after URSim.
- Real human sensing (cameras, tracking) and recognising a worker's
  intentions or tasks; the simulated person's past positions stand in for
  a sensor.
- A full drywall-assembly scenario (worker tasks, board stock, wall):
  the professors asked (2026-12-02) to stay with the A-to-B task, which
  is complex enough. Drywall assembly remains the motivation only.
- Worker personalisation and construction-task modelling.

## Methodology

1. Study point navigation in 2D to understand classical planning.
2. Study a fixed planar arm and planning in configuration space.
3. Add a simulated moving person and compare reactions (ignore, stop,
   replan) and safety separations under fixed seeds.
4. Add motion prediction and measure its error against the simulated
   person's true future (horizons of 0.5 to 2 s), then its effect on the
   task metrics.
5. Build an equivalent Gymnasium environment; select and evaluate an RL
   algorithm (PPO and SAC are candidates, not confirmed choices).
6. Compare RL and classical planning using matched tasks, geometry,
   collision rules, start/goal conditions and evaluation budgets.
7. Transfer to the UR10e: same planner on a profile with the robot's
   official dimensions, 6-joint conversion with limit and singularity
   checks, execution in URSim at low speed.

Before experiments, define success, collision, timeout and failure.
Use multiple recorded seeds and distinguish training scenarios from
held-out evaluation scenarios.

Measure success rate, collision rate, contact with the person while the
arm moves, joint-space path length, tool-path length, task time including
replanning compute time, waiting time, planning or inference time, and
generalisation. Compare times only over seeds that every method finishes,
and give confidence intervals. Report RL training cost separately from
inference time. Report path-quality metrics alongside failures and
success rates.

## Current progress

In `main` (2026-12-01):
- `roboarm/`: planar arm kinematics and joint limits; obstacle and
  self-collision checking; RRT-Connect and shortcutting; pick-and-place;
  interactive visualisation; metrics, benchmarks and automated tests;
  optional OMPL adapter.
- Simulated moving person (`human.py`), reactions ignore / stop / replan
  and separations fixed / speed-dependent / directional (`human_aware.py`),
  a person who yields instead of walking into the arm, and
  `human_benchmark.py` on the six team layouts. Results over 10 seeds are
  in `roboarm/README.md`: an indication, not a conclusion.
- UR10e profile (`ROBOARM_PROFILE=ur10e`, link lengths from the
  manufacturer's DH table), conversion to 6 joints (`ur10e.py`) and a
  print-only-by-default URSim script (`ur10e_send.py`, guide in
  `roboarm/docs/ursim_ur10e.md`). Nothing has been run in URSim or on the
  robot yet.
- `roboarm_mujoco/`: MuJoCo physics version with the agreed robot
  interface; `environments/`: six layout CSVs, shared reader and
  validator; `rl/PROTOCOL.md`: RL protocol draft.

Added to `main` since (checked 2026-12-16):
- Motion prediction from past, noisy sensor readings (`prediction.py`:
  snapshot, constant velocity, Kalman filter, reachable set), scored by
  `prediction_eval.py`, and usable by the arm as a safety margin
  (`HUMAN_MARGIN_MODE = "predicted"`). A moving target on a conveyor
  (`moving_goal.py`). Results in `roboarm/README.md`.

On branch `feature/prediction-model` (2026-12-16, not yet merged into `main`):
- A "rolling" object (pushed, then slowing down) and a `slowing` formula model.
- Catching the moving tray by aiming where it is predicted to be
  (`moving_goal.py --aims now,predicted`). Over 80 runs, no measurable
  difference from aiming where it is now (sign test p = 0.36 and 1.00).
- A small **trained** model (ridge regression, NumPy only):
  `learned_prediction.py` (left/right motion) and `topview_prediction.py`
  (a worker walking straight or turning, seen from above, trained on 2,000
  simulated walks, tested on 200 unseen ones). At 2 s ahead it beats
  "keep walking straight" when the worker turns (about 0.80–0.90 m vs
  1.06–1.15 m mean error) and loses when they walk straight (0.68 vs 0.47 m).
  It is not yet used by the arm. Plain-language guides:
  `roboarm/docs/prediction.md` and `roboarm/docs/ai_prediction.md`.

A separate point-navigation implementation has not been established.
The arm implementation already exists, despite the conceptual stages above.

Not implemented:
- Using the trained prediction model in the arm's planning, and
  task-aware prediction (e.g. knowing what a worker does during drywall
  installation): future work.
- A Gymnasium environment, RL training or an RL-versus-classical evaluation.
- The person in the MuJoCo physics version.
- Any run in URSim or on the UR10e.

Existing numerical claims in technical documentation must be reproduced
before being treated as validated research results.

## Known issues

- Changing link lengths reportedly caused problems. A safe-home search was
  added in `04d837f`; whether that fixes the issue has not been
  re-verified.
- With a person who yields, robot and person wait for each other for most
  of the run (mutual deadlock): a model of what a blocked worker does is
  missing.
- The planned UR10e task flips the elbow twice (large sweeping motions);
  to be fixed before URSim.

## Next steps

Work is split by owner (see the team's prompts); Emma merges pull requests.
1. Emma: motion prediction (evaluation, then use in replanning), person "patience".
2. Amelia: UR10e profile without elbow flips, URSim on a lab PC, gripper,
   lab safety configuration.
3. Karthik: contract test, analysis of results with confidence intervals,
   Gymnasium environment for the reach task and a first PPO run.
4. Implement further research stages only after explicit team approval.

## History

Previous research is preserved in these archive branches:
- `archive/cobuild-robot-assistance-and-rl` at `262575e`.
- `archive/cobuild-camera-simulation-desktop-app` at `d18fd18`.
- `archive/cobuild-camera-worker-calibration` at `a65b504`.

No single archive contains every earlier development line.

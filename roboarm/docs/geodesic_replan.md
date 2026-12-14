# Replanning around a moving person with the heat-method geodesic

Branch `feature/geodesic-replan` (local). 10–11 Dec 2026. Planar 3-joint simulation only.

## What it does

Two new reactions (`human_aware.py`): `replan_heat` and `replan_repulsive`. They work like
`replan` (RRT-Connect): every 0.5 s the rest of the current motion is checked against the
person (0.2 m margin); if it is unsafe a new path is planned from the current pose to the
end of the motion. Only the planner changes (`geodesic_replan.py`):

* **heat**: Crane's heat method on the joint grid (0.08 rad), the person's safety zone blocked.
* **repulsive**: the same in the metric 1 + beta / gap^2 (beta = 0.08 m^2, hand-picked), so
  the path keeps away from the person instead of grazing the margin; cost-aware shortcut.

Why it can run while the person moves: of the heat method's two linear systems, only the heat
flow depends on the metric; the Poisson matrix depends only on the static free cells and is
factorised once (`HeatSolver.reweighted`). The person changes the cost and the blocked cells,
so each query refactorises one matrix. Blocked cells stay in the matrices (large cost, no
length of their own): an approximation whose paths are within 4 % of the exact grid shortest
path in the tests; if the descent gets stuck, the exact map is built (counted in the time).

Compute time is charged to the robot (`--compute-charge measured`). The one-off static map
(independent of the person) is reported apart as `prep_s` and not charged.

## Results (50 seeds, patient person: yields, backs off after 3 s; MacBook)

Figure: `results/replan_comparison_20261211.png` (`replan_figure.py`).

| scene | reaction | tasks in 90 s | task time (s) | within 0.3 m of person (s) | compute charged (s/run) |
|---|---|---|---|---|---|
| default | stop | 26/50 | 37.2 | 25.6 | 0 |
| default | replan RRT | 44/50 | 56.8 | 2.2 | 3.3 |
| default | replan heat | 40/50 | 54.6 | 1.7 | 1.8 |
| default | replan repulsive | 46/50 | 55.3 | 3.0 | 1.8 |
| one_obstacle | stop | 24/50 | 26.9 | 34.1 | 0 |
| one_obstacle | replan RRT | 50/50 | 32.1 | 3.0 | 1.6 |
| one_obstacle | replan heat | 50/50 | 42.7 | 2.9 | 14.2 |
| one_obstacle | replan repulsive | 49/50 | 41.5 | 2.4 | 12.0 |

No contact while the arm moved in any run. CSVs: `results/human_benchmark_yields_patience3_chargemeasured_d0.20_fixed_20261211_002506.csv`,
`results/human_benchmark_one_obstacle_yields_patience3_chargemeasured_d0.20_fixed_20261211_142713.csv`.

What the numbers support:
* Every replanning reaction finishes far more tasks than stopping (26 vs 40–46 and 24 vs 49–50; the Wilson intervals do not overlap) and keeps the arm near the person 10x less.
* The three planners are **not distinguishable** on task success. With the compute time
  charged as measured, runs are not exactly repeatable: the same RRT configuration gave
  42/50 and 44/50 on two runs. Differences of 2–4 tasks are noise.
* In the tight default cell the geodesic spends about half the compute of RRT. In the open
  `one_obstacle` layout it is **7–9x slower** and tasks take ~10 s longer.

## Limits found (say them)

1. **The person blocks the end of the motion.** In the default cell ~90 % of replanning
   attempts fail before any planner runs: the end pose of the move reaches over the person.
   No planner can fix that; the arm waits until the person leaves. This is why planner choice
   barely matters there.
2. **Scaling of the direct solver.** The free grid is 22 k cells in the default cell but 86 k in
   `one_obstacle`; one heat factorisation goes from 0.07 s to 4.8 s (3D fill-in). A coarser grid
   (0.12 rad: 0.37 s) or an iterative solver would help; iterative solvers lose the tiny
   far-field heat values the method needs, so this is not a free fix.
3. **Grid resolution.** In `narrow_passage` (6 seeds) RRT replanned 21 times, the geodesic once:
   the 0.08 rad grid does not see the gap.
4. **Repulsive effect is small with a moving person.** Time within 0.3 m: 3.0 vs 2.2 s (default),
   2.4 vs 3.0 s (one_obstacle). The clear static result (13.9 % -> 1.7 %, `repulsive_geodesic.md`)
   does not carry over, because most of the near time happens while the arm waits.
5. Planar 3-joint arm, one snapshot of the person per query (no prediction), beta hand-picked,
   simulation only.

## Trying to make the repulsive reaction matter: comfort replans (11 Dec 2026)

`--comfort 0.4` (`REPULSIVE_COMFORT`, default off): `replan_repulsive` also replans a motion
that is still safe but passes closer than 0.4 m to the person. 20 seeds, patient person, compute charged.

| version | scene | tasks (RRT / repulsive) | within 0.3 m, s (RRT / repulsive) | min gap, m (RRT / repulsive) |
|---|---|---|---|---|
| v1: arm holds still while computing | default | 17 / **3** | 3.9 / **0.5** | 0.24 / 0.30 |
| v1 | one_obstacle | 20 / **4** | 2.7 / **0.2** | 0.23 / 0.37 |
| v2: arm keeps moving, new path starts where the arm will be | default | 18 / 18 | 1.9 / 2.1 | 0.24 / 0.25 |
| v2 | one_obstacle | 20 / 20 | 2.4 / 2.1 | 0.24 / 0.26 |

v1's large distance gain came mostly from the arm stalling (it waited while computing, and
the person moved away), not from better paths. v2 is time-honest and costs no tasks, but only
8 of ~50 comfort replans per 5 seeds improved the path enough to be used: in about 2/3 of them
the closest point to the person is the END pose of the move itself, which no path can avoid.
So with these layouts the limit is where the arm has to go, not how it gets there.
CSVs: `results/comfort_v*_20seeds_20261211.csv`.

## Waiting away from the person (11 Dec 2026)

`--wait-retreat` (`WAIT_RETREAT`, default off): when the person blocks the end of the motion and
the arm is closer than 0.5 m (`WAIT_GAP`) to them, the geodesic reactions move the arm to the
nearest free pose 0.5 m away and wait there. 20 seeds, patient person, compute charged:

| scene | reaction | tasks | within 0.3 m (s) | compute charged (s/run) |
|---|---|---|---|---|
| default | RRT (no retreat) | 18/20 | 2.6 | 3.1 |
| default | heat + retreat | 19/20 | 2.2 | 3.7 |
| default | repulsive + retreat | 18/20 | 2.3 | 3.2 |
| one_obstacle | RRT (no retreat) | 20/20 | 2.8 | 1.4 |
| one_obstacle | heat + retreat | 18/20 | 3.3 | 25.9 |
| one_obstacle | repulsive + retreat | 19/20 | 3.6 | 23.5 |

No contact while moving in any run. The retreat does not reduce the time near the person
beyond noise, and in the open layout it doubles the geodesic's compute (each retreat is two
more grid queries). A 6-seed check had suggested 6.4 s -> 1.2 s: that was noise. Not pursued
to 50 seeds. CSVs: `results/retreat_*_20seeds_20261211.csv`.

## Conclusion of the improvement attempts

With a moving person in these layouts, the repulsive metric does not keep the arm measurably
farther away than RRT replanning: most closeness happens at the end pose of a move or while the
arm waits, which the choice of path cannot change. The repulsive result stands for a static
worker (`repulsive_geodesic.md`); for a moving one, what matters is replanning at all
(vs stopping) and, for the heat method, the size of the free grid.

## A fairer scene for the repulsive metric: a shorter worker the arm can pass over (11 Dec 2026)

`--person-height H`: the same default cell, but the person is H m tall (kneeling or crouching), so
the grasp poses stay clear and only the path over them matters. 50 seeds, patient person, compute charged:

| height | reaction | tasks | within 0.3 m (s) | compute charged (s/run) |
|---|---|---|---|---|
| 1.3 m | stop | 50/50 | 2.5 | 0 |
| 1.3 m | RRT | 50/50 | 1.5 | 1.4 |
| 1.3 m | heat | 50/50 | 1.5 | 0.6 |
| 1.3 m | repulsive | 50/50 | 1.5 | 0.6 |
| 1.5 m | stop | 42/50 | 8.0 | 0 |
| 1.5 m | RRT | 50/50 | 1.8 | 1.9 |
| 1.5 m | heat | 50/50 | 1.7 | 1.1 |
| 1.5 m | repulsive | 50/50 | 1.9 | 1.1 |

A 4-seed check had suggested repulsive 1.4 s vs RRT 2.6 s at 1.5 m: noise again. With 50 seeds the
three planners are identical on closeness; the geodesic is cheaper than RRT here (0.6–1.1 vs 1.4–1.9 s).
At 1.0 m the arm never comes near the person. The URSim demo cell (UR10e) was also tried: it is too
small (about 0.6 m between benches) for a moving worker who stays clear of both grasp poses, and the
arm cannot reach benches farther apart. CSVs: `results/human_benchmark_h1.3_*`, `results/human_benchmark_h1.5_*`.

## Demo

`human_demo.py` now takes `--person`, `--patience`, `--person-height`, `--compute-charge`.
Side-by-side GIF (default cell, seed 21, patient worker): stop never finishes in 60 s, replan with the
repulsive geodesic finishes in 40 s with no contact. RRT replanning would look much the same.

## Repeatable comparison: fixed compute charge (11 Dec 2026)

With `--compute-charge measured` the runs depend on the computer's speed (RRT gave 42/50 and
44/50 on two identical runs). With a fixed charge of 0.1 s per replanning query, two identical runs
gave identical CSVs row by row. Same 50 seeds for every reaction; the measured compute is still recorded.

| scene | stop | RRT | heat | repulsive | near the person (s): stop / RRT / heat / repulsive |
|---|---|---|---|---|---|
| walking worker, default cell | 26/50 | 47/50 | 44/50 | 47/50 | 25.6 / 2.2 / 2.0 / 2.2 |
| walking worker, one_obstacle | 24/50 | 49/50 | 48/50 | 47/50 | 34.1 / 2.8 / 2.9 / 2.5 |
| shorter worker (1.5 m) | 42/50 | 48/50 | 49/50 | 50/50 | 8.0 / 1.4 / 1.5 / 1.3 |
| shared bench (hand on B) | 10/50 | 49/50 | 49/50 | 49/50 | 38.8 / 5.3 / 5.3 / 5.3 |

Exact McNemar tests on the paired seeds: repulsive vs RRT p = 1.0, 0.63, 0.50, 1.0 (no difference
in any scene); stop vs repulsive p < 0.001, < 0.001, 0.008, < 0.001.
Figure: `results/replan_comparison_final_20261211.png`.

## Shared workbench (11 Dec 2026)

`--scene shared_bench`: a worker beside table B, outside the arm's plane; their forearm and hand
enter the plane as a small capsule (6 cm radius) on the near part of the table top, moving at
0.3–1.5 m/s with working pauses (ASSUMPTIONS). The robot places at the middle of B.
0.1 m margin, checks every 0.1 s (with 0.5 s a 1.5 m/s hand moves 0.75 m between checks and was
touched). Results above: the three replanning reactions are identical and never replan, because the
arm meets the hand only on the final straight approach, where the only possible reaction is to wait.
1 run in 50 has a contact while moving (under 0.01 s): a fast hand can enter the approach between two
checks. A real cell would need continuous monitoring or a slower final approach there.
Reference GIF: `pitch_notes/demo_shared_bench_hand_seed2.gif` (outside the repo).

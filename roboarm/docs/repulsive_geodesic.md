# Repulsive geodesic: keep away from the worker, inspired by Repulsive Shells

Branch `feature/repulsive-geodesic` (local, from `feature/heat-prefactored`). Prototype, 9 Dec 2026.

## Idea

Repulsive Shells (Sassen, Schumacher, Rumpf & Crane, ACM TOG 2024) avoids collisions by
changing how distance is measured, not by braking: near-collision states are "far away",
so the shortest path bends early. We do a much simpler version on our joint-space grid:

    cost(q) = 1 + beta / max(d(q), 2 cm)^2        (capped at 50)

d(q) is the gap between the arm at pose q and the worker's body. The geodesic planner
minimises the integral of cost along the path. beta = 0 is exactly the old planner.

* `repulsion.py`: the arm-to-person gap for every grid cell, and the cost.
* `geodesic.py`: optional `cost` for the heat method (heat flows with conductance 1/c^2,
  the unit direction is stretched to length c, then the same Poisson solve) and for Dijkstra
  (edge weight = length x mean cost: the exact answer on the grid, used as reference).
* `repulsive_experiment.py`: the experiment below. `tests/test_repulsion.py`: 10 tests.

## Experiment

Default layout, empty gripper, a crouching worker (1.2 m tall, standing still) at x = 1.1 m,
between the robot and table B: the arm must swing over them. Move from above table A to above
table B. The worker is also a hard obstacle with the usual 5 cm planning margin. Raw grid
paths (no shortcutting). "Near" = share of the motion with the arm within 30 cm of the worker.

| beta | method | near the worker | closest gap | joint path | plan time |
|---|---|---|---|---|---|
| 0 | heat | 23% | 0.07 m | 11.19 rad | 3.1 s |
| 0 | Dijkstra | 20% | 0.16 m | 11.70 rad | 8.7 s |
| 0.005 | heat | 20% | 0.07 m | 11.72 rad | 2.9 s |
| 0.02 | heat | 7% | 0.16 m | 11.88 rad | 2.9 s |
| 0.08 | heat | **4%** | 0.16 m | 11.79 rad | 3.3 s |
| 0.08 | Dijkstra | 4% | 0.16 m | 11.78 rad | 8.7 s |

The pose above B itself reaches over the worker (gap 0.16 m), so the closest gap cannot
go above that here; what changes is how long the arm stays close.

10 random worker positions (x from 1.0 to 1.5 m), heat method, beta 0 vs 0.08:

| | near the worker | closest gap (mean) | joint path (mean) | plan time |
|---|---|---|---|---|
| beta = 0 | 13.9% | 0.21 m | 11.28 rad | 3.0 s |
| beta = 0.08 | **1.7%** | **0.27 m** | 11.74 rad (+4%) | 3.6 s |

The closest gap was never worse, and larger in 6 of 10 runs.

Heat vs Dijkstra (ground truth): at beta = 0.08 the heat path's repulsive cost is within
0.2% of Dijkstra's (12.69 vs 12.67), and heat plans about 2.5x faster. The cost map adds
about 0.02 s.

Figure: `results/repulsive_sweep.png`. Data: `results/repulsive_20261209.csv`,
`results/repulsive_random_20261209.csv`. Re-run: `python repulsive_experiment.py --random 10`.

## Limits (say these out loud)

* Inspired by Repulsive Shells, not its method: we use a cost on a grid of joint angles,
  not their metric on shells.
* The worker stands still (one snapshot). A walking worker means a new cost map each
  replanning step (cheap: 0.02 s) and a new heat factorisation (a few seconds today).
* Planar 3-joint arm, 0.08 rad grid; raw grid paths zig-zag. The normal RRT-style
  shortcutting would straighten the path back towards the worker, so a cost-aware
  shortcut is needed before using this in the full pick-and-place.
* beta is hand-picked (0.08 m^2: cost 2 at 28 cm, 9 at 10 cm). Not yet in the main
  benchmark or the moving-person simulation.
* A standing worker under the arm's way blocks the pose above table B in this layout,
  which is why the experiment uses a crouching worker.

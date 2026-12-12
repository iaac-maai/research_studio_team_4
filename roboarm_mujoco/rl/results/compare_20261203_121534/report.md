# T1 reach: PPO vs RRT-Connect vs going straight

Success has a 95 % Wilson interval in [ ]. Each PPO row is one training seed. Thinking time: policy forward passes, or planning + shortcutting (wall clock). Times, paths: averages over each method's own successes, so compare them with the paired table.

## easy (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 68 [58, 76] | 68 | 8 | 24 | 0 | 1.474 | 3.464 | 0.020 |
| ppo_sensors seed 0 | 56 [46, 65] | 56 | 12 | 32 | 0 | 1.379 | 3.174 | 0.022 |
| straight | 95 [89, 98] | 95 | 5 | 0 | 0 | 1.141 | 2.786 | 0.002 |
| rrt_connect | 100 [96, 100] | 100 | 0 | 0 | 0 | 1.199 | 2.883 | 0.013 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 68 | 0.76 [0.61, 0.92] | 1.48 [1.07, 1.92] | 0.36 [0.27, 0.45] |
| ppo_sensors seed 0 | 56 | 0.33 [0.28, 0.37] | 0.89 [0.58, 1.21] | 0.19 [0.11, 0.28] |

Tasks where going straight fails (5), solved by: ppo seed 0 0, ppo_sensors seed 0 0, rrt_connect 5

## one_obstacle (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 54 [44, 63] | 54 | 32 | 14 | 0 | 1.386 | 3.286 | 0.013 |
| ppo_sensors seed 0 | 22 [15, 31] | 22 | 23 | 55 | 0 | 1.263 | 3.058 | 0.027 |
| straight | 59 [49, 68] | 59 | 41 | 0 | 0 | 1.032 | 2.508 | 0.001 |
| rrt_connect | 99 [95, 100] | 98 | 1 | 0 | 0 | 1.626 | 3.680 | 0.183 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 54 | 0.63 [0.45, 0.81] | 1.44 [0.97, 1.95] | 0.27 [0.17, 0.38] |
| ppo_sensors seed 0 | 22 | 0.51 [0.32, 0.75] | 1.83 [1.18, 2.58] | 0.23 [0.14, 0.34] |

Tasks where going straight fails (41), solved by: ppo seed 0 5, ppo_sensors seed 0 1, rrt_connect 40

## cluttered (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 11 [6, 19] | 11 | 87 | 2 | 0 | 0.873 | 2.071 | 0.005 |
| ppo_sensors seed 0 | 0 [0, 4] | 0 | 47 | 53 | 0 | - | - | 0.024 |
| straight | 29 [21, 39] | 29 | 71 | 0 | 0 | 0.933 | 2.199 | 0.001 |
| rrt_connect | 91 [84, 95] | 89 | 7 | 0 | 2 | 1.802 | 3.958 | 0.485 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 11 | 0.25 [0.16, 0.34] | 0.65 [0.38, 0.92] | 0.06 [0.00, 0.11] |
| ppo_sensors seed 0 | 0 | - | - | - |

Tasks where going straight fails (71), solved by: ppo seed 0 2, ppo_sensors seed 0 0, rrt_connect 62

## default (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 12 [7, 20] | 12 | 87 | 1 | 0 | 0.835 | 1.738 | 0.003 |
| ppo_sensors seed 0 | 0 [0, 4] | 0 | 84 | 16 | 0 | - | - | 0.010 |
| straight | 19 [13, 28] | 19 | 81 | 0 | 0 | 0.589 | 1.311 | 0.000 |
| rrt_connect | 98 [93, 99] | 83 | 2 | 0 | 0 | 2.281 | 4.816 | 0.414 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 12 | 0.37 [0.19, 0.59] | 0.81 [0.31, 1.40] | 0.17 [0.05, 0.31] |
| ppo_sensors seed 0 | 0 | - | - | - |

Tasks where going straight fails (81), solved by: ppo seed 0 1, ppo_sensors seed 0 0, rrt_connect 79

## narrow_passage (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 16 [10, 24] | 16 | 84 | 0 | 0 | 0.939 | 2.189 | 0.004 |
| ppo_sensors seed 0 | 4 [2, 10] | 4 | 36 | 60 | 0 | 1.550 | 3.990 | 0.026 |
| straight | 44 [35, 54] | 44 | 56 | 0 | 0 | 1.082 | 2.626 | 0.001 |
| rrt_connect | 100 [96, 100] | 98 | 0 | 0 | 0 | 1.704 | 3.780 | 0.216 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 16 | 0.42 [0.29, 0.58] | 0.77 [0.46, 1.14] | 0.13 [0.07, 0.19] |
| ppo_sensors seed 0 | 4 | 1.69 [0.55, 3.74] | 4.08 [2.00, 6.70] | 0.50 [0.05, 1.24] |

Tasks where going straight fails (56), solved by: ppo seed 0 3, ppo_sensors seed 0 2, rrt_connect 56

## cluttered_hard (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 10 [6, 17] | 10 | 88 | 2 | 0 | 1.018 | 2.205 | 0.004 |
| ppo_sensors seed 0 | 0 [0, 4] | 0 | 91 | 9 | 0 | - | - | 0.009 |
| straight | 17 [11, 26] | 17 | 83 | 0 | 0 | 0.809 | 1.814 | 0.001 |
| rrt_connect | 97 [92, 99] | 75 | 2 | 0 | 1 | 2.699 | 5.748 | 1.339 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 10 | 0.43 [0.26, 0.63] | 0.69 [0.43, 0.95] | 0.14 [0.06, 0.23] |
| ppo_sensors seed 0 | 0 | - | - | - |

Tasks where going straight fails (83), solved by: ppo seed 0 2, ppo_sensors seed 0 0, rrt_connect 80

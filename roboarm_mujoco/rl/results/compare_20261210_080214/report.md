# T1 reach: PPO vs RRT-Connect vs going straight

Success has a 95 % Wilson interval in [ ]. Each PPO row is one training seed. Thinking time: policy forward passes, or planning + shortcutting (wall clock). Times, paths: averages over each method's own successes, so compare them with the paired table.

## easy (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 68 [58, 76] | 68 | 8 | 24 | 0 | 1.474 | 3.464 | 0.037 |
| ppo seed 1 | 42 [33, 52] | 42 | 2 | 56 | 0 | 1.700 | 4.344 | 0.053 |
| ppo seed 2 | 85 [77, 91] | 85 | 7 | 8 | 0 | 1.459 | 3.424 | 0.029 |
| ppo_geodesic seed 0 | 94 [88, 97] | 94 | 4 | 2 | 0 | 1.477 | 3.433 | 0.027 |
| ppo_geodesic seed 1 | 88 [80, 93] | 88 | 7 | 5 | 0 | 1.433 | 3.588 | 0.028 |
| ppo_geodesic seed 2 | 61 [51, 70] | 61 | 5 | 34 | 0 | 1.390 | 3.217 | 0.040 |
| straight | 95 [89, 98] | 95 | 5 | 0 | 0 | 1.141 | 2.786 | 0.003 |
| rrt_connect | 100 [96, 100] | 100 | 0 | 0 | 0 | 1.199 | 2.883 | 0.024 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 68 | 0.76 [0.61, 0.92] | 1.48 [1.07, 1.92] | 0.36 [0.27, 0.45] |
| ppo seed 1 | 42 | 1.39 [1.01, 1.82] | 3.77 [2.79, 4.79] | 0.46 [0.29, 0.65] |
| ppo seed 2 | 85 | 0.68 [0.56, 0.81] | 1.79 [1.38, 2.24] | 0.31 [0.22, 0.42] |
| ppo_geodesic seed 0 | 94 | 0.58 [0.50, 0.67] | 1.09 [0.86, 1.35] | 0.29 [0.23, 0.36] |
| ppo_geodesic seed 1 | 88 | 0.81 [0.70, 0.93] | 2.14 [1.60, 2.74] | 0.28 [0.23, 0.34] |
| ppo_geodesic seed 2 | 61 | 0.45 [0.38, 0.52] | 1.19 [0.86, 1.54] | 0.23 [0.18, 0.30] |

Tasks where going straight fails (5), solved by: ppo seed 0 0, ppo seed 1 1, ppo seed 2 1, ppo_geodesic seed 0 2, ppo_geodesic seed 1 3, ppo_geodesic seed 2 1, rrt_connect 5

## one_obstacle (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 54 [44, 63] | 54 | 32 | 14 | 0 | 1.386 | 3.286 | 0.027 |
| ppo seed 1 | 40 [31, 50] | 40 | 25 | 35 | 0 | 1.605 | 4.131 | 0.039 |
| ppo seed 2 | 54 [44, 63] | 54 | 39 | 7 | 0 | 1.316 | 3.032 | 0.022 |
| ppo_geodesic seed 0 | 61 [51, 70] | 61 | 37 | 2 | 0 | 1.347 | 3.257 | 0.020 |
| ppo_geodesic seed 1 | 56 [46, 65] | 56 | 42 | 2 | 0 | 1.323 | 3.278 | 0.018 |
| ppo_geodesic seed 2 | 53 [43, 62] | 53 | 29 | 18 | 0 | 1.311 | 3.000 | 0.028 |
| straight | 59 [49, 68] | 59 | 41 | 0 | 0 | 1.032 | 2.508 | 0.002 |
| rrt_connect | 99 [95, 100] | 98 | 1 | 0 | 0 | 1.626 | 3.680 | 0.322 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 54 | 0.63 [0.45, 0.81] | 1.44 [0.97, 1.95] | 0.27 [0.17, 0.38] |
| ppo seed 1 | 40 | 1.31 [0.93, 1.77] | 3.78 [2.87, 4.78] | 0.43 [0.27, 0.64] |
| ppo seed 2 | 54 | 0.46 [0.37, 0.55] | 1.09 [0.76, 1.49] | 0.24 [0.12, 0.39] |
| ppo_geodesic seed 0 | 61 | 0.47 [0.38, 0.57] | 0.97 [0.73, 1.22] | 0.18 [0.13, 0.23] |
| ppo_geodesic seed 1 | 56 | 0.65 [0.47, 0.82] | 2.25 [1.62, 2.95] | 0.22 [0.13, 0.31] |
| ppo_geodesic seed 2 | 53 | 0.39 [0.33, 0.46] | 1.17 [0.83, 1.53] | 0.23 [0.16, 0.30] |

Tasks where going straight fails (41), solved by: ppo seed 0 5, ppo seed 1 3, ppo seed 2 3, ppo_geodesic seed 0 7, ppo_geodesic seed 1 4, ppo_geodesic seed 2 2, rrt_connect 40

## cluttered (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 11 [6, 19] | 11 | 87 | 2 | 0 | 0.873 | 2.071 | 0.009 |
| ppo seed 1 | 10 [6, 17] | 10 | 82 | 8 | 0 | 1.584 | 4.062 | 0.014 |
| ppo seed 2 | 17 [11, 26] | 17 | 83 | 0 | 0 | 1.187 | 2.386 | 0.007 |
| ppo_geodesic seed 0 | 19 [13, 28] | 19 | 80 | 1 | 0 | 1.171 | 2.739 | 0.009 |
| ppo_geodesic seed 1 | 18 [12, 27] | 18 | 81 | 1 | 0 | 1.066 | 2.465 | 0.008 |
| ppo_geodesic seed 2 | 15 [9, 23] | 15 | 82 | 3 | 0 | 0.828 | 1.920 | 0.010 |
| straight | 29 [21, 39] | 29 | 71 | 0 | 0 | 0.933 | 2.199 | 0.001 |
| rrt_connect | 91 [84, 95] | 89 | 7 | 0 | 2 | 1.802 | 3.958 | 1.253 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 11 | 0.25 [0.16, 0.34] | 0.65 [0.38, 0.92] | 0.06 [0.00, 0.11] |
| ppo seed 1 | 10 | 2.12 [0.93, 3.57] | 6.28 [3.27, 9.51] | 0.70 [0.14, 1.44] |
| ppo seed 2 | 15 | 0.34 [0.22, 0.50] | 0.82 [0.47, 1.22] | 0.29 [0.02, 0.74] |
| ppo_geodesic seed 0 | 17 | 0.38 [0.27, 0.52] | 1.03 [0.68, 1.40] | 0.07 [0.03, 0.12] |
| ppo_geodesic seed 1 | 18 | 0.73 [0.36, 1.31] | 1.27 [0.75, 1.99] | 0.33 [0.15, 0.62] |
| ppo_geodesic seed 2 | 15 | 0.19 [0.12, 0.28] | 0.56 [0.28, 0.90] | 0.09 [0.03, 0.16] |

Tasks where going straight fails (71), solved by: ppo seed 0 2, ppo seed 1 1, ppo seed 2 4, ppo_geodesic seed 0 6, ppo_geodesic seed 1 0, ppo_geodesic seed 2 1, rrt_connect 62

## default (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 12 [7, 20] | 12 | 87 | 1 | 0 | 0.835 | 1.738 | 0.013 |
| ppo seed 1 | 5 [2, 11] | 5 | 93 | 2 | 0 | 1.796 | 4.291 | 0.015 |
| ppo seed 2 | 10 [6, 17] | 10 | 89 | 1 | 0 | 1.122 | 2.245 | 0.012 |
| ppo_geodesic seed 0 | 12 [7, 20] | 12 | 87 | 1 | 0 | 0.738 | 1.638 | 0.011 |
| ppo_geodesic seed 1 | 10 [6, 17] | 10 | 89 | 1 | 0 | 0.592 | 1.258 | 0.010 |
| ppo_geodesic seed 2 | 9 [5, 16] | 9 | 91 | 0 | 0 | 0.760 | 1.577 | 0.011 |
| straight | 19 [13, 28] | 19 | 81 | 0 | 0 | 0.589 | 1.311 | 0.002 |
| rrt_connect | 98 [93, 99] | 83 | 2 | 0 | 0 | 2.281 | 4.816 | 1.440 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 12 | 0.37 [0.19, 0.59] | 0.81 [0.31, 1.40] | 0.17 [0.05, 0.31] |
| ppo seed 1 | 5 | 3.19 [0.56, 6.34] | 6.94 [2.04, 14.07] | 1.32 [0.17, 2.59] |
| ppo seed 2 | 10 | 0.89 [0.16, 2.01] | 2.67 [0.39, 6.27] | 0.46 [0.03, 1.08] |
| ppo_geodesic seed 0 | 12 | 0.40 [0.18, 0.78] | 0.92 [0.38, 1.69] | 0.17 [0.06, 0.37] |
| ppo_geodesic seed 1 | 10 | 0.38 [0.29, 0.47] | 0.91 [0.49, 1.50] | 0.21 [0.13, 0.28] |
| ppo_geodesic seed 2 | 9 | 0.28 [0.12, 0.44] | 0.73 [0.41, 1.09] | 0.13 [0.02, 0.23] |

Tasks where going straight fails (81), solved by: ppo seed 0 1, ppo seed 1 0, ppo seed 2 1, ppo_geodesic seed 0 0, ppo_geodesic seed 1 0, ppo_geodesic seed 2 1, rrt_connect 79

## narrow_passage (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 16 [10, 24] | 16 | 84 | 0 | 0 | 0.939 | 2.189 | 0.015 |
| ppo seed 1 | 17 [11, 26] | 17 | 74 | 9 | 0 | 1.638 | 4.043 | 0.031 |
| ppo seed 2 | 18 [12, 27] | 18 | 81 | 1 | 0 | 1.116 | 2.299 | 0.016 |
| ppo_geodesic seed 0 | 26 [18, 35] | 26 | 72 | 2 | 0 | 1.222 | 2.912 | 0.023 |
| ppo_geodesic seed 1 | 25 [18, 34] | 25 | 75 | 0 | 0 | 1.239 | 3.121 | 0.021 |
| ppo_geodesic seed 2 | 29 [21, 39] | 29 | 71 | 0 | 0 | 1.186 | 2.632 | 0.023 |
| straight | 44 [35, 54] | 44 | 56 | 0 | 0 | 1.082 | 2.626 | 0.003 |
| rrt_connect | 100 [96, 100] | 98 | 0 | 0 | 0 | 1.704 | 3.780 | 0.531 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 16 | 0.42 [0.29, 0.58] | 0.77 [0.46, 1.14] | 0.13 [0.07, 0.19] |
| ppo seed 1 | 17 | 1.24 [0.48, 2.16] | 3.44 [1.93, 5.14] | 0.50 [0.14, 0.93] |
| ppo seed 2 | 18 | 0.33 [0.26, 0.41] | 1.00 [0.59, 1.43] | 0.24 [0.11, 0.39] |
| ppo_geodesic seed 0 | 26 | 0.54 [0.40, 0.74] | 1.32 [0.89, 1.82] | 0.24 [0.15, 0.36] |
| ppo_geodesic seed 1 | 25 | 0.67 [0.51, 0.85] | 3.02 [1.77, 4.62] | 0.21 [0.14, 0.29] |
| ppo_geodesic seed 2 | 29 | 0.32 [0.24, 0.41] | 0.68 [0.39, 0.99] | 0.16 [0.10, 0.23] |

Tasks where going straight fails (56), solved by: ppo seed 0 3, ppo seed 1 1, ppo seed 2 2, ppo_geodesic seed 0 4, ppo_geodesic seed 1 2, ppo_geodesic seed 2 6, rrt_connect 56

## cluttered_hard (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 10 [6, 17] | 10 | 88 | 2 | 0 | 1.018 | 2.205 | 0.008 |
| ppo seed 1 | 2 [1, 7] | 2 | 98 | 0 | 0 | 0.610 | 1.642 | 0.005 |
| ppo seed 2 | 6 [3, 12] | 6 | 93 | 1 | 0 | 0.953 | 2.095 | 0.006 |
| ppo_geodesic seed 0 | 6 [3, 12] | 6 | 93 | 1 | 0 | 0.813 | 1.815 | 0.005 |
| ppo_geodesic seed 1 | 9 [5, 16] | 9 | 91 | 0 | 0 | 0.840 | 2.165 | 0.005 |
| ppo_geodesic seed 2 | 9 [5, 16] | 9 | 91 | 0 | 0 | 0.998 | 2.092 | 0.006 |
| straight | 17 [11, 26] | 17 | 83 | 0 | 0 | 0.809 | 1.814 | 0.001 |
| rrt_connect | 97 [92, 99] | 75 | 2 | 0 | 1 | 2.699 | 5.748 | 2.886 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 10 | 0.43 [0.26, 0.63] | 0.69 [0.43, 0.95] | 0.14 [0.06, 0.23] |
| ppo seed 1 | 2 | 0.61 [0.54, 0.67] | 2.26 [1.48, 3.04] | 0.10 [0.04, 0.16] |
| ppo seed 2 | 6 | 0.58 [0.25, 0.94] | 1.41 [0.63, 2.29] | 0.22 [-0.02, 0.57] |
| ppo_geodesic seed 0 | 6 | 0.20 [0.15, 0.25] | 0.59 [0.31, 0.90] | 0.07 [0.01, 0.15] |
| ppo_geodesic seed 1 | 9 | 0.67 [0.34, 1.03] | 1.98 [0.64, 3.96] | 0.10 [0.02, 0.18] |
| ppo_geodesic seed 2 | 9 | 0.23 [0.13, 0.35] | 0.43 [0.19, 0.67] | 0.09 [0.02, 0.16] |

Tasks where going straight fails (83), solved by: ppo seed 0 2, ppo seed 1 0, ppo seed 2 1, ppo_geodesic seed 0 1, ppo_geodesic seed 1 2, ppo_geodesic seed 2 1, rrt_connect 80

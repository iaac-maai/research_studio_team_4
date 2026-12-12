# T1 reach: PPO vs RRT-Connect vs going straight

Success has a 95 % Wilson interval in [ ]. Each PPO row is one training seed. Thinking time: policy forward passes, or planning + shortcutting (wall clock). Times, paths: averages over each method's own successes, so compare them with the paired table.

## easy (training layout)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 94 [88, 97] | 94 | 6 | 0 | 0 | 1.143 | 2.954 | 0.011 |
| ppo seed 1 | 92 [85, 96] | 92 | 8 | 0 | 0 | 1.172 | 2.963 | 0.011 |
| ppo seed 2 | 89 [81, 94] | 89 | 7 | 4 | 0 | 1.173 | 2.976 | 0.012 |
| straight | 95 [89, 98] | 95 | 5 | 0 | 0 | 1.141 | 2.786 | 0.002 |
| rrt_connect | 100 [96, 100] | 100 | 0 | 0 | 0 | 1.199 | 2.883 | 0.014 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 94 | 0.19 [0.17, 0.22] | 0.62 [0.41, 0.86] | 0.00 [-0.00, 0.01] |
| ppo seed 1 | 92 | 0.19 [0.17, 0.22] | 0.79 [0.55, 1.04] | 0.03 [0.01, 0.07] |
| ppo seed 2 | 89 | 0.19 [0.16, 0.22] | 0.63 [0.43, 0.85] | 0.02 [0.01, 0.04] |

Tasks where going straight fails (5), solved by: ppo seed 0 0, ppo seed 1 0, ppo seed 2 0, rrt_connect 5

## one_obstacle (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 64 [54, 73] | 64 | 36 | 0 | 0 | 1.067 | 2.684 | 0.008 |
| ppo seed 1 | 62 [52, 71] | 62 | 38 | 0 | 0 | 1.063 | 2.679 | 0.008 |
| ppo seed 2 | 64 [54, 73] | 64 | 36 | 0 | 0 | 1.083 | 2.694 | 0.008 |
| straight | 64 [54, 73] | 64 | 36 | 0 | 0 | 1.062 | 2.551 | 0.001 |
| rrt_connect | 99 [95, 100] | 99 | 1 | 0 | 0 | 1.578 | 3.588 | 0.226 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 64 | 0.17 [0.14, 0.20] | 0.86 [0.61, 1.13] | 0.00 [-0.01, 0.01] |
| ppo seed 1 | 62 | 0.16 [0.13, 0.20] | 0.97 [0.68, 1.26] | 0.00 [-0.01, 0.01] |
| ppo seed 2 | 64 | 0.16 [0.14, 0.19] | 0.75 [0.53, 0.99] | 0.02 [0.01, 0.04] |

Tasks where going straight fails (36), solved by: ppo seed 0 2, ppo seed 1 2, ppo seed 2 2, rrt_connect 35

## cluttered (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 18 [12, 27] | 18 | 82 | 0 | 0 | 0.698 | 1.768 | 0.003 |
| ppo seed 1 | 18 [12, 27] | 18 | 82 | 0 | 0 | 0.674 | 1.707 | 0.003 |
| ppo seed 2 | 19 [13, 28] | 19 | 80 | 1 | 0 | 0.840 | 2.000 | 0.004 |
| straight | 29 [21, 39] | 29 | 71 | 0 | 0 | 0.933 | 2.199 | 0.001 |
| rrt_connect | 91 [84, 95] | 89 | 7 | 0 | 2 | 1.802 | 3.958 | 0.491 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 17 | 0.10 [0.06, 0.13] | 0.42 [0.17, 0.70] | -0.02 [-0.05, 0.01] |
| ppo seed 1 | 18 | 0.09 [0.06, 0.12] | 0.49 [0.25, 0.75] | -0.02 [-0.06, 0.03] |
| ppo seed 2 | 18 | 0.11 [0.08, 0.14] | 0.52 [0.29, 0.76] | 0.00 [-0.03, 0.03] |

Tasks where going straight fails (71), solved by: ppo seed 0 3, ppo seed 1 3, ppo seed 2 3, rrt_connect 62

## default (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 10 [6, 17] | 10 | 90 | 0 | 0 | 0.450 | 1.055 | 0.002 |
| ppo seed 1 | 15 [9, 23] | 15 | 85 | 0 | 0 | 0.568 | 1.284 | 0.002 |
| ppo seed 2 | 15 [9, 23] | 15 | 85 | 0 | 0 | 0.792 | 1.266 | 0.003 |
| straight | 19 [13, 28] | 19 | 81 | 0 | 0 | 0.589 | 1.311 | 0.000 |
| rrt_connect | 98 [93, 99] | 83 | 2 | 0 | 0 | 2.281 | 4.816 | 0.417 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 10 | 0.08 [0.05, 0.12] | 0.36 [0.09, 0.79] | 0.01 [0.00, 0.02] |
| ppo seed 1 | 15 | 0.06 [0.04, 0.08] | 0.22 [0.07, 0.41] | -0.01 [-0.01, -0.00] |
| ppo seed 2 | 15 | 0.06 [0.04, 0.09] | 0.11 [-0.01, 0.27] | 0.23 [-0.00, 0.68] |

Tasks where going straight fails (81), solved by: ppo seed 0 0, ppo seed 1 0, ppo seed 2 0, rrt_connect 79

## narrow_passage (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 26 [18, 35] | 26 | 74 | 0 | 0 | 0.964 | 2.373 | 0.005 |
| ppo seed 1 | 27 [19, 36] | 27 | 73 | 0 | 0 | 0.859 | 2.087 | 0.004 |
| ppo seed 2 | 28 [20, 37] | 28 | 72 | 0 | 0 | 0.904 | 2.228 | 0.004 |
| straight | 44 [35, 54] | 44 | 56 | 0 | 0 | 1.082 | 2.626 | 0.001 |
| rrt_connect | 100 [96, 100] | 98 | 0 | 0 | 0 | 1.704 | 3.780 | 0.216 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 26 | 0.16 [0.11, 0.21] | 0.51 [0.27, 0.78] | -0.03 [-0.06, -0.01] |
| ppo seed 1 | 27 | 0.12 [0.08, 0.16] | 0.45 [0.21, 0.74] | -0.03 [-0.06, -0.01] |
| ppo seed 2 | 28 | 0.11 [0.08, 0.15] | 0.42 [0.20, 0.66] | -0.02 [-0.05, -0.00] |

Tasks where going straight fails (56), solved by: ppo seed 0 6, ppo seed 1 5, ppo seed 2 5, rrt_connect 56

## cluttered_hard (never seen in training)

| method | success % | within 200 steps % | collision | timeout | no path found | moving time (s) | joint path (rad) | thinking time, all tasks (s) |
|---|---|---|---|---|---|---|---|---|
| ppo seed 0 | 12 [7, 20] | 12 | 88 | 0 | 0 | 0.787 | 1.793 | 0.002 |
| ppo seed 1 | 10 [6, 17] | 10 | 90 | 0 | 0 | 0.726 | 1.640 | 0.003 |
| ppo seed 2 | 9 [5, 16] | 9 | 91 | 0 | 0 | 0.698 | 1.432 | 0.003 |
| straight | 17 [11, 26] | 17 | 83 | 0 | 0 | 0.809 | 1.814 | 0.000 |
| rrt_connect | 97 [92, 99] | 75 | 2 | 0 | 1 | 2.699 | 5.748 | 1.331 |

Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):

| PPO seed | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) | moving time, PPO minus RRT (s) |
|---|---|---|---|---|
| ppo seed 0 | 12 | 0.12 [0.05, 0.20] | 0.40 [0.09, 0.78] | -0.03 [-0.08, 0.01] |
| ppo seed 1 | 10 | 0.08 [0.04, 0.12] | 0.36 [0.08, 0.76] | -0.03 [-0.07, 0.00] |
| ppo seed 2 | 9 | 0.08 [0.05, 0.12] | 0.36 [0.14, 0.58] | 0.06 [0.01, 0.12] |

Tasks where going straight fails (83), solved by: ppo seed 0 2, ppo seed 1 2, ppo seed 2 1, rrt_connect 80

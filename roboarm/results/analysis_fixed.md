# Benchmark analysis

Numbers in [ ] are 95 % bootstrap intervals over seeds (Wilson where the column says so). Total time = simulated task time + real replanning computing time.

Notes:
- 30 runs in human_benchmark_d0.20.csv are repeated in human_benchmark_d0.20_fixed_20261130_115825.csv; counted once, using the newer file.
- 10 runs in human_benchmark_d0.20_fixed_20261130_115825.csv are repeated in human_benchmark_d0.20_speed_20261130_115904.csv; counted once, using the newer file.
- 10 runs in human_benchmark_d0.20_speed_20261130_115904.csv are repeated in human_benchmark_d0.20_directional_20261130_120901.csv; counted once, using the newer file.
- human_benchmark_one_obstacle_d0.20_fixed_20261130_130144.csv has no runs, so it says nothing about any strategy (human_benchmark.py skips a seed when its first plan fails).
- human_benchmark_one_obstacle_d0.20_speed_20261130_130149.csv has no runs, so it says nothing about any strategy (human_benchmark.py skips a seed when its first plan fails).
- human_benchmark_one_obstacle_d0.20_directional_20261130_130154.csv has no runs, so it says nothing about any strategy (human_benchmark.py skips a seed when its first plan fails).
- 10 runs in human_benchmark_easy_d0.20_fixed_20261130_130157.csv are repeated in human_benchmark_easy_d0.20_speed_20261130_130216.csv; counted once, using the newer file.
- 10 runs in human_benchmark_easy_d0.20_speed_20261130_130216.csv are repeated in human_benchmark_easy_d0.20_directional_20261130_130237.csv; counted once, using the newer file.
- 10 runs in human_benchmark_cluttered_d0.20_fixed_20261130_130232.csv are repeated in human_benchmark_cluttered_d0.20_speed_20261130_130322.csv; counted once, using the newer file.
- 10 runs in human_benchmark_cluttered_d0.20_speed_20261130_130322.csv are repeated in human_benchmark_cluttered_d0.20_directional_20261130_130414.csv; counted once, using the newer file.
- 10 runs in human_benchmark_default_d0.20_fixed_20261130_130255.csv are repeated in human_benchmark_default_d0.20_speed_20261130_130432.csv; counted once, using the newer file.
- 10 runs in human_benchmark_default_d0.20_speed_20261130_130432.csv are repeated in human_benchmark_default_d0.20_directional_20261130_130549.csv; counted once, using the newer file.
- 10 runs in human_benchmark_narrow_passage_d0.20_fixed_20261130_130329.csv are repeated in human_benchmark_narrow_passage_d0.20_speed_20261130_130558.csv; counted once, using the newer file.
- 10 runs in human_benchmark_narrow_passage_d0.20_speed_20261130_130558.csv are repeated in human_benchmark_narrow_passage_d0.20_directional_20261130_130813.csv; counted once, using the newer file.
- 10 runs in human_benchmark_cluttered_hard_d0.20_fixed_20261130_130916.csv are repeated in human_benchmark_cluttered_hard_d0.20_speed_20261130_132003.csv; counted once, using the newer file.
- 10 runs in human_benchmark_cluttered_hard_d0.20_speed_20261130_132003.csv are repeated in human_benchmark_cluttered_hard_d0.20_directional_20261130_132841.csv; counted once, using the newer file.
- 10 runs in human_benchmark_yields_d0.20_fixed_20261130_133608.csv are repeated in human_benchmark_yields_d0.20_directional_20261130_133614.csv; counted once, using the newer file.

## Layout cluttered, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.43 [1.75, 3.21] | 20.6 [20.1, 21.1] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 0 [0, 0] | 0.00 [0.00, 0.00] | 43.3 [36.5, 50.5] (n=10) |
| stop/fixed | 10 | 20 [0, 50] | 20 [6, 51] | 20 [0, 50] | 0 [0, 0] | 0.00 [0.00, 0.00] | 37.2 [29.3, 45.1] (n=2) |

Paired comparison: 2 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 20.1 [19.9, 20.3] | reference | reference |
| replan/fixed | 41.9 [37.7, 46.0] | 21.8 [17.4, 26.1] | -1.47 [-2.30, -0.63] |
| stop/fixed | 37.2 [29.3, 45.1] | 17.1 [8.9, 25.2] | -1.47 [-2.30, -0.63] |

Warning: fewer than 5 shared seeds. Treat this as a hint, not a result.

## Layout cluttered_hard, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.26 [1.40, 3.15] | 28.0 [27.3, 28.6] (n=10) |
| replan/fixed | 10 | 80 [50, 100] | 80 [49, 94] | 30 [0, 60] | 10 [0, 30] | 0.01 [0.00, 0.02] | 97.3 [77.4, 116.0] (n=8) |
| stop/fixed | 10 | 50 [20, 80] | 50 [24, 76] | 50 [20, 80] | 0 [0, 0] | 0.00 [0.00, 0.00] | 50.6 [40.6, 60.6] (n=5) |

Paired comparison: 5 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 27.4 [26.5, 28.2] | reference | reference |
| replan/fixed | 102.3 [83.8, 123.5] | 74.9 [56.1, 96.1] | -2.29 [-3.25, -1.33] |
| stop/fixed | 50.6 [40.6, 60.6] | 23.2 [13.0, 33.5] | -2.29 [-3.25, -1.33] |

## Layout config, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.47 [1.44, 3.71] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 20 [0, 50] | 0.02 [0.00, 0.04] | 60.5 [54.3, 66.6] (n=10) |
| stop/fixed | 10 | 40 [10, 70] | 40 [17, 69] | 40 [10, 70] | 0 [0, 0] | 0.00 [0.00, 0.00] | 49.2 [41.9, 56.0] (n=4) |

Paired comparison: 4 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 31.1 [29.5, 32.7] | reference | reference |
| replan/fixed | 56.7 [46.6, 67.8] | 25.6 [13.9, 37.2] | -1.63 [-2.78, -0.61] |
| stop/fixed | 49.2 [41.9, 56.0] | 18.2 [9.8, 26.5] | -1.65 [-2.78, -0.66] |

Warning: fewer than 5 shared seeds. Treat this as a hint, not a result.

## Layout config, person oblivious, distance 0.3000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.47 [1.44, 3.71] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 70 [40, 100] | 70 [40, 89] | 40 [10, 70] | 20 [0, 50] | 0.01 [0.00, 0.03] | 79.6 [67.9, 90.3] (n=7) |
| stop/fixed | 10 | 0 [0, 0] | 0 [0, 28] | 0 [0, 0] | 0 [0, 0] | 0.00 [0.00, 0.00] | - (n=0) |

Paired comparison: not possible, no seed was finished by all strategies (stop/fixed never finished). Use --strategies to compare fewer.

## Layout config, person yields, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 80 [50, 100] | 1.69 [0.73, 2.79] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 0 [0, 0] | 0 [0, 28] | 0 [0, 0] | 0 [0, 0] | 0.00 [0.00, 0.00] | - (n=0) |
| stop/fixed | 10 | 10 [0, 30] | 10 [2, 40] | 10 [0, 30] | 0 [0, 0] | 0.00 [0.00, 0.00] | 32.6 [too few runs] (n=1) |

Paired comparison: not possible, no seed was finished by all strategies (replan/fixed never finished). Use --strategies to compare fewer.

## Layout default, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 80 [50, 100] | 1.64 [0.87, 2.41] | 31.6 [30.2, 32.9] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 20 [0, 50] | 0.03 [0.00, 0.07] | 62.5 [53.9, 71.5] (n=10) |
| stop/fixed | 10 | 60 [30, 90] | 60 [31, 83] | 60 [30, 90] | 0 [0, 0] | 0.00 [0.00, 0.00] | 46.7 [41.3, 52.8] (n=6) |

Paired comparison: 6 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 30.9 [29.2, 32.7] | reference | reference |
| replan/fixed | 56.6 [50.3, 63.4] | 25.7 [18.2, 33.9] | -0.93 [-1.69, -0.21] |
| stop/fixed | 46.7 [41.2, 52.6] | 15.8 [9.1, 23.3] | -0.94 [-1.69, -0.22] |

## Layout easy, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 90 [70, 100] | 2.35 [1.39, 3.33] | 15.7 [15.2, 16.1] (n=10) |
| replan/fixed | 10 | 60 [30, 90] | 60 [31, 83] | 60 [30, 90] | 10 [0, 30] | 0.01 [0.00, 0.04] | 24.9 [21.5, 28.8] (n=6) |
| stop/fixed | 10 | 40 [10, 70] | 40 [17, 69] | 40 [10, 70] | 0 [0, 0] | 0.00 [0.00, 0.00] | 22.3 [18.9, 26.4] (n=4) |

Paired comparison: 4 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 15.1 [15.1, 15.1] | reference | reference |
| replan/fixed | 24.2 [21.3, 29.9] | 9.2 [6.2, 14.8] | -1.51 [-2.50, -0.69] |
| stop/fixed | 22.3 [18.9, 26.4] | 7.2 [3.8, 11.4] | -1.51 [-2.50, -0.69] |

Warning: fewer than 5 shared seeds. Treat this as a hint, not a result.

## Layout narrow_passage, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.22 [1.35, 3.15] | 28.4 [27.4, 29.6] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 80 [50, 100] | 20 [0, 50] | 0.01 [0.00, 0.02] | 63.5 [54.9, 73.6] (n=10) |
| stop/fixed | 10 | 40 [10, 70] | 40 [17, 69] | 40 [10, 70] | 0 [0, 0] | 0.00 [0.00, 0.00] | 48.6 [39.7, 59.7] (n=4) |

Paired comparison: 4 seeds finished by all 3 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 29.6 [27.8, 31.8] | reference | reference |
| replan/fixed | 63.3 [51.1, 81.8] | 33.7 [20.1, 52.6] | -2.52 [-3.88, -1.17] |
| stop/fixed | 48.6 [39.7, 59.7] | 19.0 [11.2, 28.1] | -2.55 [-3.92, -1.18] |

Warning: fewer than 5 shared seeds. Treat this as a hint, not a result.

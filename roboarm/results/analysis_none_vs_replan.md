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

Paired comparison: 10 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 20.6 [20.1, 21.1] | reference | reference |
| replan/fixed | 43.3 [36.5, 50.6] | 22.7 [16.2, 29.6] | -2.43 [-3.22, -1.73] |

## Layout cluttered_hard, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.26 [1.40, 3.15] | 28.0 [27.3, 28.6] (n=10) |
| replan/fixed | 10 | 80 [50, 100] | 80 [49, 94] | 30 [0, 60] | 10 [0, 30] | 0.01 [0.00, 0.02] | 97.3 [77.4, 116.0] (n=8) |

Paired comparison: 8 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 27.9 [27.1, 28.7] | reference | reference |
| replan/fixed | 97.3 [77.1, 115.7] | 69.3 [49.4, 87.8] | -1.75 [-2.58, -0.98] |

## Layout config, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.47 [1.44, 3.71] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 20 [0, 50] | 0.02 [0.00, 0.04] | 60.5 [54.3, 66.6] (n=10) |

Paired comparison: 10 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 30.7 [29.6, 31.7] | reference | reference |
| replan/fixed | 60.5 [54.2, 66.6] | 29.8 [22.9, 36.3] | -2.45 [-3.65, -1.42] |

## Layout config, person oblivious, distance 0.3000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.47 [1.44, 3.71] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 70 [40, 100] | 70 [40, 89] | 40 [10, 70] | 20 [0, 50] | 0.01 [0.00, 0.03] | 79.6 [67.9, 90.3] (n=7) |

Paired comparison: 7 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 30.9 [29.4, 32.2] | reference | reference |
| replan/fixed | 79.6 [67.8, 90.3] | 48.6 [35.9, 60.5] | -2.08 [-3.02, -1.15] |

## Layout config, person yields, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 80 [50, 100] | 1.69 [0.73, 2.79] | 30.7 [29.6, 31.7] (n=10) |
| replan/fixed | 10 | 0 [0, 0] | 0 [0, 28] | 0 [0, 0] | 0 [0, 0] | 0.00 [0.00, 0.00] | - (n=0) |

Paired comparison: not possible, no seed was finished by all strategies (replan/fixed never finished). Use --strategies to compare fewer.

## Layout default, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 80 [50, 100] | 1.64 [0.87, 2.41] | 31.6 [30.2, 32.9] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 20 [0, 50] | 0.03 [0.00, 0.07] | 62.5 [53.9, 71.5] (n=10) |

Paired comparison: 10 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 31.6 [30.2, 32.9] | reference | reference |
| replan/fixed | 62.5 [53.8, 71.6] | 30.9 [21.8, 40.3] | -1.61 [-2.35, -0.86] |

## Layout easy, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 90 [70, 100] | 2.35 [1.39, 3.33] | 15.7 [15.2, 16.1] (n=10) |
| replan/fixed | 10 | 60 [30, 90] | 60 [31, 83] | 60 [30, 90] | 10 [0, 30] | 0.01 [0.00, 0.04] | 24.9 [21.5, 28.8] (n=6) |

Paired comparison: 6 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 15.1 [15.1, 15.1] | reference | reference |
| replan/fixed | 24.9 [21.5, 28.8] | 9.8 [6.4, 13.8] | -1.19 [-1.97, -0.46] |

## Layout narrow_passage, person oblivious, distance 0.2000 m

| strategy | runs | success % | success % (Wilson) | success % with total time <= 90 s | runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |
|---|---|---|---|---|---|---|---|
| none | 10 | 100 [100, 100] | 100 [72, 100] | 100 [100, 100] | 100 [100, 100] | 2.22 [1.35, 3.15] | 28.4 [27.4, 29.6] (n=10) |
| replan/fixed | 10 | 100 [100, 100] | 100 [72, 100] | 80 [50, 100] | 20 [0, 50] | 0.01 [0.00, 0.02] | 63.5 [54.9, 73.6] (n=10) |

Paired comparison: 10 seeds finished by all 2 strategies

| strategy | total time (s) | total time minus none (s) | contact while moving minus none (s) |
|---|---|---|---|
| none | 28.4 [27.4, 29.6] | reference | reference |
| replan/fixed | 63.5 [54.8, 73.5] | 35.1 [26.0, 45.2] | -2.21 [-3.12, -1.35] |

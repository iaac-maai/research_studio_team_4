# Stop vs replan with the same resume threshold (2026-12-12)

Question: is replanning better than stopping, or is the stop baseline just
handicapped? By default `stop` halts below 0.20 m and **resumes only above
0.40 m** (`human_benchmark.py` sets `RESUME_DISTANCE = distance + 0.2`), while
`replan` works with a 0.20 m margin. Here `stop` resumes at **0.25 m** (a
0.05 m hysteresis), everything else unchanged.

Simulation only: kinematic 2D 3R arm, RRT-Connect, default scene
(`config.py`), random-walk person who **yields** (waits 0.3 m from the arm)
with **3 s patience** (then backs off for 2 s), fixed separation 0.20 m,
checks every 0.5 s, step 1/30 s, timeout 90 s, seeds 1-50 (planner seed =
person seed = k). Code: `main` at `ca3962b`, unchanged. Windows 11 laptop,
Python 3.12.

## Results

| reaction | finished (95 % Wilson) | task time, finished runs (s) | contact while arm moves | any contact | arm waiting (s) | person waiting (s) | person back-offs |
|---|---|---|---|---|---|---|---|
| replan | 44/50 (76-94 %) | 53.4 | 0/50 | 0/50 | 27.1 | 9.9 | 2.8 |
| stop, resume 0.40 m (default) | 26/50 (39-65 %) | 37.2 | 0/50 | 0/50 | 35.2 | 26.3 | 6.4 |
| **stop, resume 0.25 m** | **37/50 (60-84 %)** | **36.8** | 0/50 | 0/50 | 21.8 | 16.5 | 4.2 |

Paired by seed (exact McNemar on the seeds where only one finishes; sign test
on task time over the seeds both finish):

| comparison | only replan finished | only stop finished | p | both finished | replan minus stop, task time | replan faster |
|---|---|---|---|---|---|---|
| replan vs stop 0.40 | 19 | 1 | < 0.001 | 25 | +16.6 s | 1/25 |
| replan vs stop 0.25 | 10 | 3 | 0.09 | 34 | +16.6 s | 0/34 (p < 0.001) |

Failed seeds: stop 0.25: 3, 7, 15, 16, 19, 26, 27, 29, 39, 41, 44, 45, 50.
Replan: 3, 7, 24, 26, 28, 49.

## Reading

- Most of replan's advantage in finished tasks came from the stop baseline's
  higher resume threshold. With 0.25 m, stop finishes 37/50 instead of 26/50.
  Replan still finishes more (44 vs 37), but with 50 seeds the difference is
  **not significant** (p = 0.09).
- When both finish, **stop is faster on every seed** (about 17 s, 34/34).
  Replan spends more time in total: most of its replanning attempts fail and
  it waits too (the README already notes this for 10 seeds).
- Both keep **zero contact** with this person, and the person waits less with
  replan (9.9 s vs 16.5 s).
- So the claim "replanning finishes more tasks than stopping" needs the
  qualifier "against a stop baseline that resumes at 0.40 m". Against a fair
  baseline it is a trade-off: replan finishes somewhat more tasks, stop
  finishes them faster.

Limits: one scene, one walking region, a simulated person, 2D, 50 seeds.
A 0.05 m hysteresis was not tested for flicker on a real robot. Other resume
values (0.20, 0.30 m) were not run.

## Reproduction

The `stop` rows come from
`human_benchmark_yields_patience3_d0.20_fixed_stopresume0.25_20261212_144251.csv`.
`human_benchmark.py` has no option for the resume distance, so it was run
through this wrapper (saved as `run_bench.py`, run from `roboarm/`), which
leaves the benchmark code untouched:

```python
import sys
sys.path.insert(0, ".")
import config as cfg
import human_benchmark as hb

argv = sys.argv[1:]
resume = None
if argv[:1] == ["--resume"]:
    resume, argv = float(argv[1]), argv[2:]
if resume is not None:
    original = hb.run_policy
    def run_policy(*a, **kw):
        cfg.RESUME_DISTANCE = resume          # main() sets distance + 0.2; replace it before every run
        return original(*a, **kw)
    hb.run_policy = run_policy
raise SystemExit(hb.main(argv))
```

    python run_bench.py --resume 0.25 --runs 50 --person yields --patience 3 --policies stop

The `replan` and `stop 0.40` rows are Emma's 50-seed run from PR #26
(`human_benchmark_yields_patience3_d0.20_fixed_20261202_174445.csv`, branch
`feature/stats`). They were re-run here with the same command
(`python human_benchmark.py --runs 50 --person yields --patience 3`) and
gave identical rows except the real computing time. The same holds for the
oblivious-person run (`human_benchmark.py --runs 50`, PR #26 file
`human_benchmark_d0.20_fixed_20261202_174356.csv`): identical rows.

Side-by-side video (not in git: `*.gif` is in `.gitignore`):
`stop_vs_replan_yields_seed19.gif`, seed 19, stop with the **default** 0.40 m
resume, 60 s. Recorded with `human_demo.py --policy stop|replan --seed 19
--human-seed 19 --duration 60 --fps 8 --scale 0.45 --frames-dir ...`, with
`config.HUMAN_BEHAVIOUR = "yields"` and `HUMAN_PATIENCE = 3.0` set first, and
the two frame folders joined side by side with Pillow. On seed 19 stop with
0.25 m resume also fails, so the picture holds for both stop variants.

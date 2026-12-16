"""
prediction_eval.py - how good is each prediction model? (prediction.py)

For every seed k a simulated person walks with the --pattern (seed k; "random"
by default, or "walk": the regular back-and-forth patrol)
and a sensor observes them (noise seed k). Every --step seconds from --start to
--duration, each model predicts the person's position --horizons seconds ahead
from past observations only; the prediction is compared with where the person
really was.

    python prediction_eval.py                       # seeds 1-10, horizons 0.5 1 2 s
    python prediction_eval.py --runs 50 --horizons 0.5 1
    python prediction_eval.py --pattern walk         # a regular, more predictable person

Per model and horizon it reports:
  error (m)      |predicted - true| position of the body centre: mean and 95th percentile
  coverage (%)   how often the true position lies inside mean +- k * sigma
                 (k = PREDICTION_SIGMAS); below ~95 % the occupancy is not safe
  zone width (m) width of the predicted occupancy (body + 2 k sigma): how much
                 space the robot would have to avoid
Saves one row per prediction to a NEW file: results/prediction_eval_<date>_<time>.csv
"""
import argparse
import csv
import datetime
import os

import numpy as np

import config as cfg
import prediction as P
from human import default_human

FIELDS = ["pattern", "seed", "t_s", "model", "horizon_s", "predicted_x_m", "true_x_m", "error_m", "sigma_m",
          "covered", "zone_width_m"]


def evaluate(seeds, horizons, start, duration, step, k, pattern="random"):
    rows = []
    for seed in seeds:
        person = default_human(pattern, seed=seed, behaviour="oblivious")
        sensor = P.Sensor(rng=np.random.default_rng(seed))
        for t in np.arange(start, duration + 1e-9, step):
            times, xs = sensor.observe(person, t)        # past observations only
            for model in P.MODELS:
                for h in horizons:
                    pr = P.predict(times, xs, t, h, h, model)    # one instant, h seconds ahead
                    m, s = float(pr.mean[-1]), float(pr.sigma[-1])
                    true = float(person.position(t + h)[0])      # the truth, used only for scoring
                    rows.append({"pattern": pattern, "seed": seed, "t_s": round(float(t), 3), "model": model, "horizon_s": h,
                                 "predicted_x_m": m, "true_x_m": true, "error_m": abs(m - true),
                                 "sigma_m": s, "covered": abs(m - true) <= k * s,
                                 "zone_width_m": 2 * cfg.HUMAN_RADIUS + 2 * k * s})
    return rows


def summarise(rows, horizons):
    lines = ["| model | horizon (s) | mean error (m) | 95th pct error (m) | coverage (%) | zone width (m) |",
             "|---|---|---|---|---|---|"]
    for model in P.MODELS:
        for h in horizons:
            r = [x for x in rows if x["model"] == model and x["horizon_s"] == h]
            err = np.array([x["error_m"] for x in r])
            lines.append(f"| {model} | {h:g} | {err.mean():.2f} | {np.percentile(err, 95):.2f} "
                         f"| {100 * np.mean([x['covered'] for x in r]):.0f} "
                         f"| {np.mean([x['zone_width_m'] for x in r]):.2f} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the person-motion prediction models.")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--horizons", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--start", type=float, default=2.0, help="first prediction time (s): leaves time to observe")
    ap.add_argument("--duration", type=float, default=60.0, help="last prediction time (s)")
    ap.add_argument("--step", type=float, default=0.5, help="seconds between predictions")
    ap.add_argument("--max-accel", type=float, default=None,
                    help=f"override PREDICTION_MAX_ACCEL (m/s^2; default {cfg.PREDICTION_MAX_ACCEL})")
    ap.add_argument("--pattern", choices=["random", "walk", "rolling"], default="random",
                    help="person motion: irregular random walk, regular back-and-forth patrol, "
                         "or rolling (pushed, then slowing down like a ball)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.max_accel is not None:
        cfg.PREDICTION_MAX_ACCEL = args.max_accel
    seeds = range(args.first_seed, args.first_seed + args.runs)
    k = cfg.PREDICTION_SIGMAS
    rows = evaluate(seeds, args.horizons, args.start, args.duration, args.step, k, args.pattern)
    out = args.out or os.path.join("results",
                                   f"prediction_eval_{args.pattern}_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({key: (f"{v:.4f}" if isinstance(v, float) else v) for key, v in r.items()})
    print(f"seeds {seeds.start}-{seeds.stop - 1}, {args.pattern} person, predictions every {args.step} s "
          f"from {args.start} to {args.duration} s; sensor {cfg.PREDICTION_SENSOR_RATE:g} Hz, noise "
          f"{cfg.PREDICTION_SENSOR_NOISE} m; max accel {cfg.PREDICTION_MAX_ACCEL} m/s^2; "
          f"max speed {cfg.PREDICTION_MAX_SPEED} m/s; k = {k:g}\n")
    print(summarise(rows, args.horizons))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
learned_prediction.py - a prediction model that LEARNS from examples, compared
with the formula models in prediction.py.

The idea (see docs/prediction.md): instead of telling the computer a rule
("it keeps the same speed"), show it many examples of
    what the sensor saw in the last second  ->  where the thing really was h s later
and let it find the pattern itself.

Model: ridge regression (linear regression with a small penalty that keeps the
weights from growing wild), one per prediction horizon, written with NumPy only.
  input   the last PREDICTION_LEARNED_WINDOW s of sensor readings (10 Hz: 11
          readings), each minus the newest one. So it learns how things MOVE,
          not where they are: the same model can be used anywhere.
  output  how far the thing will have moved from the newest reading after h s.
  sigma   the spread (standard deviation) of its errors on the practice
          examples, so it can draw a safety zone like the other models.

Practice and exam use DIFFERENT seeds (never shared): practice seeds 101-300,
exam seeds 11-20, the same exam seeds and sensor noise as the check of the
formula models in README.md. The sensor only gives past, noisy readings
(prediction.Sensor); the true future is used only as the answer to learn from
and to score the exam.

    python learned_prediction.py                       # train, take the exam, save model + results
    python learned_prediction.py --patterns rolling     # practise and test on one kind of motion

Writes NEW files: results/learned_predictor_<time>.json (the learned numbers)
and results/learned_prediction_eval_<time>.csv (one row per exam prediction).
"""
import argparse
import csv
import datetime
import json
import os

import numpy as np

import config as cfg
import prediction as P
from human import default_human

PATTERNS = ("walk", "random", "rolling")
HORIZONS = (0.5, 1.0, 2.0)
TRAIN_SEEDS = range(101, 301)
TEST_SEEDS = range(11, 21)
RIDGE = 1e-2                 # size of the penalty on the weights (bigger = smoother, simpler model)


def window_size():
    """How many sensor readings the model looks at (11 for 1 s at 10 Hz)."""
    return int(round(cfg.PREDICTION_LEARNED_WINDOW * cfg.PREDICTION_SENSOR_RATE)) + 1


def features(xs_recent):
    """The model's input: the last readings minus the newest one (oldest first, newest left out)."""
    xs_recent = np.asarray(xs_recent, float)
    return xs_recent[:-1] - xs_recent[-1]


# --------------------------------------------------------------------------- #
# examples
# --------------------------------------------------------------------------- #
def examples(person, sensor, horizons, start, duration, step):
    """Examples from one moving thing: X (questions), Y (answers, one column per
    horizon) and the newest reading at each moment. Only past readings go into X."""
    n = window_size()
    X, Y, last = [], [], []
    for t in np.arange(start, duration + 1e-9, step):
        times, xs = sensor.observe(person, t)           # past, noisy readings only
        if len(xs) < n:
            continue
        X.append(features(xs[-n:]))
        last.append(xs[-1])
        Y.append([float(person.position(t + h)[0]) - xs[-1] for h in horizons])
    return np.array(X), np.array(Y), np.array(last)


def dataset(patterns, seeds, horizons, start=2.0, duration=60.0, step=0.5):
    """Examples from every pattern and seed. The sensor noise of seed k uses seed k,
    as in prediction_eval.py."""
    Xs, Ys = [], []
    for pattern in patterns:
        for seed in seeds:
            person = default_human(pattern, seed=seed, behaviour="oblivious")
            sensor = P.Sensor(rng=np.random.default_rng(seed))
            X, Y, _ = examples(person, sensor, horizons, start, duration, step)
            Xs.append(X)
            Ys.append(Y)
    return np.vstack(Xs), np.vstack(Ys)


# --------------------------------------------------------------------------- #
# training and predicting
# --------------------------------------------------------------------------- #
def fit(X, Y, horizons, ridge=RIDGE):
    """Learn one set of weights per horizon. Returns the model as a plain dict."""
    A = np.column_stack([X, np.ones(len(X))])          # last column = constant term
    penalty = ridge * len(X) * np.eye(A.shape[1])
    penalty[-1, -1] = 0.0                               # do not penalise the constant term
    W = np.linalg.solve(A.T @ A + penalty, A.T @ Y)     # (features + 1, horizons)
    resid = Y - A @ W
    return {"kind": "ridge_regression", "window_s": cfg.PREDICTION_LEARNED_WINDOW,
            "sensor_rate_hz": cfg.PREDICTION_SENSOR_RATE, "n_readings": window_size(), "ridge": ridge,
            "horizons": {f"{h:g}": {"weights": W[:-1, j].tolist(), "constant": float(W[-1, j]),
                                    "sigma": float(np.std(resid[:, j]))}
                         for j, h in enumerate(horizons)}}


def predict(model, times, xs, t, horizon):
    """Predict x at t + horizon from past readings (times <= t), like prediction.predict
    for one horizon. Only horizons the model was trained for are allowed."""
    key = f"{horizon:g}"
    if key not in model["horizons"]:
        raise ValueError(f"model not trained for horizon {horizon} s (trained: {sorted(model['horizons'])})")
    times, xs = np.asarray(times, float), np.asarray(xs, float)
    xs = xs[times <= t + 1e-9]
    n = model["n_readings"]
    if len(xs) < n:
        raise ValueError(f"need at least {n} readings before t")
    h = model["horizons"][key]
    move = float(np.dot(h["weights"], features(xs[-n:])) + h["constant"])
    return P.Prediction(np.array([t + horizon]), np.array([xs[-1] + move]), np.array([h["sigma"]]))


# --------------------------------------------------------------------------- #
# the exam
# --------------------------------------------------------------------------- #
def exam(model, patterns, seeds, horizons, start=2.0, duration=60.0, step=0.5, k=None):
    """Score the learned model and every formula model on the same exam moments."""
    k = cfg.PREDICTION_SIGMAS if k is None else k
    rows = []
    for pattern in patterns:
        for seed in seeds:
            person = default_human(pattern, seed=seed, behaviour="oblivious")
            sensor = P.Sensor(rng=np.random.default_rng(seed))
            for t in np.arange(start, duration + 1e-9, step):
                times, xs = sensor.observe(person, t)
                if len(xs) < model["n_readings"]:
                    continue
                for h in horizons:
                    true = float(person.position(t + h)[0])
                    preds = {m: P.predict(times, xs, t, h, h, m) for m in P.MODELS}
                    preds["learned"] = predict(model, times, xs, t, h)
                    for name, pr in preds.items():
                        m, s = float(pr.mean[-1]), float(pr.sigma[-1])
                        rows.append({"pattern": pattern, "seed": seed, "t_s": round(float(t), 3), "model": name,
                                     "horizon_s": h, "predicted_x_m": m, "true_x_m": true,
                                     "error_m": abs(m - true), "sigma_m": s, "covered": abs(m - true) <= k * s})
    return rows


def summarise(rows, patterns, horizons):
    names = list(P.MODELS) + ["learned"]
    out = []
    for h in horizons:
        out.append(f"\nmean error {h:g} s ahead (m), exam seeds; coverage % in brackets")
        out.append("| model | " + " | ".join(patterns) + " |")
        out.append("|---|" + "---|" * len(patterns))
        for name in names:
            cells = []
            for p in patterns:
                r = [x for x in rows if x["model"] == name and x["pattern"] == p and x["horizon_s"] == h]
                cells.append(f"{np.mean([x['error_m'] for x in r]):.2f} ({100 * np.mean([x['covered'] for x in r]):.0f})")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a learned prediction model and compare it with the formulas.")
    ap.add_argument("--patterns", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    ap.add_argument("--horizons", type=float, nargs="+", default=list(HORIZONS))
    ap.add_argument("--ridge", type=float, default=RIDGE)
    args = ap.parse_args(argv)
    assert not set(TRAIN_SEEDS) & set(TEST_SEEDS), "practice and exam seeds must not overlap"

    X, Y = dataset(args.patterns, TRAIN_SEEDS, args.horizons)
    model = fit(X, Y, args.horizons, args.ridge)
    model["trained_on"] = {"patterns": args.patterns, "seeds": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop - 1],
                           "examples": int(len(X)), "sensor_noise_m": cfg.PREDICTION_SENSOR_NOISE}
    rows = exam(model, args.patterns, TEST_SEEDS, args.horizons)

    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    model_path = os.path.join(here, "results", f"learned_predictor_{stamp}.json")
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=1)
    csv_path = os.path.join(here, "results", f"learned_prediction_eval_{stamp}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({key: (f"{v:.4f}" if isinstance(v, float) else v) for key, v in r.items()})

    print(f"practice: {len(X)} examples, patterns {args.patterns}, seeds {TRAIN_SEEDS.start}-{TRAIN_SEEDS.stop - 1}; "
          f"exam: seeds {TEST_SEEDS.start}-{TEST_SEEDS.stop - 1}; sensor {cfg.PREDICTION_SENSOR_RATE:g} Hz, "
          f"{cfg.PREDICTION_SENSOR_NOISE} m noise; window {cfg.PREDICTION_LEARNED_WINDOW} s; ridge {args.ridge}")
    print(summarise(rows, args.patterns, args.horizons))
    print(f"\nsaved {model_path}\nsaved {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

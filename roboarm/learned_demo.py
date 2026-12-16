"""
learned_demo.py - a small demo of the TRAINED prediction model (learned_prediction.py)
following something that moves.

It loads a trained model (results/learned_predictor_*.json, the newest by default),
lets a simulated thing move, and every step asks the model: "from the last second
of sensor readings, where will it be in 1 s?". Then it
  - PRINTS a short table: time, newest sensor reading, AI prediction, what really happened
  - saves a small GIF: the moving thing (green), the sensor readings (grey), the AI's
    predicted spot 1 s ahead with its safety zone (orange), and a graph of the AI's
    predictions (orange dots) laid over the real path (green line).

    python learned_demo.py                              # rolling object, seed 11 (an exam seed)
    python learned_demo.py --pattern random --seed 12
    python learned_demo.py --model results/learned_predictor_<time>.json

Use an exam seed (11-20): the model never practised on those. Simulation only;
the true future is drawn only to check the prediction. Writing a GIF needs Pillow.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

import config as cfg
import learned_prediction as L
import prediction as P
from human import default_human

HERE = os.path.dirname(os.path.abspath(__file__))


def newest_model():
    paths = sorted(glob.glob(os.path.join(HERE, "results", "learned_predictor_*.json")))
    if not paths:
        sys.exit("no trained model found: run  python learned_prediction.py  first")
    return paths[-1]


def run(model, pattern, seed, horizon, duration, step):
    """Simulate and predict. Returns one record per step."""
    person = default_human(pattern, seed=seed, behaviour="oblivious")
    sensor = P.Sensor(rng=np.random.default_rng(seed))
    k = cfg.PREDICTION_SIGMAS
    recs = []
    for t in np.arange(0.0, duration + 1e-9, step):
        times, xs = sensor.observe(person, t)                  # past, noisy readings only
        rec = {"t": float(t), "true_x": float(person.position(t)[0]),
               "readings": [(float(a), float(b)) for a, b in zip(times, xs) if a > t - 1.0]}
        if len(xs) >= model["n_readings"]:
            pr = L.predict(model, times, xs, t, horizon)
            rec.update(pred=float(pr.mean[0]), sigma=float(pr.sigma[0]),
                       future=float(person.position(t + horizon)[0]))   # truth, for checking only
        recs.append(rec)
    return recs


def print_table(recs, horizon, every):
    print(f"\n time | sensor saw | AI predicts for +{horizon:g} s | really there | error")
    print("------|------------|---------------------|-------------|------")
    for r in recs:
        if "pred" in r and abs(r["t"] / every - round(r["t"] / every)) < 1e-6:
            print(f"{r['t']:5.1f} | {r['readings'][-1][1]:8.2f} m | {r['pred']:15.2f} m    | {r['future']:9.2f} m | "
                  f"{abs(r['pred'] - r['future']):.2f} m")
    errs = [abs(r["pred"] - r["future"]) for r in recs if "pred" in r]
    print(f"\nmean error over the run: {np.mean(errs):.2f} m ({len(errs)} predictions)")


def draw_gif(recs, path, title, horizon, playback, fps=10):
    from PIL import Image, ImageDraw
    W, H = 640, 400
    WHITE, INK, GREY, GREEN, ORANGE, LIGHT = range(6)
    pal = [255, 255, 255, 21, 21, 21, 150, 150, 150, 40, 160, 80, 255, 120, 30, 255, 214, 186]
    xs_all = [r["true_x"] for r in recs] + [r.get("pred", r["true_x"]) for r in recs]
    lo, hi = min(xs_all) - 0.3, max(xs_all) + 0.3
    sx = lambda x: int(40 + (x - lo) / (hi - lo) * (W - 80))
    T = recs[-1]["t"] + horizon
    # graph area: time across, position up
    gx = lambda t: int(40 + t / T * (W - 80))
    gy = lambda x: int(H - 40 - (x - lo) / (hi - lo) * 170)
    k = cfg.PREDICTION_SIGMAS
    per_frame = max(1, int(round(playback / (fps * (recs[1]["t"] - recs[0]["t"])))))
    imgs = []
    for i in list(range(0, len(recs), per_frame)) + [len(recs) - 1] * fps:
        r = recs[i]
        im = Image.new("P", (W, H), WHITE)
        im.putpalette(pal + [0] * (768 - len(pal)))
        d = ImageDraw.Draw(im)
        d.text((10, 8), title, fill=INK)
        d.text((10, 22), f"t = {r['t']:.1f} s", fill=INK)
        # the track, seen from above
        y = 110
        d.line([(30, y), (W - 30, y)], fill=GREY, width=2)
        for a, b in r["readings"]:                                   # what the sensor saw (last 1 s)
            d.ellipse([sx(b) - 3, y - 28, sx(b) + 3, y - 22], fill=GREY)
        if "pred" in r:
            z0, z1 = sx(r["pred"] - k * r["sigma"]), sx(r["pred"] + k * r["sigma"])
            d.rectangle([z0, y + 22, z1, y + 30], fill=LIGHT)          # safety zone
            d.ellipse([sx(r["pred"]) - 9, y - 9, sx(r["pred"]) + 9, y + 9], outline=ORANGE, width=3)
            d.line([(sx(r["true_x"]), y + 26), (sx(r["pred"]), y + 26)], fill=ORANGE, width=2)
        d.ellipse([sx(r["true_x"]) - 8, y - 8, sx(r["true_x"]) + 8, y + 8], fill=GREEN)
        d.text((10, 160), f"green = the moving thing   grey = sensor readings   "
                          f"orange ring = AI: where it will be in {horizon:g} s", fill=INK)
        # the graph: real path (green) and the AI's predictions placed at the time they were for (orange)
        d.line([(40, H - 40), (W - 40, H - 40)], fill=GREY)
        d.text((40, H - 30), "time ->", fill=GREY)
        d.text((10, 190), "real path (green line) vs AI predictions (orange dots)", fill=INK)
        path_pts = [(gx(q["t"]), gy(q["true_x"])) for q in recs[: i + 1]]
        if len(path_pts) > 1:
            d.line(path_pts, fill=GREEN, width=2)
        for q in recs[: i + 1]:
            if "pred" in q:
                px, py = gx(q["t"] + horizon), gy(q["pred"])
                d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=ORANGE)
        d.text((10, H - 14), "Simulation. Sensor 10 Hz, 3 cm noise. Model trained on other seeds.", fill=GREY)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo: the trained prediction model following a moving thing.")
    ap.add_argument("--model", default="", help="trained model JSON (default: newest in results/)")
    ap.add_argument("--pattern", choices=L.PATTERNS, default="rolling")
    ap.add_argument("--seed", type=int, default=11, help="use an exam seed (11-20): not seen in practice")
    ap.add_argument("--horizon", type=float, default=1.0, help="seconds ahead (must be one the model learned)")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--playback", type=float, default=2.0, help="GIF speed factor")
    ap.add_argument("--out", default="", help="GIF path (default results/learned_demo_<pattern>_seed<S>.gif)")
    args = ap.parse_args(argv)

    model_path = args.model or newest_model()
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)
    seen = model.get("trained_on", {}).get("seeds", [0, -1])
    if seen[0] <= args.seed <= seen[1]:
        print(f"WARNING: seed {args.seed} was used in practice ({seen[0]}-{seen[1]}): not a fair demo")
    recs = run(model, args.pattern, args.seed, args.horizon, args.duration, 0.1)
    print(f"model {os.path.basename(model_path)}; {args.pattern} motion, seed {args.seed}; "
          f"predicting {args.horizon:g} s ahead")
    print_table(recs, args.horizon, every=2.0)
    out = args.out or os.path.join(HERE, "results", f"learned_demo_{args.pattern}_seed{args.seed}.gif")
    try:
        draw_gif(recs, out, f"AI prediction ({model['kind']}), {args.pattern} motion, seed {args.seed}",
                 args.horizon, args.playback)
        print(f"saved {out}")
    except ImportError:
        print("Pillow is not installed: no GIF (pip install pillow)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

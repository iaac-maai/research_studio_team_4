"""
topview_prediction.py - TOP VIEW demo: a construction worker walks across the floor
(straight; straight-right-straight; straight-left-straight; or a mixed walk) and a
small TRAINED model predicts where they will walk in the next 2 seconds.

This is a separate demo, not part of the arm simulation (which is a side view where
people only move left and right). Everything is simulated.

How it works
------------
* Walks: straight legs joined by turns (right/left, 45 or 90 degrees, with some
  randomness), corners rounded so the walk looks natural, speed 0.9-1.4 m/s.
* Sensor: like prediction.Sensor but in 2D: 10 readings per second, 3 cm noise
  (PREDICTION_SENSOR_RATE / PREDICTION_SENSOR_NOISE in config.py), past only.
* Model: ridge regression (NumPy only), like learned_prediction.py. It looks at
  the last PREDICTION_LEARNED_WINDOW s of readings, turned so the worker always
  faces the same way ("their point of view"); so it learns how people walk and turn
  whatever direction they face. It predicts 0.5, 1, 1.5 and 2 s ahead.
* Practice walks: seeds 1000-2999. Exam walks: seeds 1-200 (never practised on).
  Compared with "keeps walking straight at the same speed" (constant velocity).

    python topview_prediction.py                       # train, exam, 4 GIFs (one per kind of walk)
    python topview_prediction.py --kinds right --seed 7

Writes NEW files: results/topview_predictor_<time>.json and
results/topview_<kind>_seed<S>.gif (GIFs need Pillow).
"""
import argparse
import datetime
import json
import os

import numpy as np

import config as cfg

KINDS = ("straight", "right", "left", "mixed")
HORIZONS = (0.5, 1.0, 1.5, 2.0)
TRAIN_SEEDS = range(1000, 3000)
TEST_SEEDS = range(1, 201)
RIDGE = 1e-3
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# walks
# --------------------------------------------------------------------------- #
class Walk:
    """A worker walking at constant speed along a smooth path; stands still at the end."""

    def __init__(self, points, speed):
        self.points = np.asarray(points, float)
        self.speed = float(speed)
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])           # distance along the path
        self.duration = self.s[-1] / self.speed

    def position(self, t):
        d = np.clip(np.asarray(t, float) * self.speed, 0.0, self.s[-1])
        return np.stack([np.interp(d, self.s, self.points[:, 0]), np.interp(d, self.s, self.points[:, 1])], axis=-1)


def _round_corners(pts, rounds=3):
    """Chaikin smoothing: cuts each corner a little, a few times, so turns are curves."""
    pts = np.asarray(pts, float)
    for _ in range(rounds):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            new += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        new.append(pts[-1])
        pts = np.array(new)
    return pts


def make_walk(kind, seed):
    """One walk of the given kind; repeatable for a seed."""
    rng = np.random.default_rng(seed)
    heading = rng.uniform(0, 2 * np.pi)
    if kind == "straight":
        lengths, turns = [rng.uniform(8, 11)], []
    elif kind in ("right", "left"):
        sign = -1 if kind == "right" else 1                         # right = clockwise, seen from above
        lengths = [rng.uniform(3.5, 5.0), rng.uniform(3.5, 5.0)]
        turns = [sign * np.radians(rng.uniform(70, 100))]
    elif kind == "mixed":
        n = int(rng.integers(3, 6))
        lengths = list(rng.uniform(1.5, 4.0, n))
        turns = list(np.radians(rng.choice([-90, -45, 45, 90], n - 1) + rng.uniform(-10, 10, n - 1)))
    else:
        raise ValueError(f"unknown walk {kind!r}; use one of {KINDS}")
    pts = [np.zeros(2)]
    for i, length in enumerate(lengths):
        pts.append(pts[-1] + length * np.array([np.cos(heading), np.sin(heading)]))
        if i < len(turns):
            heading += turns[i]
    return Walk(_round_corners(pts), rng.uniform(0.9, 1.4))


# --------------------------------------------------------------------------- #
# sensor
# --------------------------------------------------------------------------- #
class Sensor2D:
    """Simulated position sensor seen from above: readings every 1/rate s with Gaussian
    noise. readings(t) returns only readings taken at or before t."""

    def __init__(self, walk, seed, rate=None, noise=None, extra=2.5):
        self.rate = cfg.PREDICTION_SENSOR_RATE if rate is None else rate
        noise = cfg.PREDICTION_SENSOR_NOISE if noise is None else noise
        self.times = np.arange(0.0, walk.duration + extra, 1.0 / self.rate)
        rng = np.random.default_rng(seed + 7919)
        self.xy = walk.position(self.times) + rng.normal(0.0, noise, (len(self.times), 2))

    def readings(self, t):
        k = int(np.searchsorted(self.times, t + 1e-9, side="right"))
        return self.times[:k], self.xy[:k]


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
def window_size():
    return int(round(cfg.PREDICTION_LEARNED_WINDOW * cfg.PREDICTION_SENSOR_RATE)) + 1


def _heading(win):
    """Direction the worker is moving, from the oldest to the newest readings (radians)."""
    d = win[-3:].mean(axis=0) - win[:3].mean(axis=0)
    return float(np.arctan2(d[1], d[0])) if np.linalg.norm(d) > 0.05 else 0.0


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def features(win):
    """Last readings minus the newest, turned so the worker faces +x. Returns (features, angle)."""
    a = _heading(win)
    rel = (win - win[-1]) @ _rot(-a).T
    return rel[:-1].ravel(), a


def examples(walk, sensor, horizons, step=0.3, stop_margin=0.0):
    """Examples from one walk. stop_margin > 0 leaves out the last seconds, where the
    worker is about to stop at the end of the walk."""
    n = window_size()
    X, Y = [], []
    for t in np.arange(1.0, walk.duration - stop_margin, step):
        _, xy = sensor.readings(t)
        if len(xy) < n:
            continue
        f, a = features(xy[-n:])
        X.append(f)
        Y.append(np.concatenate([(walk.position(t + h) - xy[-1]) @ _rot(-a).T for h in horizons]))
    return np.array(X), np.array(Y)


def fit(X, Y, horizons, ridge=RIDGE):
    A = np.column_stack([X, np.ones(len(X))])
    pen = ridge * len(X) * np.eye(A.shape[1])
    pen[-1, -1] = 0.0
    W = np.linalg.solve(A.T @ A + pen, A.T @ Y)
    resid = (Y - A @ W).reshape(len(Y), len(horizons), 2)
    return {"kind": "ridge_regression_2d", "horizons": list(horizons), "n_readings": window_size(),
            "window_s": cfg.PREDICTION_LEARNED_WINDOW, "ridge": ridge, "weights": W.tolist(),
            "sigma_m": [float(np.sqrt(np.mean(np.sum(resid[:, j] ** 2, axis=1)) / 2)) for j in range(len(horizons))]}


def predict(model, xy):
    """Predicted positions at every model horizon, from past readings xy (oldest first)."""
    n = model["n_readings"]
    f, a = features(np.asarray(xy, float)[-n:])
    out = np.append(f, 1.0) @ np.array(model["weights"])
    return xy[-1] + out.reshape(-1, 2) @ _rot(a).T


def predict_straight(xy, horizons, window=None):
    """Baseline: keeps walking straight at the same speed (line fitted to the last readings)."""
    window = cfg.PREDICTION_WINDOW if window is None else window
    k = int(round(window * cfg.PREDICTION_SENSOR_RATE)) + 1
    w = np.asarray(xy, float)[-k:]
    tt = (np.arange(len(w)) - (len(w) - 1)) / cfg.PREDICTION_SENSOR_RATE
    A = np.column_stack([np.ones_like(tt), tt])
    (p0, v), *_ = np.linalg.lstsq(A, w, rcond=None)
    return np.array([p0 + v * h for h in horizons])


# --------------------------------------------------------------------------- #
# training, exam, GIF
# --------------------------------------------------------------------------- #
def train(horizons=HORIZONS, seeds=TRAIN_SEEDS):
    Xs, Ys = [], []
    for i, seed in enumerate(seeds):
        walk = make_walk(KINDS[i % len(KINDS)], seed)
        X, Y = examples(walk, Sensor2D(walk, seed), horizons)
        Xs.append(X)
        Ys.append(Y)
    X, Y = np.vstack(Xs), np.vstack(Ys)
    model = fit(X, Y, horizons)
    model["trained_on"] = {"seeds": [seeds.start, seeds.stop - 1], "examples": int(len(X)),
                           "kinds": list(KINDS), "sensor_noise_m": cfg.PREDICTION_SENSOR_NOISE}
    return model


def exam(model, seeds=TEST_SEEDS, step=0.3):
    """Mean distance error (m) per kind of walk and horizon, for the model and the straight-line baseline."""
    hs = model["horizons"]
    err = {k: {"ai": [[] for _ in hs], "straight": [[] for _ in hs]} for k in KINDS}
    for i, seed in enumerate(seeds):
        kind = KINDS[i % len(KINDS)]
        walk = make_walk(kind, seed)
        sensor = Sensor2D(walk, seed)
        for t in np.arange(1.0, walk.duration, step):
            _, xy = sensor.readings(t)
            if len(xy) < model["n_readings"]:
                continue
            truth = np.array([walk.position(t + h) for h in hs])
            for name, pred in (("ai", predict(model, xy)), ("straight", predict_straight(xy, hs))):
                for j, e in enumerate(np.linalg.norm(pred - truth, axis=1)):
                    err[kind][name][j].append(e)
    return {k: {m: [float(np.mean(e)) for e in v[m]] for m in v} for k, v in err.items()}


WHITE, INK, GRID, GREY, GREEN, TRAIL, ORANGE, PEACH, BLUE = range(9)
PALETTE = [252, 250, 246, 21, 21, 21, 232, 228, 220, 150, 150, 150, 40, 150, 80,
           170, 215, 180, 255, 120, 30, 255, 214, 186, 90, 130, 200]
NAMES = {"straight": "walks straight", "right": "straight, turns right, straight",
         "left": "straight, turns left, straight", "mixed": "mixed walk, several turns"}


class Panel:
    """One walk drawn from above inside a box (x, y, w, h) of an image."""

    def __init__(self, model, kind, seed, box):
        self.model, self.kind, self.seed = model, kind, seed
        self.walk = make_walk(kind, seed)
        self.sensor = Sensor2D(self.walk, seed)
        x0, y0, w, h = box
        self.lo = self.walk.points.min(axis=0) - 2.0
        self.hi = self.walk.points.max(axis=0) + 2.0
        span = self.hi - self.lo
        self.s = min(w / span[0], h / span[1])
        self.ox = x0 + (w - self.s * span[0]) / 2
        self.oy = y0 + h - (h - self.s * span[1]) / 2           # bottom edge of the drawing

    def px(self, p):
        return (float(self.ox + (p[0] - self.lo[0]) * self.s), float(self.oy - (p[1] - self.lo[1]) * self.s))

    @property
    def end_time(self):
        return self.walk.duration + 1.0

    def draw(self, d, t, small=False):
        m, n = self.model, self.model["n_readings"]
        hs = m["horizons"]
        dt = 1.0 / cfg.PREDICTION_SENSOR_RATE
        t = min(t, self.end_time)
        for gx in np.arange(np.ceil(self.lo[0]), self.hi[0]):                    # 1 m floor grid
            d.line([self.px((gx, self.lo[1])), self.px((gx, self.hi[1]))], fill=GRID)
        for gy in np.arange(np.ceil(self.lo[1]), self.hi[1]):
            d.line([self.px((self.lo[0], gy)), self.px((self.hi[0], gy))], fill=GRID)
        done = self.walk.position(np.arange(0.0, t + 1e-9, dt))
        if len(done) > 1:
            d.line([self.px(p) for p in done], fill=TRAIL, width=2 if small else 3)   # where they walked
        _, xy = self.sensor.readings(t)
        dot = 1 if small else 2
        for p in xy[-n:]:                                                        # sensor, last 1 s
            x, y = self.px(p)
            d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=GREY)
        if len(xy) >= n:
            pred = predict(m, xy)                                                # the AI's predicted path
            sig1 = m["sigma_m"][hs.index(1.0)] if 1.0 in hs else m["sigma_m"][0]
            c1 = self.px(pred[hs.index(1.0)] if 1.0 in hs else pred[0])
            r = 2 * sig1 * self.s
            d.ellipse([c1[0] - r, c1[1] - r, c1[0] + r, c1[1] + r], outline=PEACH, width=1 if small else 2)
            d.line([self.px(xy[-1])] + [self.px(p) for p in pred], fill=ORANGE, width=2 if small else 3)
            ring = 3 if small else 5
            for p in pred:
                x, y = self.px(p)
                d.ellipse([x - ring, y - ring, x + ring, y + ring], outline=ORANGE, width=1 if small else 2)
        here = self.walk.position(t)                                             # the worker (top view)
        x, y = self.px(here)
        rr = max(4 if small else 6, 0.25 * self.s)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=GREEN)
        ahead = self.walk.position(t + 0.2) - here
        if np.linalg.norm(ahead) > 1e-6:
            hx, hy = self.px(here + 0.45 * ahead / np.linalg.norm(ahead))
            d.line([(x, y), (hx, hy)], fill=INK, width=2)


def _frames(t_end, playback, fps, start=1.0):
    dt = 1.0 / cfg.PREDICTION_SENSOR_RATE
    step = max(1, int(round(playback / (fps * dt))))
    ts = list(np.arange(start, t_end + 1e-9, step * dt))
    return ts + [ts[-1]] * fps                                                   # hold the end for 1 s


def _new_image(W, H):
    from PIL import Image, ImageDraw
    im = Image.new("P", (W, H), WHITE)
    im.putpalette(PALETTE + [0] * (768 - len(PALETTE)))
    return im, ImageDraw.Draw(im)


def draw_gif(model, kind, seed, path, playback=1.0, fps=10):
    """One walk, large, with a legend."""
    W, H = 560, 460
    panel = Panel(model, kind, seed, (20, 60, W - 40, H - 110))
    imgs = []
    for t in _frames(panel.end_time, playback, fps):
        im, d = _new_image(W, H)
        panel.draw(d, t)
        d.text((10, 8), f"Top view: construction worker ({NAMES[kind]}), seed {seed}", fill=INK)
        d.text((10, 22), f"t = {min(t, panel.end_time):.1f} s", fill=INK)
        d.text((10, 38), "green = worker (line = facing)   grey = sensor   orange = AI: where they will be in "
                         "0.5 / 1 / 1.5 / 2 s", fill=INK)
        d.text((10, H - 16), "Simulation. Sensor 10 Hz, 3 cm noise. AI trained on other walks. Grid = 1 m. "
                             "Peach circle = 1 s safety zone.", fill=GREY)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def draw_grid(model, path, kinds=KINDS, columns=5, cell=(230, 190), playback=1.0, fps=10):
    """A matrix: one row per kind of walk, `columns` different exam walks per row, all
    playing at the same time. Exam seeds cycle through KINDS, so row k uses seeds
    k+1, k+1+len(KINDS), ... (never practised on)."""
    left, top, foot = 150, 70, 40
    cw, ch = cell
    W, H = left + columns * cw, top + len(kinds) * ch + foot
    panels = []
    for r, kind in enumerate(kinds):
        for c in range(columns):
            seed = TEST_SEEDS.start + KINDS.index(kind) + c * len(KINDS)
            panels.append((r, c, Panel(model, kind, seed, (left + c * cw + 8, top + r * ch + 8, cw - 16, ch - 26))))
    t_end = max(p.end_time for *_, p in panels)
    imgs = []
    for t in _frames(t_end, playback, fps):
        im, d = _new_image(W, H)
        d.text((10, 8), "Top view: the AI predicts where a construction worker walks next "
                        "(orange = in 0.5 / 1 / 1.5 / 2 s)", fill=INK)
        d.text((10, 24), f"t = {t:.1f} s     green = worker   grey = sensor readings   peach = 1 s safety zone", fill=INK)
        d.text((10, 40), "rows = kind of walk, columns = 5 different walks the AI never practised on", fill=GREY)
        for r, kind in enumerate(kinds):
            d.text((10, top + r * ch + ch // 2 - 6), NAMES[kind].replace(", ", ",\n"), fill=INK)
        for r, c, p in panels:
            x0, y0 = left + c * cw, top + r * ch
            d.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline=GRID)
            p.draw(d, t, small=True)
            d.text((x0 + 8, y0 + ch - 18), f"seed {p.seed}", fill=GREY)
        d.text((10, H - 18), "Simulation. Sensor 10 Hz, 3 cm noise. Ridge regression trained on 2,000 other walks. "
                             "Grid = 1 m.", fill=GREY)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def draw_square_grid(model, path, rows=6, cols=6, cell=(210, 180), playback=1.0, fps=10):
    """rows x cols walks in reading order: exam seeds 1, 2, 3, ... which cycle through
    KINDS (straight, right, left, mixed, straight, ...). Each panel is labelled."""
    top, foot = 60, 30
    cw, ch = cell
    W, H = cols * cw, top + rows * ch + foot
    short = {"straight": "straight", "right": "turns right", "left": "turns left", "mixed": "mixed turns"}
    panels = []
    for i in range(rows * cols):
        seed = TEST_SEEDS.start + i
        kind = KINDS[i % len(KINDS)]
        r, c = divmod(i, cols)
        panels.append((r, c, kind, Panel(model, kind, seed, (c * cw + 8, top + r * ch + 22, cw - 16, ch - 30))))
    t_end = max(p.end_time for *_, p in panels)
    imgs = []
    for t in _frames(t_end, playback, fps):
        im, d = _new_image(W, H)
        d.text((10, 8), f"Top view: the AI predicts where a construction worker walks next - {rows * cols} walks "
                        "the AI never practised on", fill=INK)
        d.text((10, 24), f"t = {t:.1f} s    green = worker   grey = sensor   orange = AI: in 0.5 / 1 / 1.5 / 2 s"
                         "   peach = 1 s safety zone", fill=INK)
        for r, c, kind, p in panels:
            x0, y0 = c * cw, top + r * ch
            d.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline=GRID)
            d.text((x0 + 8, y0 + 6), f"{short[kind]}  (seed {p.seed})", fill=GREY)
            p.draw(d, t, small=True)
        d.text((10, H - 18), "Simulation. Sensor 10 Hz, 3 cm noise. Ridge regression trained on 2,000 other walks. "
                             "Grid = 1 m.", fill=GREY)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def _font(size):
    """A readable TrueType font for slides (Arial on Windows); the tiny default if missing."""
    from PIL import ImageFont
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_slide_grid(model, path, cols, rows, size=(1920, 1080), first=(1, 2, 3, 4), playback=1.0, fps=10):
    """A cols x rows grid filling a whole slide (default 1920 x 1080, 16:9). The walks in
    `first` (seeds; one of each kind by default) go in the top-left 2 x 2 corner, so a
    2 x 2 GIF made with the same `first` zooms out into this one. The other panels take
    the next exam seeds in reading order. All seeds are exam walks (never practised on)."""
    W, H = size
    head, foot = (70, 34) if cols * rows > 4 else (90, 40)
    cw, ch = W / cols, (H - head - foot) / rows
    big = cols * rows <= 4
    f_title, f_label, f_foot = _font(34 if big else 28), _font(28 if big else 17), _font(20 if big else 17)
    corner = [(0, 0), (0, 1), (1, 0), (1, 1)]
    seeds_left = iter(s for s in TEST_SEEDS if s not in first)
    short = {"straight": "walks straight", "right": "turns right", "left": "turns left", "mixed": "mixed turns"}
    cells = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in corner[:len(first)]:
                seed = first[corner.index((r, c))]
            else:
                seed = next(seeds_left)
            kind = KINDS[(seed - TEST_SEEDS.start) % len(KINDS)]          # exam seeds cycle through KINDS
            label_h = 40 if big else 24
            box = (c * cw + 10, head + r * ch + label_h, cw - 20, ch - label_h - 8)
            cells.append((r, c, kind, Panel(model, kind, seed, box)))
    t_end = max(p.end_time for *_, p in cells)
    imgs = []
    for t in _frames(t_end, playback, fps):
        im, d = _new_image(W, H)
        d.text((20, 14), f"AI predicts where a construction worker walks next  ·  {cols * rows} walks it never "
                         f"practised on  ·  t = {t:.1f} s", fill=INK, font=f_title)
        for r, c, kind, p in cells:
            x0, y0 = c * cw, head + r * ch
            d.rectangle([x0 + 3, y0 + 3, x0 + cw - 3, y0 + ch - 3], outline=GRID, width=2)
            d.text((x0 + 12, y0 + 8), short[kind], fill=GREY, font=f_label)
            p.draw(d, t, small=not big)
        d.text((20, H - foot + 6), "Simulation, top view. green = worker   grey = sensor readings   orange = AI "
                                   "prediction 0.5 / 1 / 1.5 / 2 s ahead   peach = 1 s safety zone   grid = 1 m",
               fill=GREY, font=f_foot)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Top view: AI predicts where a walking worker goes next.")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS), help="walks to draw as GIFs")
    ap.add_argument("--seed", type=int, default=None, help="exam seed for the GIFs (default: one per kind)")
    args = ap.parse_args(argv)
    assert not set(TRAIN_SEEDS) & set(TEST_SEEDS), "practice and exam seeds must not overlap"

    model = train()
    scores = exam(model)
    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    model_path = os.path.join(HERE, "results", f"topview_predictor_{stamp}.json")
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump({**model, "exam": {"seeds": [TEST_SEEDS.start, TEST_SEEDS.stop - 1], "mean_error_m": scores}},
                  f, indent=1)
    hs = model["horizons"]
    print(f"practice: {model['trained_on']['examples']} examples from walks with seeds "
          f"{TRAIN_SEEDS.start}-{TRAIN_SEEDS.stop - 1}; exam: walks with seeds {TEST_SEEDS.start}-{TEST_SEEDS.stop - 1}; "
          f"sensor {cfg.PREDICTION_SENSOR_RATE:g} Hz, {cfg.PREDICTION_SENSOR_NOISE} m noise")
    print("\nmean distance error (m): AI / keeps-walking-straight")
    print("| walk | " + " | ".join(f"{h:g} s ahead" for h in hs) + " |")
    print("|---|" + "---|" * len(hs))
    for k in KINDS:
        print(f"| {k} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in zip(scores[k]["ai"], scores[k]["straight"])) + " |")
    print(f"\nsaved {model_path}")
    # GIFs on exam seeds: the first exam seed of each kind (seeds cycle through KINDS)
    for kind in args.kinds:
        seed = args.seed if args.seed is not None else TEST_SEEDS.start + KINDS.index(kind)
        out = os.path.join(HERE, "results", f"topview_{kind}_seed{seed}.gif")
        try:
            draw_gif(model, kind, seed, out)
            print(f"saved {out}")
        except ImportError:
            print("Pillow is not installed: no GIFs")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

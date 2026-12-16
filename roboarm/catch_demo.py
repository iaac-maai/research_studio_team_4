"""
catch_demo.py - an animated GIF of the moving-goal task (moving_goal.py), two
ways side by side: the arm aiming where the tray IS now (left) and where the
prediction says the tray WILL BE when the arm gets there (right).

    python catch_demo.py                                  # seed 1, belt 0.2 m/s
    python catch_demo.py --seed 4 --speed 0.4 --out results/catch_seed4.gif
    python catch_demo.py --frames-dir results/catch_frames   # PNG frames instead
    python catch_demo.py --export-json results/catch_seed1.json   # data only, to draw elsewhere

Both runs use the same seed, belt and planner, so they start identically.
The inset (top right of each panel) zooms in on the belt on table B:
  green outline   where the tray really is (the drop spot)
  pink outline    where the arm is aiming (predicted spot on the right panel)
  grey dots       the simulated sensor readings of the last second (right panel)

No window opens. Draws with pygame; writing a GIF needs Pillow (optional, as in
human_demo.py). Simulated time, computing time NOT charged to the clock (as with
moving_goal.py --free-compute). One seed is one example, not a result: say which
seed is shown and whether it was chosen.
"""
import argparse
import os
import sys

import numpy as np

# panel layout (pixels, top to bottom): title | whole scene | zoom on the belt | time and legend
PANEL_W, TITLE_H, SCENE_H, ZOOM_H, STATUS_H, CAPTION_H = 640, 34, 470, 170, 36, 50
PANEL_H = TITLE_H + SCENE_H + ZOOM_H + STATUS_H
VIEW_X = (-3.7, 3.9)                     # metres shown in the scene
VIEW_Y_BOTTOM = -0.3
ZOOM_X = (2.0, 3.6)                      # metres shown in the zoom (the belt is 2.55-3.05)

WHITE, INK, MUTED = (255, 255, 255), (21, 21, 21), (90, 90, 90)
TRUE_C, AIM_C, DOT_C = (30, 150, 70), (215, 60, 140), (120, 120, 120)


class View:
    """World metres -> panel pixels (y up in the world, down on screen)."""

    def __init__(self, x_range, y_bottom, rect):
        self.x0, self.y0 = x_range[0], y_bottom
        self.left, self.top, self.w, self.h = rect
        self.scale = self.w / (x_range[1] - x_range[0])

    def px(self, p):
        return (self.left + (p[0] - self.x0) * self.scale, self.top + self.h - (p[1] - self.y0) * self.scale)

    def m(self, metres):
        return max(1, int(round(metres * self.scale)))


def draw_world(pg, surf, view, ep, frame, cfg, show_sensor):
    C = cfg.COLORS
    floor = [view.px((view.x0 - 10, 0.0)), view.px((view.x0 + 100, 0.0))]
    pg.draw.line(surf, C["floor_line"], *floor, 2)
    for ob in _obstacles(ep):
        pts = [view.px(p) for p in ob.points]
        fill = C["table"] if ob.kind == "table" else C["pedestal"] if ob.kind == "pedestal" else C["obstacle"]
        pg.draw.polygon(surf, fill, pts)
    # belt range on table B
    lo, hi = ep.x_range
    y_top = ep.rest_y - cfg.APPROACH_HEIGHT - ep.held.half_size[1] - cfg.OBJECT_REST_GAP
    pg.draw.line(surf, (60, 60, 60), view.px((lo - 0.15, y_top + 0.01)), view.px((hi + 0.15, y_top + 0.01)),
                 max(2, view.m(0.025)))
    # sensor readings of the last second (what the predicting robot saw)
    if show_sensor and ep.sensor.times:
        ts, xs = np.array(ep.sensor.times), np.array(ep.sensor.xs)
        keep = (ts > frame["t"] - 1.0) & (ts <= frame["t"])
        for x in xs[keep]:
            pg.draw.circle(surf, DOT_C, view.px((x, y_top + 0.06)), max(2, view.m(0.012)))
    # where the box should go (truth) and where the arm is aiming
    half = np.array(ep.held.half_size)
    rest_y = ep.rest_y - cfg.APPROACH_HEIGHT
    for x, colour in ((frame["true_x"], TRUE_C), (frame["aim_x"], AIM_C)):
        if x is None:
            continue
        a, b = view.px((x - half[0], rest_y + half[1])), view.px((x + half[0], rest_y - half[1]))
        pg.draw.rect(surf, colour, pg.Rect(a[0], a[1], b[0] - a[0], b[1] - a[1]), max(2, view.m(0.012)))
    # the arm, its gripper and the held box
    q, robot = frame["q"], ep.robot
    pts = robot.forward_kinematics(q)
    for i in range(len(pts) - 1):
        pg.draw.line(surf, C["link"], view.px(pts[i]), view.px(pts[i + 1]), 2 * view.m(robot.radii[i]))
    for p in pts[:-1]:
        pg.draw.circle(surf, C["joint"], view.px(p), view.m(0.07))
    fo = half[0] + cfg.FINGER_RADIUS + cfg.FINGER_CLEARANCE
    starts, ends = robot.gripper_segments(q, fo)
    for s, e in zip(starts, ends):
        pg.draw.line(surf, C["gripper"], view.px(s), view.px(e), max(2, view.m(0.05)))
    centre, angle = robot.object_pose(q, ep.held)
    box = robot.box_corners(centre, angle, ep.held.half_size)
    pg.draw.polygon(surf, C["object"], [view.px(p) for p in box])
    pg.draw.polygon(surf, C["object_edge"], [view.px(p) for p in box], 2)


def _obstacles(ep):
    from environment import Environment
    if not hasattr(ep, "_env_for_drawing"):
        ep._env_for_drawing = Environment.default()
    return ep._env_for_drawing.obstacles


def draw_panel(pg, fonts, ep, frame, title, result, cfg, show_sensor):
    surf = pg.Surface((PANEL_W, PANEL_H))
    surf.fill(WHITE)
    surf.blit(fonts["title"].render(title, True, INK), (12, 8))
    # the whole scene
    rect = pg.Rect(0, TITLE_H, PANEL_W, SCENE_H)
    surf.fill(cfg.COLORS["background"], rect)
    surf.set_clip(rect)
    draw_world(pg, surf, View(VIEW_X, VIEW_Y_BOTTOM, tuple(rect)), ep, frame, cfg, show_sensor)
    # zoom on the belt (same drawing, closer)
    rect = pg.Rect(0, TITLE_H + SCENE_H, PANEL_W, ZOOM_H)
    surf.set_clip(rect)
    surf.fill(cfg.COLORS["background"], rect)
    y_bottom = ep.rest_y - cfg.APPROACH_HEIGHT - ep.held.half_size[1] - 0.08   # just below the table top
    draw_world(pg, surf, View(ZOOM_X, y_bottom, tuple(rect)), ep, frame, cfg, show_sensor)
    surf.set_clip(None)
    pg.draw.line(surf, MUTED, rect.topleft, rect.topright, 1)
    surf.blit(fonts["small"].render("zoom: the belt on table B", True, MUTED), (8, rect.top + 5))
    status = f"t = {frame['t']:5.1f} s"
    if frame is ep.frames[-1]:
        status = (f"CAUGHT in {result['time_to_catch_s']:.1f} s" if result["success"]
                  else f"not caught ({result['message']})")
    surf.blit(fonts["big"].render(status, True, TRUE_C if "CAUGHT" in status else INK), (12, PANEL_H - 30))
    legend = [(TRUE_C, "tray (truth)"), (AIM_C, "aimed at")] + ([(DOT_C, "sensor")] if show_sensor else [])
    lx = 230
    for colour, label in legend:
        pg.draw.rect(surf, colour, pg.Rect(lx, PANEL_H - 26, 12, 12), 3)
        surf.blit(fonts["small"].render(label, True, MUTED), (lx + 17, PANEL_H - 28))
        lx += 26 + fonts["small"].size(label)[0]
    return surf


def export_json(path, runs, args, cfg):
    """Everything needed to draw the two runs elsewhere (e.g. another tool), already in
    world coordinates (metres, x right, y up): no kinematics needed to draw it."""
    import json
    from environment import Environment

    ep0 = runs[0][0]
    half = [float(v) for v in ep0.held.half_size]
    fo = half[0] + cfg.FINGER_RADIUS + cfg.FINGER_CLEARANCE
    step = max(1, round(args.playback / (args.fps * cfg.MOVING_GOAL_DT)))
    r = lambda a: np.round(np.asarray(a, float), 4).tolist()
    out = {
        "about": ("Moving-goal task from roboarm/moving_goal.py, two runs with the same seed: the fixed 2D arm "
                  "carries a box from table A to a tray sliding along table B. 'now' aims where the tray is now; "
                  "'predicted' aims where a prediction (from simulated noisy sensor readings) says it will be "
                  "when the arm arrives. Simulation only. Coordinates in metres, x right, y up (floor y = 0)."),
        "settings": {"seed": args.seed, "belt_speed_m_s": args.speed, "planner": args.planner,
                     "prediction_model": runs[1][0].prediction_model,
                     "sensor_rate_hz": cfg.PREDICTION_SENSOR_RATE, "sensor_noise_m": cfg.PREDICTION_SENSOR_NOISE,
                     "compute_time_charged": False, "frame_interval_s": step * cfg.MOVING_GOAL_DT,
                     "note": args.note},
        "scene": {
            "obstacles": [{"name": o.name, "kind": o.kind, "points": r(o.points)} for o in Environment.default().obstacles],
            "belt_x_range": r(ep0.x_range),
            "drop_spot_center_y": round(float(ep0.rest_y - cfg.APPROACH_HEIGHT), 4),
            "box_size": r([2 * half[0], 2 * half[1]]),
            "link_radii": r(ep0.robot.radii),
            "suggested_view": {"x": list(VIEW_X), "y_bottom": VIEW_Y_BOTTOM, "zoom_x": list(ZOOM_X)},
        },
        "frame_fields": {
            "t": "simulated time (s)",
            "joints": "arm polyline: shoulder, elbow(s), flange (x, y)",
            "gripper": "three segments [start, end]: palm, left finger, right finger",
            "box": "four corners of the carried box",
            "true_x": "x of the tray's centre (where the box must go)",
            "aim_x": "x of the tray centre the arm is aiming at (null before the first update)",
        },
        "runs": {},
    }
    for ep, result, title, sensor in runs:
        frames = []
        for f in ep.frames[::step] + [ep.frames[-1]]:
            q = f["q"]
            starts, ends = ep.robot.gripper_segments(q, fo)
            centre, angle = ep.robot.object_pose(q, ep.held)
            frames.append({"t": round(f["t"], 3), "joints": r(ep.robot.forward_kinematics(q)),
                           "gripper": [[r(a), r(b)] for a, b in zip(starts, ends)],
                           "box": r(ep.robot.box_corners(centre, angle, ep.held.half_size)),
                           "true_x": round(f["true_x"], 4),
                           "aim_x": None if f["aim_x"] is None else round(f["aim_x"], 4)})
        out["runs"][ep.aim] = {
            "title": title,
            "caught": bool(result["success"]),
            "time_to_catch_s": None if not result["success"] else round(result["time_to_catch_s"], 2),
            "sensor_readings": ([{"t": round(t, 3), "x": round(x, 4)} for t, x in zip(ep.sensor.times, ep.sensor.xs)]
                                if sensor else []),
            "frames": frames,
        }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"saved {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="GIF: catching the moving tray, aiming now vs predicted.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--speed", type=float, default=0.2, help="belt speed (m/s)")
    ap.add_argument("--planner", default="rrt_connect")
    ap.add_argument("--prediction-model", default=None, help="prediction.MODELS (default config.PREDICTION_MODEL)")
    ap.add_argument("--fps", type=int, default=10, help="GIF frames per second (real time: 1 frame per 1/fps s)")
    ap.add_argument("--playback", type=float, default=1.0, help="playback speed factor (2 = twice as fast)")
    ap.add_argument("--note", default="", help="extra caption text, e.g. 'selected example'")
    ap.add_argument("--out", default="", help="GIF path (default results/catch_demo_seed<S>_v<speed>.gif)")
    ap.add_argument("--frames-dir", default="", help="save PNG frames here instead of a GIF")
    ap.add_argument("--export-json", default="", help="save the two runs as JSON here instead of drawing")
    args = ap.parse_args(argv)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame as pg

    import config as cfg
    import moving_goal as mg

    runs = []
    for aim, title in (("now", "Aim where the tray IS now"), ("predicted", "Aim where it WILL BE (prediction)")):
        ep = mg.Episode(args.planner, args.seed, args.speed, charge_compute=False, aim=aim,
                        prediction_model=args.prediction_model, record=True)
        result = ep.run()
        print(f"{aim:9s} {'caught' if result['success'] else 'FAIL'} "
              f"{result['time_to_catch_s']:.2f} s  updates {result['updates']}")
        runs.append((ep, result, title, aim == "predicted"))
    if args.export_json:
        export_json(args.export_json, runs, args, cfg)
        return 0

    pg.init()
    fonts = {"title": pg.font.SysFont("arial", 19, bold=True), "big": pg.font.SysFont("arial", 20, bold=True),
             "small": pg.font.SysFont("arial", 13)}
    step = max(1, round(args.playback / (args.fps * cfg.MOVING_GOAL_DT)))   # simulation steps per frame
    n = max(len(ep.frames) for ep, *_ in runs)
    idx = list(range(0, n, step)) + [n - 1] * args.fps * 2                  # hold the end for 2 s
    model = runs[1][0].prediction_model
    caption = (f"Simulation (2D arm). Seed {args.seed}, belt {args.speed:g} m/s, planner {args.planner}, "
               f"prediction '{model}' from a simulated sensor ({cfg.PREDICTION_SENSOR_RATE:g} Hz, "
               f"{100 * cfg.PREDICTION_SENSOR_NOISE:g} cm noise).")
    caption2 = (f"Computing time not charged to the clock. Playback x{args.playback:g}. One seed = one example."
                + (f" {args.note}" if args.note else ""))
    size = (2 * PANEL_W, PANEL_H + CAPTION_H)
    frames = []
    for i in idx:
        canvas = pg.Surface(size)
        canvas.fill(WHITE)
        for k, (ep, result, title, sensor) in enumerate(runs):
            frame = ep.frames[min(i, len(ep.frames) - 1)]
            canvas.blit(draw_panel(pg, fonts, ep, frame, title, result, cfg, sensor), (k * PANEL_W, 0))
        pg.draw.line(canvas, MUTED, (PANEL_W, 0), (PANEL_W, PANEL_H), 1)
        canvas.blit(fonts["small"].render(caption, True, MUTED), (12, PANEL_H + 8))
        canvas.blit(fonts["small"].render(caption2, True, MUTED), (12, PANEL_H + 28))
        frames.append(canvas)

    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
        for j, f in enumerate(frames):
            pg.image.save(f, os.path.join(args.frames_dir, f"frame_{j:04d}.png"))
        print(f"saved {len(frames)} frames to {args.frames_dir}")
    else:
        try:
            from PIL import Image
        except ImportError:
            print("Pillow is not installed: use --frames-dir, or pip install pillow")
            return 1
        here = os.path.dirname(os.path.abspath(__file__))
        out = args.out or os.path.join(here, "results", f"catch_demo_seed{args.seed}_v{args.speed:g}.gif")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        images = [Image.frombytes("RGB", size, pg.image.tobytes(f, "RGB")) for f in frames]
        images = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in images]
        images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / args.fps),
                       loop=0, optimize=True)
        print(f"saved {out} ({len(frames)} frames)")
    pg.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

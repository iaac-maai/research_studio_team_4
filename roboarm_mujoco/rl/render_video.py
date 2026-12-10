"""Make an MP4 video: the same task solved side by side by several methods. No training.

From the repository root:

    python -m roboarm_mujoco.rl.render_video --tasks one_obstacle:1005 cluttered:1003 narrow_passage:1022

Each panel replays one method on the same start/goal pair, in real time (50
control steps per second of simulated time, 25 frames per second):
    going straight   straight to the goal, no learning
    PPO, straight    the policy trained with the straight-line reward (--straight-model)
    PPO, geodesic    the policy trained with the geodesic reward (--geodesic-model)
The arm is drawn with the capsules the collision check uses; the goal pose is
the faint arm; the blue line is the path of the arm's end. Each panel ends with its outcome.

The tasks are chosen by the caller. The default ones are tasks where the
geodesic policy succeeds and the other two collide (compare_20261210_080214):
SELECTED examples, not typical ones. Say so when showing the video.

Writes rl/results/video_<date>_<time>.mp4 (a new file every run).
"""
import argparse
import datetime
import glob
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib import patches                       # noqa: E402

from roboarm_mujoco.environments import draw_layouts  # noqa: E402
from roboarm_mujoco.environments.layout import load_layout  # noqa: E402
from roboarm_mujoco.rl import arm_env                 # noqa: E402
from roboarm_mujoco.rl.arm_env import ReachEnv        # noqa: E402
from roboarm_mujoco.rl.train_ppo import HERE, straight_action  # noqa: E402

FPS = 25
EVERY = 2                    # control steps per frame: 50 steps/s / 25 fps = real time
HOLD_S = 1.5                 # seconds the last frame stays on screen
OUTCOME_COLOR = {"success": "#2e7d32", "collision": "#c62828", "timeout": "#ef6c00"}
PART_COLORS = ["#455a64", "#546e7a", "#607d8b", "#78909c", "#90a4ae", "#90a4ae"]
DEFAULT_STRAIGHT = "ppo_split2v2_easy-one_obstacle-cluttered_seed0_*"
DEFAULT_GEODESIC = "ppo_split2v2_geodesic_easy-one_obstacle-cluttered_seed0_*"


def one_folder(pattern):
    found = sorted(glob.glob(str(HERE / "results" / pattern))) or sorted(glob.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"{pattern}: expected one result folder, found {len(found)}")
    return Path(found[0])


def rollout(layout, seed, choose):
    """Joint poses (steps+1, 3), outcome, q_goal of one episode."""
    env = ReachEnv(layout)
    obs, _ = env.reset(seed=seed)
    qs, done = [env.backend.get_state()["q"]], False
    while not done:
        obs, _, terminated, truncated, info = env.step(choose(env, obs))
        qs.append(env.backend.get_state()["q"])
        done = terminated or truncated
    return np.array(qs), info["outcome"], env.q_goal.copy()


def capsules(checker, q):
    sa, sb, radii = checker._parts(np.asarray(q, float)[None])
    return sa[0], sb[0], radii


def draw_arm(ax, checker, q, alpha=1.0, colors=PART_COLORS):
    for a, b, r, c in zip(*capsules(checker, q), colors):
        d = b - a
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * r
        ax.add_patch(patches.Polygon([a + n, b + n, b - n, a - n], closed=True, fc=c, ec="none", alpha=alpha, zorder=7))
        for p in (a, b):
            ax.add_patch(patches.Circle(p, r, fc=c, ec="none", alpha=alpha, zorder=7))


def background(ax, rows, title):
    draw_layouts.draw(ax, rows, title)
    home = [l for l in ax.lines if l.get_label() == "arm at home pose"]
    if home:                                          # draw() adds the home arm last (3 lines): not wanted here
        for line in ax.lines[ax.lines.index(home[0]):]:
            line.remove()
    ax.set_xlabel("")
    ax.set_ylabel("")


def main(argv=None):
    p = argparse.ArgumentParser(description="Video: going straight vs PPO (straight reward) vs PPO (geodesic reward).")
    p.add_argument("--tasks", nargs="+", default=["one_obstacle:1005", "cluttered:1003", "narrow_passage:1022"],
                   help="layout:task_seed, e.g. cluttered:1003")
    p.add_argument("--straight-model", default=DEFAULT_STRAIGHT, help="result folder (pattern) of a straight-reward model")
    p.add_argument("--geodesic-model", default=DEFAULT_GEODESIC, help="result folder (pattern) of a geodesic-reward model")
    p.add_argument("--out", default="", help="output .mp4 (default: rl/results/video_<date>_<time>.mp4)")
    args = p.parse_args(argv)

    from stable_baselines3 import PPO
    models = {name: PPO.load(one_folder(pat) / "model.zip", device="cpu")
              for name, pat in (("straight", args.straight_model), ("geodesic", args.geodesic_model))}
    methods = [("going straight (no learning)", straight_action),
               ("PPO, straight-line reward", lambda _e, o: models["straight"].predict(o, deterministic=True)[0]),
               ("PPO, geodesic reward (heat method)", lambda _e, o: models["geodesic"].predict(o, deterministic=True)[0])]

    out = Path(args.out) if args.out else HERE / "results" / f"video_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4"
    writer, size = None, None
    for task in args.tasks:
        name, seed = task.split(":")
        layout = arm_env.EASY.with_name(f"{name}.csv")
        rows = load_layout(layout)
        checker = ReachEnv(layout).backend._checker
        runs = [rollout(layout, int(seed), choose) for _, choose in methods]
        print(f"{name} task {seed}: " + ", ".join(f"{m}: {o} ({len(q) - 1} steps)" for (m, _), (q, o, _) in zip(methods, runs)))
        frames = max(len(q) for q, _, _ in runs)
        held = "held out: never seen in training" if name not in ("easy", "one_obstacle", "cluttered") else "training layout"
        for k in list(range(0, frames, EVERY)) + [frames - 1] * int(HOLD_S * FPS):
            fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4), dpi=100)
            fig.suptitle(f"Layout '{name}' ({held}), task {seed}: same start and goal for all three", fontsize=15)
            for ax, (label, _), (qs, outcome, q_goal) in zip(axes, methods, runs):
                background(ax, rows, label)
                i = min(k, len(qs) - 1)
                draw_arm(ax, checker, q_goal, alpha=0.18)
                tcp = np.array([capsules(checker, q)[1][2] for q in qs[:i + 1]])
                ax.plot(tcp[:, 0], tcp[:, 1], color="#1565c0", lw=1.5, zorder=6)
                draw_arm(ax, checker, qs[i])
                ended = i == len(qs) - 1
                ax.text(0.02, 0.96, f"t = {i * arm_env.S.CONTROL_DT:.2f} s" + (f"   {outcome.upper()}" if ended else ""),
                        transform=ax.transAxes, fontsize=13, va="top", weight="bold",
                        color=OUTCOME_COLOR.get(outcome, "black") if ended else "black", zorder=10)
            fig.text(0.5, 0.01, "Selected task where the geodesic-reward policy succeeds. Faint arm = goal pose; "
                     "blue line = path of the arm's end. Planar arm, kinematic simulation (seed 0 models).",
                     ha="center", fontsize=11, color="#555555")
            fig.tight_layout(rect=(0, 0.03, 1, 0.95))
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            plt.close(fig)
            if writer is None:
                size = (img.shape[1], img.shape[0])
                for codec in ("avc1", "mp4v"):         # H.264 plays in PowerPoint; mp4v if it is missing
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), FPS, size)
                    if writer.isOpened():
                        break
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"saved {out}")


if __name__ == "__main__":
    main()

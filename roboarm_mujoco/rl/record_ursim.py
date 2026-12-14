"""Record a video of URSim's UR10e playing PPO paths (CSVs from export_paths.py).

From the repository root, with URSim running and the robot powered on:

    python -m roboarm_mujoco.rl.record_ursim <path1.csv> [<path2.csv> ...] --host 127.0.0.1
    python -m roboarm_mujoco.rl.record_ursim --tasks easy:1008 cluttered:1003 --every 10 --speed 0.5 --acceleration 1.0

--tasks runs the trained policy (--model, default: geodesic reward, seed 0) on
those evaluation tasks directly, so no CSV export is needed. Beside URSim a map
shows the RL layout with the planar arm at the robot's actual joint angles
(read live from URSim), because URSim has no obstacles. The moves to each
start pose are not in the video.

For each path: the robot moves to the path's start, then plays it with
ur10e_send.execute (one moveJ per waypoint, the same safety rules: you type
"yes" before each motion). Meanwhile PolyScope's screen is read from URSim's
VNC server (port 5900, no password) and the Robot panel of the Installation
screen is cropped into rl/results/ursim_<date>_<time>.mp4, with a caption.
Leave PolyScope on a screen that shows the robot (Installation > Safety, or
Move) and do not click in it while recording.

What the video shows: the policy's joint angles replayed on the UR10e. The
policy was trained on the default planar arm, not on the UR10e cell, and
URSim has no obstacles. For URSim only.
"""
import argparse
import datetime
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# The policies were trained on the DEFAULT arm profile. roboarm's config is read once per
# process, so it must be loaded (through arm_env) before ur10e_send, which selects the UR10e
# profile for anything imported after it. ur10e.py and ur10e_send.py do not use config.
from roboarm_mujoco.rl import arm_env  # noqa: F401
from roboarm_mujoco.rl import send_rl_path
from roboarm_mujoco.rl.train_ppo import HERE
import ur10e_send                     # noqa: E402  (on sys.path through send_rl_path)
import ur10e                          # noqa: E402

FPS = 15
CROP = (190, 105, 880, 682)           # x0, y0, x1, y1 of PolyScope's Robot panel at 1280 x 800 (zoom slider cut off)
MAP_W = 840                           # px, width of the layout map beside URSim
BAR = 74                              # px, caption bar


class VNC:
    """Minimal VNC (RFB 3.8) reader: no password, raw encoding, 32-bit pixels."""

    def __init__(self, host, port=5900):
        s = self.s = socket.create_connection((host, port), timeout=10)
        self._read(12)
        s.sendall(b"RFB 003.008\n")
        if 1 not in self._read(self._read(1)[0]):
            raise RuntimeError("the VNC server wants a password")
        s.sendall(b"\x01")
        if struct.unpack(">I", self._read(4))[0] != 0:
            raise RuntimeError("VNC handshake failed")
        s.sendall(b"\x01")                                  # shared: the browser view stays open
        self.w, self.h = struct.unpack(">HH", self._read(4))
        self._read(16)
        self._read(struct.unpack(">I", self._read(4))[0])
        s.sendall(b"\x00\x00\x00\x00" + struct.pack(">BBBBHHHBBB3x", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0))
        s.sendall(struct.pack(">BxHi", 2, 1, 0))
        self.fb = np.zeros((self.h, self.w, 3), np.uint8)

    def _read(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.s.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("VNC closed")
            buf += chunk
        return buf

    def frame(self):
        """The whole screen now, RGB (h, w, 3)."""
        self.s.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, self.w, self.h))
        while True:
            kind = self._read(1)[0]
            if kind == 0:
                self._read(1)
                for _ in range(struct.unpack(">H", self._read(2))[0]):
                    x, y, w, h, enc = struct.unpack(">HHHHi", self._read(12))
                    if enc != 0:
                        raise RuntimeError(f"unexpected VNC encoding {enc}")
                    px = np.frombuffer(self._read(w * h * 4), np.uint8).reshape(h, w, 4)
                    self.fb[y:y + h, x:x + w] = px[:, :, 2::-1]
                return self.fb.copy()
            if kind == 2:
                continue
            if kind == 3:
                self._read(3)
                self._read(struct.unpack(">I", self._read(4))[0])
                continue
            if kind == 1:
                self._read(3)
                self._read(6 * struct.unpack(">H", self._read(2))[0])
                continue
            raise RuntimeError(f"unknown VNC message {kind}")


class Recorder(threading.Thread):
    def __init__(self, host, out, with_map):
        super().__init__(daemon=True)
        self.vnc, self.out, self.caption, self.running = VNC(host), out, ("", ""), True
        self.paused, self.scene, self.frames = True, None, 0
        self.rtde = None
        if with_map:
            from rtde_receive import RTDEReceiveInterface
            self.rtde = RTDEReceiveInterface(host)

    def run(self):
        x0, y0, x1, y1 = CROP
        h = y1 - y0
        size = (x1 - x0 + (MAP_W if self.rtde else 0), h + BAR)
        writer = None
        for codec in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(self.out), cv2.VideoWriter_fourcc(*codec), FPS, size)
            if writer.isOpened():
                break
        recorded, last = 0.0, time.perf_counter()
        while self.running:
            now = time.perf_counter()
            if self.paused:                                      # moving to a start pose: not in the video
                last = now
                time.sleep(0.05)
                continue
            recorded += now - last
            last = now
            parts = [self.vnc.frame()[y0:y1, x0:x1]]
            if self.rtde and self.scene:
                parts.append(self.scene.draw(np.array(self.rtde.getActualQ())))
            bar = np.full((BAR, size[0], 3), 255, np.uint8)
            top, bottom = self.caption
            cv2.putText(bar, top, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(bar, bottom, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
            frame = cv2.cvtColor(np.vstack([bar, np.hstack(parts)]), cv2.COLOR_RGB2BGR)
            while self.frames < int(recorded * FPS) + 1:          # keep real time: repeat if capture was slow
                writer.write(frame)
                self.frames += 1
            time.sleep(max(0.0, self.frames / FPS - recorded - (time.perf_counter() - last)))
        writer.release()


class LayoutMap:
    """The layout of the RL simulation, with the planar arm at the robot's ACTUAL joint
    angles (read from URSim): URSim itself has no obstacles."""

    def __init__(self, layout, goal_q2d, height):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from roboarm_mujoco.environments.layout import load_layout
        from roboarm_mujoco.rl.arm_env import ReachEnv
        from roboarm_mujoco.rl.render_video import background, capsules
        self.capsules = capsules
        self.checker = ReachEnv(layout).backend._checker
        fig, ax = plt.subplots(figsize=(MAP_W / 100, height / 100), dpi=100)
        background(ax, load_layout(layout), "")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        fig.canvas.draw()
        self.bg = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        (ax0, ay0), (ax1, ay1) = ax.transData.transform([(0, 0), (1, 1)])
        self.sx, self.ox, self.sy, self.oy = ax1 - ax0, ax0, -(ay1 - ay0), height - ay0
        plt.close(fig)
        self.goal = capsules(self.checker, goal_q2d)
        self.trail = []

    def px(self, p):
        return int(round(self.ox + self.sx * p[0])), int(round(self.oy + self.sy * p[1]))

    def _arm(self, img, caps, color, extra=0):
        for a, b, r in zip(*caps):
            cv2.line(img, self.px(a), self.px(b), color, max(1, int(2 * r * self.sx) + extra), cv2.LINE_AA)

    def draw(self, q_ur):
        img = self.bg.copy()
        self._arm(img, self.goal, (200, 200, 195))
        caps = self.capsules(self.checker, -q_ur[1:4])           # UR shoulder, elbow, wrist 1 -> planar angles
        self.trail.append(self.px(caps[1][2]))
        if len(self.trail) > 1:
            cv2.polylines(img, [np.array(self.trail)], False, (21, 101, 192), 2, cv2.LINE_AA)
        self._arm(img, caps, (17, 17, 17), 3)
        self._arm(img, caps, (255, 230, 0))
        return img


def main(argv=None):
    p = argparse.ArgumentParser(description="Record URSim's UR10e playing PPO paths.")
    p.add_argument("csv", nargs="*", help="*_success.csv files from export_paths.py")
    p.add_argument("--tasks", nargs="*", default=[], help="layout:task_seed, run with --model (no CSV needed)")
    p.add_argument("--model", default="ppo_split2v2_geodesic_easy-one_obstacle-cluttered_seed0_*",
                   help="result folder (pattern) of the policy for --tasks")
    p.add_argument("--no-map", action="store_true", help="only URSim, no layout map beside it")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--every", type=int, default=8, help="send every n-th row (fewer stops)")
    p.add_argument("--speed", type=float, default=0.3, help=f"rad/s (max {ur10e_send.MAX_SPEED})")
    p.add_argument("--acceleration", type=float, default=0.6, help=f"rad/s^2 (max {ur10e_send.MAX_ACCELERATION})")
    p.add_argument("--label", default="PPO, geodesic reward", help="method name in the caption")
    args = p.parse_args(argv)
    if not 0 < args.speed <= ur10e_send.MAX_SPEED or not 0 < args.acceleration <= ur10e_send.MAX_ACCELERATION:
        p.error("speed or acceleration out of range")
    if not args.csv and not args.tasks:
        p.error("give CSV files or --tasks")
    for f in args.csv:
        if not Path(f).stem.endswith("_success"):
            p.error(f"{f}: only paths that ended in success")

    from roboarm_mujoco.rl import arm_env
    jobs = []                                    # (layout name, task, planar path (K, 3), seconds in the RL sim)
    for f in args.csv:
        path2d, sim_time = send_rl_path.load_path(f, args.every)
        lay, _, task = Path(f).stem.replace("_success", "").partition("_task")
        jobs.append((lay, task, path2d, sim_time))
    if args.tasks:
        from stable_baselines3 import PPO
        from roboarm_mujoco.rl.render_video import one_folder, rollout
        model = PPO.load(one_folder(args.model) / "model.zip", device="cpu")
        for spec in args.tasks:
            lay, task = spec.split(":")
            qs, outcome, _ = rollout(arm_env.EASY.with_name(f"{lay}.csv"), int(task), lambda _e, o: model.predict(o, deterministic=True)[0])
            if outcome != "success":
                p.error(f"{spec}: the policy's episode ends in {outcome}; only successful paths are sent")
            keep = list(range(0, len(qs), args.every)) + ([len(qs) - 1] if (len(qs) - 1) % args.every else [])
            jobs.append((lay, task, qs[keep], (len(qs) - 1) * arm_env.S.CONTROL_DT))

    out = HERE / "results" / f"ursim_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4"
    with_map = not args.no_map
    rec = Recorder(args.host, out, with_map)
    rec.start()
    try:
        for lay, task, path2d, sim_time in jobs:
            ur, _ = ur10e.path_to_ur(path2d)
            layout = arm_env.EASY.with_name(f"{lay}.csv")
            held = "training layout" if lay in ("easy", "one_obstacle", "cluttered") else "held out, never seen in training"
            rec.paused = True
            ur10e_send.execute(args.host, ur, args.speed, args.acceleration, True, np.radians(2.0))
            if with_map and layout.exists():
                rec.scene = LayoutMap(layout, path2d[-1], CROP[3] - CROP[1])
            else:
                rec.scene = None
            rec.caption = (f"UR10e in URSim - {args.label} - layout '{lay}' ({held}), task {task}",
                           f"Left: Universal Robots' simulator. Right: the same joint angles in the RL layout "
                           f"(URSim has no obstacles). Path {sim_time:.2f} s in the RL sim, slowed to {args.speed} rad/s.")
            rec.paused = False
            ur10e_send.execute(args.host, ur, args.speed, args.acceleration, False, np.radians(2.0))
            time.sleep(0.8)
    finally:
        rec.running = False
        rec.join()
    print(f"saved {out} ({rec.frames / FPS:.0f} s)")


if __name__ == "__main__":
    main()

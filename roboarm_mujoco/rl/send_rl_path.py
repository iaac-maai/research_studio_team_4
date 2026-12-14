"""Send one PPO path (a CSV from export_paths.py) to URSim. PRINT ONLY by default.

From the repository root:

    python -m roboarm_mujoco.rl.send_rl_path <path.csv>                                    # print only
    python -m roboarm_mujoco.rl.send_rl_path <path.csv> --host 127.0.0.1 --to-start --execute
    python -m roboarm_mujoco.rl.send_rl_path <path.csv> --host 127.0.0.1 --execute

The CSV has columns t, q1, q2, q3 (s, rad): the planar arm's shoulder, elbow and
wrist 1. They are turned into UR10e joints with roboarm/ur10e.py (base 0, wrist 2
90 deg, as for the planner's path) and sent with ur10e_send.execute: the same
safety rules (needs --host AND --execute AND typing "yes", low speed, Ctrl+C stops).

What this shows, and what it does not:
* It replays the policy's JOINT ANGLES on the UR10e. The policy was trained on
  the default planar arm (about 5 m long) in a layout from environments/, not on
  the UR10e and not in the UR10e cell. "Collision-free" was checked only there.
* Only paths that ended in success are accepted.
* The policy moves every 0.02 s. One moveJ per row would stop 50 times a second,
  so only every --every-th row is sent (plus the last one).
* For URSim only. Never on the lab robot (see roboarm/docs/ursim_ur10e.md).
"""
import argparse
from pathlib import Path

import numpy as np

from roboarm_mujoco import paths  # noqa: F401  (side effect: roboarm/ on sys.path)
import ur10e_send                 # noqa: E402  (sets the UR10e profile itself)
import ur10e                      # noqa: E402


def load_path(csv_path, every):
    """Rows of the CSV -> (planar path (K, 3), simulated duration in s)."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 4:
        raise ValueError("expected columns t, q1, q2, q3")
    keep = list(range(0, len(data), every))
    if keep[-1] != len(data) - 1:
        keep.append(len(data) - 1)
    return data[keep, 1:], float(data[-1, 0])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Send one PPO path (CSV t,q1,q2,q3) to URSim.")
    ap.add_argument("csv", help="a *_success.csv file from export_paths.py")
    ap.add_argument("--every", type=int, default=5, help="send every n-th row (default 5 = every 0.1 s)")
    ap.add_argument("--speed", type=float, default=ur10e_send.DEFAULT_SPEED,
                    help=f"rad/s (max {ur10e_send.MAX_SPEED})")
    ap.add_argument("--acceleration", type=float, default=ur10e_send.DEFAULT_ACCELERATION,
                    help=f"rad/s^2 (max {ur10e_send.MAX_ACCELERATION})")
    ap.add_argument("--host", default="", help="URSim IP. Without it: print only, nothing is connected")
    ap.add_argument("--execute", action="store_true", help="really send motions (needs --host)")
    ap.add_argument("--to-start", action="store_true", help="only move to the first waypoint")
    ap.add_argument("--start-tolerance", type=float, default=np.radians(2.0), help="rad")
    args = ap.parse_args(argv)
    if not Path(args.csv).stem.endswith("_success"):
        ap.error("only paths that ended in success are sent (file name must end in _success.csv)")
    if args.every < 1:
        ap.error("--every must be at least 1")
    if not 0 < args.speed <= ur10e_send.MAX_SPEED or not 0 < args.acceleration <= ur10e_send.MAX_ACCELERATION:
        ap.error("speed or acceleration out of range")
    if args.execute and not args.host:
        ap.error("--execute needs --host")

    path2d, sim_time = load_path(args.csv, args.every)
    ur, warnings = ur10e.path_to_ur(path2d)        # raises ValueError outside the joint limits
    print(f"PPO path {Path(args.csv).name}: {sim_time:.2f} s in the RL simulation, "
          f"{len(ur)} waypoints sent (every {args.every}th row)")
    print("UR10e joint path (degrees): base, shoulder, elbow, wrist 1, wrist 2, wrist 3")
    for q in ur:
        print("     " + "  ".join(f"{v:8.2f}" for v in np.degrees(q)))
    print(f"speed {args.speed} rad/s, acceleration {args.acceleration} rad/s^2: about "
          f"{ur10e.estimated_duration(ur, args.speed, args.acceleration):.0f} s of motion (plus stops)")
    print("warnings:" if warnings else "warnings: none")
    for w in warnings:
        print("  - " + w)
    print("Note: joint angles of a policy trained on the default planar arm, replayed on the UR10e.")

    if not (args.host and args.execute):
        print("\nPRINT ONLY: nothing was connected or sent.")
        return
    ur10e_send.execute(args.host, ur, args.speed, args.acceleration, args.to_start, args.start_tolerance)


if __name__ == "__main__":
    main()

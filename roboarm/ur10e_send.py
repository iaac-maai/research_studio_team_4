"""
ur10e_send.py - plan the pick-and-place with the UR10e profile and send it, as
joint moves (moveJ), to URSim through ur_rtde. PRINT ONLY by default.

    python ur10e_send.py                                   # print only: plan, convert, print; connects to nothing
    python ur10e_send.py --host 127.0.0.1 --to-start --execute    # URSim: move slowly to the first waypoint
    python ur10e_send.py --host 127.0.0.1 --execute               # URSim: run the whole path slowly

Safety (see docs/ursim_ur10e.md):
  * Meant for URSim. Never run it against the lab robot without the lab's
    procedure, a supervisor at the emergency stop and the robot's own safety
    configuration checked in PolyScope.
  * Nothing moves without --host AND --execute AND typing "yes".
  * Low speed and acceleration by default (0.10 rad/s, 0.20 rad/s^2); values
    above MAX_SPEED / MAX_ACCELERATION are refused.
  * The robot must already be at the first waypoint (within --start-tolerance);
    otherwise use --to-start first. Ctrl+C stops the motion (stopJ) and the script.
  * The person is NOT tracked here: the path is planned for the static scene.
  * The gripper is not commanded: grasp / release steps are only printed.

How a waypoint is sent: one blocking moveJ(q, speed, acceleration) per waypoint,
the single-target form documented in ur_rtde's quick start
(https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/quick_start.html).
The robot stops briefly at each waypoint; slower, but no blending is assumed.
"""
import argparse
import os
import sys

# The UR10e profile must be chosen before config.py is imported (see profiles.py).
if os.environ.get("ROBOARM_PROFILE", "ur10e") != "ur10e":
    sys.exit("ur10e_send.py uses the UR10e profile; unset ROBOARM_PROFILE or set it to 'ur10e'.")
os.environ["ROBOARM_PROFILE"] = "ur10e"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np  # noqa: E402

import ur10e  # noqa: E402

DEFAULT_SPEED = 0.10          # rad/s of the leading joint
DEFAULT_ACCELERATION = 0.20   # rad/s^2
MAX_SPEED = 0.50              # refused above this (UR family maximum is far higher: +-180 deg/s)
MAX_ACCELERATION = 1.0


def plan_ur_steps(seed, wrist3):
    """Plan the task in 2D (UR10e profile) and convert it. Returns (steps, warnings) where
    steps is a list of ("move", label, ur_path (K, 6)) or ("gripper", label, closed)."""
    from pick_place import GripperAction, Move
    from simulation import Simulation
    sim = Simulation(seed=seed)
    sim.request_plan()
    sim._worker.join()
    sim.update(0.0)
    if sim.state != "ready":
        raise RuntimeError(f"planning failed: {sim.plan.message if sim.plan else sim.status}")
    steps, warnings = [], []
    for i, step in enumerate(sim.plan.steps):
        if isinstance(step, Move):
            label = step.label or step.kind
            ur, w = ur10e.path_to_ur(step.path, wrist3=wrist3)
            steps.append(("move", f"{i + 1}. {label}", ur))
            warnings += [f"step {i + 1} ({label}): {x}" for x in w]
        elif isinstance(step, GripperAction):
            label = step.label or f"{step.action} at {step.station}"
            steps.append(("gripper", f"{i + 1}. {label}", step.action == "close"))
    return steps, warnings


def waypoints(steps):
    """All UR waypoints in order, skipping a waypoint equal to the previous one."""
    out = []
    for kind, _, data in steps:
        if kind == "move":
            for q in data:
                if not out or np.max(np.abs(q - out[-1])) > 1e-9:
                    out.append(q)
    return np.array(out)


def print_plan(steps, warnings, speed, acceleration):
    path = waypoints(steps)
    print("UR10e joint path (degrees): base, shoulder, elbow, wrist 1, wrist 2, wrist 3")
    for kind, label, data in steps:
        if kind == "gripper":
            print(f"  {label}: gripper {'CLOSE' if data else 'OPEN'}  (not commanded by this script)")
            continue
        print(f"  {label}: {len(data)} waypoints")
        for q in data:
            print("     " + "  ".join(f"{v:8.2f}" for v in np.degrees(q)))
    print(f"\n{len(path)} waypoints in total; largest joint travel "
          f"{np.degrees(np.sum(np.abs(np.diff(path, axis=0)), axis=0)).max():.0f} deg")
    print(f"speed {speed} rad/s, acceleration {acceleration} rad/s^2: "
          f"about {ur10e.estimated_duration(path, speed, acceleration):.0f} s of motion (plus stops)")
    print("warnings:" if warnings else "warnings: none")
    for w in warnings:
        print("  - " + w)
    return path


def confirm(prompt):
    return input(prompt + ' Type "yes" to continue: ').strip() == "yes"


def execute(host, path, speed, acceleration, to_start, start_tolerance):
    from rtde_control import RTDEControlInterface as RTDEControl      # only imported when executing
    from rtde_receive import RTDEReceiveInterface as RTDEReceive
    rtde_r = RTDEReceive(host)
    rtde_c = RTDEControl(host)
    try:
        actual = np.array(rtde_r.getActualQ())
        print("robot now (deg):  " + "  ".join(f"{v:8.2f}" for v in np.degrees(actual)))
        print("first waypoint:   " + "  ".join(f"{v:8.2f}" for v in np.degrees(path[0])))
        off = float(np.max(np.abs(actual - path[0])))
        if to_start:
            if not confirm(f"Move to the first waypoint ({np.degrees(off):.1f} deg away) at {speed} rad/s?"):
                return
            rtde_c.moveJ(list(path[0]), speed, acceleration)
            print("at the first waypoint.")
            return
        if off > start_tolerance:
            print(f"The robot is {np.degrees(off):.1f} deg away from the first waypoint: run with --to-start first.")
            return
        if not confirm(f"Run {len(path)} waypoints at {speed} rad/s?"):
            return
        for k, q in enumerate(path[1:], start=1):
            rtde_c.moveJ(list(q), speed, acceleration)
            print(f"  waypoint {k}/{len(path) - 1}")
        print("done.")
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping the robot.")
        rtde_c.stopJ(2.0)
    finally:
        rtde_c.stopScript()
        rtde_c.disconnect()
        rtde_r.disconnect()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Plan with the UR10e profile; print the path or send it to URSim.")
    ap.add_argument("--seed", type=int, default=0, help="planner seed (repeatable path)")
    ap.add_argument("--wrist3", type=float, default=0.0, help="wrist 3 angle (rad), held constant")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help=f"rad/s (max {MAX_SPEED})")
    ap.add_argument("--acceleration", type=float, default=DEFAULT_ACCELERATION, help=f"rad/s^2 (max {MAX_ACCELERATION})")
    ap.add_argument("--host", default="", help="URSim / robot IP. Without it: print only, nothing is connected")
    ap.add_argument("--execute", action="store_true", help="really send motions (needs --host)")
    ap.add_argument("--to-start", action="store_true", help="only move to the first waypoint")
    ap.add_argument("--start-tolerance", type=float, default=np.radians(2.0),
                    help="rad: how close the robot must be to the first waypoint")
    args = ap.parse_args(argv)

    if not 0 < args.speed <= MAX_SPEED:
        ap.error(f"--speed must be in (0, {MAX_SPEED}] rad/s")
    if not 0 < args.acceleration <= MAX_ACCELERATION:
        ap.error(f"--acceleration must be in (0, {MAX_ACCELERATION}] rad/s^2")
    if args.execute and not args.host:
        ap.error("--execute needs --host")

    steps, warnings = plan_ur_steps(args.seed, args.wrist3)
    path = print_plan(steps, warnings, args.speed, args.acceleration)
    if not args.host:
        print("\nPRINT ONLY: nothing was connected or sent.")
        return 0
    if not args.execute:
        print(f"\n--host {args.host} given without --execute: nothing was connected or sent.")
        return 0
    execute(args.host, path, args.speed, args.acceleration, args.to_start, args.start_tolerance)
    return 0


if __name__ == "__main__":
    sys.exit(main())

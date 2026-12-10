"""
repulsive_ur10e.py - the pick-and-place for the UR10e (profile "ur10e"), planned with the
ordinary geodesic planner (beta = 0) and with the repulsive geodesic (beta > 0), with a
kneeling worker between the two benches. Exports both as UR10e joint paths (the same
conversion as ur10e_send.py) so they can be run in URSim.

    python repulsive_ur10e.py              # plan both, check, print metrics, write results/

DEMO SCENE (assumptions for this comparison, not the lab layout): benches moved apart
(A at x = 0.33 m, B at x = 0.95 m, narrow tops) so a kneeling worker (1.0 m tall, body
0.30 m wide, standing still) fits between them; the arm carries the box over the worker.
The worker is a hard obstacle (2 cm planning margin) in both runs; only the repulsive run
also pays the cost 1 + beta/d^2 and shortcuts its path without raising that cost.
Writes results/repulsive_ur10e_beta<b>.npz and results/repulsive_ur10e.csv.
"""
import csv
import os
import sys
import time

if os.environ.get("ROBOARM_PROFILE", "ur10e") != "ur10e":
    sys.exit("repulsive_ur10e.py uses the UR10e profile; unset ROBOARM_PROFILE or set it to 'ur10e'.")
os.environ["ROBOARM_PROFILE"] = "ur10e"

import numpy as np  # noqa: E402

import config as cfg  # noqa: E402

# --- demo scene (see the docstring) ---------------------------------------------------- #
cfg.STATIONS = {
    "A": {"x": 0.33, "table": (0.27, 0.39), "top": 0.75},
    "B": {"x": 0.95, "table": (0.89, 1.01), "top": 0.75},
}
cfg.GEODESIC_EXTRA_MARGINS = (0.005, 0.01, 0.02)   # the default (2-10 cm) is sized for the big default arm
WORKER_X, WORKER_HEIGHT, WORKER_RADIUS = 0.64, 1.0, 0.15
BETAS = (0.0, 0.08)
NEAR = 0.10                                         # m: "close to the worker" in this small cell
SEED = 0

import ur10e  # noqa: E402
from environment import Environment  # noqa: E402
from pick_place import GripperAction, Move, TaskPlanner  # noqa: E402
from repulsion import PersonRepulsion, arm_person_gap, densify_path, static_person  # noqa: E402
from robot import PlanarArm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def worker():
    return static_person(WORKER_X, name="Worker", height=WORKER_HEIGHT, radius=WORKER_RADIUS)


def plan(beta, seed=SEED):
    robot, env = PlanarArm(), Environment.default()
    person = worker()
    env.humans = [person]
    rep = PersonRepulsion(robot, person, beta) if beta > 0 else None
    tp = TaskPlanner(robot, env, rng=np.random.default_rng(seed), backend="geodesic_heat", repulsion=rep)
    t0 = time.perf_counter()
    result = tp.plan_pick_and_place(np.radians(cfg.HOME_CONFIG_DEG[:3]))
    if not result.success:
        raise RuntimeError(f"beta={beta}: {result.message}")
    return robot, env, person, result, time.perf_counter() - t0


def measure(robot, person, steps):
    """Over every move: joint length (rad), closest gap (m), share of the motion within NEAR,
    and the lowest point of the tool (m, floor = 0)."""
    total = near = 0.0
    gap_min, tcp_min = np.inf, np.inf
    for st in steps:
        if not isinstance(st, Move) or len(st.path) < 2:
            continue
        fo = robot.finger_closed if st.held is not None else robot.finger_open
        D = densify_path(st.path, 20)
        s = np.linalg.norm(np.diff(D, axis=0), axis=1)
        g = arm_person_gap(robot, person, D, fo, st.held)
        total += s.sum()
        near += np.sum(s * ((g[:-1] < NEAR) | (g[1:] < NEAR)))
        gap_min = min(gap_min, g.min())
        tcp_min = min(tcp_min, robot.tcp(D)[:, 1].min())
    return {"length_rad": total, "min_gap_m": gap_min, "share_near": near / total, "tcp_min_y_m": tcp_min}


def export(steps):
    """UR waypoints (K, 6), the plan step of each, and the UR conversion warnings."""
    path, step_of, warnings = [], [], []
    for i, st in enumerate(steps):
        if isinstance(st, Move):
            ur, w = ur10e.path_to_ur(st.path)
            warnings += [f"step {i + 1}: {x}" for x in w]
            for q in ur:
                if not path or np.max(np.abs(q - path[-1])) > 1e-9:
                    path.append(q)
                    step_of.append(i)
    return np.array(path), np.array(step_of), warnings


def main():
    rows = []
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for beta in BETAS:
        robot, env, person, result, dt = plan(beta)
        m = measure(robot, person, result.steps)
        path, step_of, warnings = export(result.steps)
        kinds = [("gripper:" + s.action) if isinstance(s, GripperAction) else s.kind for s in result.steps]
        held = [None if not isinstance(s, Move) or s.held is None else
                np.concatenate([s.held.half_size, s.held.rel_pos, [s.held.rel_angle]]) for s in result.steps]
        held_arr = np.array([h if h is not None else np.full(5, np.nan) for h in held])
        out = os.path.join(HERE, "results", f"repulsive_ur10e_beta{beta:g}.npz")
        np.savez(out, path=path, step_of=step_of, kinds=np.array(kinds), held=held_arr, beta=beta,
                 worker=np.array([WORKER_X, WORKER_HEIGHT, WORKER_RADIUS]),
                 stations=np.array([[cfg.STATIONS[k]["x"], *cfg.STATIONS[k]["table"], cfg.STATIONS[k]["top"]]
                                    for k in "AB"]))
        dur = ur10e.estimated_duration(path, 0.10, 0.20)
        row = {"beta": beta, "plan_time_s": round(dt, 1), "waypoints": len(path),
               "est_duration_s": round(dur, 1), "warnings": len(warnings), **{k: round(v, 4) for k, v in m.items()}}
        rows.append(row)
        print(row)
        for w in warnings:
            print("   warning:", w)
        if m["tcp_min_y_m"] < cfg.STATIONS["A"]["top"]:
            print(f"   WARNING: the tool goes below the bench tops ({m['tcp_min_y_m']:.3f} m)")
        print("   ->", out)
    with open(os.path.join(HERE, "results", "repulsive_ur10e.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

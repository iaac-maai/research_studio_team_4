"""
repulsive_experiment.py - does the repulsive cost (repulsion.py) make the arm keep
farther from a person, and what does it cost in path length and time?

Scene: the default layout, empty gripper, a crouching worker (1.2 m tall, standing
still) between the robot and table B, so the arm has to swing over them. The
worker is a hard obstacle with the usual planning margin (as in the "replan"
policy). Query: from a pose above table A to a pose above table B. The pose above
B itself reaches over the worker, so the smallest gap is often set by the goal;
the clearer measure is how much of the motion is spent close to the worker.
For each beta the geodesic planner (heat, and Dijkstra as ground truth) plans
the motion. The raw grid path is measured (no shortcutting: an ordinary
shortcut would straighten the path back towards the person).

    python repulsive_experiment.py                  # default person, 4 betas, figure
    python repulsive_experiment.py --random 10      # + 10 random person positions

Writes results/repulsive_<date>.csv, results/repulsive_random_<date>.csv,
results/repulsive_sweep.png and prints a summary table.
"""
import argparse
import csv
import datetime
import os
import time

import numpy as np

import config as cfg
import geodesic as g
from collision import CollisionChecker
from environment import Environment
from planner import PlanningProblem
from repulsion import PersonRepulsion, arm_person_gap, static_person
from robot import PlanarArm

HERE = os.path.dirname(os.path.abspath(__file__))
BETAS = (0.0, 0.005, 0.02, 0.08)
PERSON_X = 1.1              # m along the floor: under the arm's way to table B
PERSON_HEIGHT = 1.2         # m: a crouching worker (a standing one blocks the pose above B)
NEAR = 0.3                  # m: "close to the worker"


def station_pose(robot, checker, station, rng, height=0.5):
    """A collision-free pose with the gripper pointing down, `height` m above the table."""
    st = cfg.STATIONS[station]
    target = np.array([st["x"], st["top"] + height])
    for q in robot.ik_solutions(target, np.radians(cfg.GRASP_ANGLE_DEG), rng):
        if checker.is_valid(q):
            return q
    raise RuntimeError(f"no free pose above {station}")


def scene(person_x):
    robot, env = PlanarArm(), Environment.default()
    person = static_person(person_x, height=PERSON_HEIGHT)
    env.humans = [person]
    checker = CollisionChecker(robot, env, margin=cfg.PLANNING_MARGIN)
    return robot, env, person, checker


def measure(robot, person, checker, path, rep, samples=20):
    """Joint length (rad), smallest arm-person gap (m) and repulsive cost of the path."""
    P = np.asarray(path)
    dense = np.concatenate([a + np.linspace(0, 1, samples, endpoint=False)[:, None] * (b - a)
                            for a, b in zip(P[:-1], P[1:])] + [P[-1:]])
    steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    gap = arm_person_gap(robot, person, dense, checker.finger_offset)
    c = rep.cost_of_gap(gap)
    return {"length_rad": float(steps.sum()),
            "min_gap_m": float(gap.min()),
            "goal_gap_m": float(gap[-1]),
            "share_near": float(np.sum(steps * ((gap[:-1] < NEAR) | (gap[1:] < NEAR))) / max(steps.sum(), 1e-12)),
            "cost": float(np.sum(steps * 0.5 * (c[:-1] + c[1:])))}


def run_one(person_x, beta, method, rng_seed=0, cost_beta=None):
    robot, env, person, checker = scene(person_x)
    rng = np.random.default_rng(rng_seed)
    try:
        start, goal = station_pose(robot, checker, "A", rng), station_pose(robot, checker, "B", rng)
    except RuntimeError as exc:                        # the person blocks the pose itself
        return {"person_x": person_x, "beta": beta, "method": method, "success": False,
                "plan_time_s": 0.0, "cost_map_time_s": 0.0, "message": str(exc)}, None, None
    problem = PlanningProblem(checker, robot.lower, robot.upper)
    rep = PersonRepulsion(robot, person, beta, finger_offset=checker.finger_offset)
    planner = g.GeodesicPlanner(method, repulsion=rep)
    t0 = time.perf_counter()
    res = planner.plan(start, [goal], problem)
    row = {"person_x": person_x, "beta": beta, "method": method, "success": res.success,
           "plan_time_s": time.perf_counter() - t0, "cost_map_time_s": rep.last_time,
           "message": res.message}
    if res.success:
        judge = PersonRepulsion(robot, person, BETAS[2] if cost_beta is None else cost_beta,
                                finger_offset=checker.finger_offset)
        row.update(measure(robot, person, checker, res.path, judge))
    return row, res, (robot, env, person, checker)


def write_csv(rows, name):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    return path


def figure(cases, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, axes = plt.subplots(1, len(cases), figsize=(8 * len(cases), 6.2), facecolor="#151515")
    for ax, (title, res, (robot, env, person, checker)) in zip(np.atleast_1d(axes), cases):
        ax.set_facecolor("#151515")
        for name, poly in env.collision_polygons(include_humans=False):
            ax.add_patch(Polygon(poly, closed=True, fc="#3A3A3A", ec="#5A5A5A"))
        ax.add_patch(Polygon(person.polygon(0.0), closed=True, fc="#D9533F", ec="#F08A78", alpha=0.9))
        P = np.asarray(res.path)
        dense = np.concatenate([a + np.linspace(0, 1, 20, endpoint=False)[:, None] * (b - a)
                                for a, b in zip(P[:-1], P[1:])] + [P[-1:]])
        pts = robot.forward_kinematics(dense)                     # (B, n+1, 2)
        for k in range(0, len(pts), max(1, len(pts) // 28)):
            ax.plot(pts[k, :, 0], pts[k, :, 1], color="#F2F2F2", lw=1.2, alpha=0.35)
        tcp = robot.tcp(dense)
        gaps = arm_person_gap(robot, person, dense, checker.finger_offset)
        for k in range(len(tcp) - 1):
            near = min(gaps[k], gaps[k + 1]) < NEAR
            ax.plot(tcp[k:k + 2, 0], tcp[k:k + 2, 1], color="#D9533F" if near else "#FFAD42", lw=5 if near else 3.5)
        for k in np.flatnonzero(gaps < NEAR)[::10]:
            ax.plot(pts[k, :, 0], pts[k, :, 1], color="#D9533F", lw=1.6, alpha=0.6)
        for k in (0, -1):
            ax.plot(pts[k, :, 0], pts[k, :, 1], color="#FFAD42", lw=3)
        steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        share = np.sum(steps * ((gaps[:-1] < NEAR) | (gaps[1:] < NEAR))) / steps.sum()
        ax.set_title(f"{title}\n{100 * share:.0f}% of the motion within {NEAR * 100:.0f} cm of the worker",
                     color="#F2F2F2", fontsize=17,
                     loc="left", family="monospace")
        ax.set_xlim(-3.8, 3.9)
        ax.set_ylim(0, 6.0)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.01, 0.015, f"orange: path of the gripper   red: arm within {NEAR * 100:.0f} cm of the worker   "
             "grey: arm poses along the motion", color="#9D9D9D", fontsize=13, family="monospace")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-x", type=float, default=PERSON_X)
    ap.add_argument("--random", type=int, default=0, help="also N random person positions (beta 0 vs medium)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stamp = datetime.date.today().strftime("%Y%m%d")

    rows, plans = [], {}
    for beta in BETAS:
        for method in ("heat", "dijkstra"):
            row, res, ctx = run_one(args.person_x, beta, method)
            rows.append(row)
            plans[(beta, method)] = (res, ctx)
            print(f"beta={beta:<6g} {method:<8} ok={row['success']!s:<5} "
                  f"len={row.get('length_rad', float('nan')):6.2f} rad  "
                  f"gap={row.get('min_gap_m', float('nan')):5.2f} m  "
                  f"near={100 * row.get('share_near', float('nan')):4.0f}%  "
                  f"cost={row.get('cost', float('nan')):6.2f}  t={row['plan_time_s']:5.2f} s "
                  f"(cost map {row['cost_map_time_s']:.2f} s)")
    print("csv:", write_csv(rows, f"repulsive_{stamp}.csv"))

    hi = BETAS[-1]
    cases = [(f"ordinary geodesic (beta = 0)", *plans[(0.0, "heat")]),
             (f"repulsive geodesic (beta = {hi:g})", *plans[(hi, "heat")])]
    if all(c[1].success for c in cases):
        out = os.path.join(HERE, "results", "repulsive_sweep.png")
        figure(cases, out)
        print("figure:", out)

    if args.random:
        rng = np.random.default_rng(args.seed)
        rrows = []
        for x in rng.uniform(1.0, 1.5, args.random):
            for beta in (0.0, BETAS[-1]):
                row, _, _ = run_one(float(x), beta, "heat")
                rrows.append(row)
                print(f"x={x:4.2f} beta={beta:<6g} ok={row['success']!s:<5} "
                      f"gap={row.get('min_gap_m', float('nan')):5.2f} near={100 * row.get('share_near', float('nan')):3.0f}% "
                      f"len={row.get('length_rad', float('nan')):5.2f}")
        print("csv:", write_csv(rrows, f"repulsive_random_{stamp}.csv"))


if __name__ == "__main__":
    main()

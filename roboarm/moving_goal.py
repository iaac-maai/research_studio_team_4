"""
moving_goal.py - a goal that moves: the drop point on table B slides like a tray on
a conveyor while the arm carries the box towards it. Compares planners on how fast
they catch it.

    python moving_goal.py                                   # 5 seeds x 3 belt speeds x 3 planners
    python moving_goal.py --runs 10 --speeds 0.1,0.3 --planners rrt_connect,geodesic_heat

Scenario
--------
* Start: the arm holds the box just above A (the lift step of a normal pick, planned
  once with RRT-Connect and seed `seed`, so every planner starts from the same pose).
* The target is the pre-place pose above table B: the box centre APPROACH_HEIGHT above
  where it would rest. Its x moves back and forth along MOVING_GOAL_BELT at `speed` m/s
  (a triangle wave; the starting point and direction come from the seed).
  The belt range is the part of table B the arm can reach with the box (x <= ~3.05 m
  on the default scene); the table itself does not move, so the free cells do not
  change during a run: only the goal does.
* Loop (simulated time, step MOVING_GOAL_DT): the arm follows its current path at
  JOINT_SPEED. Every MOVING_GOAL_PERIOD s, or when the path ends, it checks whether
  the tool is within MOVING_GOAL_TOLERANCE of the target ("caught"). If not, it solves
  IK for where the target is NOW and plans from its current pose to one of those
  postures (then shortcuts the path, as TaskPlanner does).
* The arm WAITS while it computes: the measured computing time (IK + planning +
  shortcutting) is added to the simulated clock and the belt keeps moving. A slow
  planner therefore loses ground against the moving goal, and the results depend on
  this computer's speed. With --free-compute the clock stops while computing (as in
  human_aware.py), which isolates the quality of the paths from the planners' speed.
* One planner object is kept for the whole run, so the geodesic planners reuse their
  map of the free cells and (heat) the factorised matrices after the first query.

Aim (--aim):
* "now" (default): at every update the arm aims where the tray IS now.
* "predicted": like a tennis player running to where the ball WILL be. The arm
  sees the tray only through a simulated sensor (prediction.Sensor: 10 Hz, 3 cm
  noise, past readings only), predicts the tray's x with a prediction.py model
  (--prediction-model), and aims where the tray will be when the arm arrives.
  Arrival time = straight joint-space distance to the IK posture / JOINT_SPEED
  (a lower bound: the planned path is often longer), found by a few rounds of
  "predict -> IK -> how long to get there?". The prediction is clipped to the belt
  range (the robot knows where the belt ends) but does not know the tray turns back.

Simplifications: the place itself (descending onto a moving tray) is not simulated; no person.
"""
import argparse
import csv
import datetime
import os
import time

import numpy as np

import config as cfg
import prediction as P
from collision import CollisionChecker
from environment import Environment
from pick_place import TaskPlanner
from planner import PlanningProblem, make_planner, path_length, shortcut_path
from robot import PlanarArm, rotation

PLANNERS = ("rrt_connect", "geodesic_heat", "geodesic_dijkstra")
AIMS = ("now", "predicted")
LEAD_ROUNDS = 3                     # rounds of predict -> IK -> travel time when aiming ahead
FIELDS = ["planner", "seed", "belt_speed_m_s", "aim", "prediction_model", "compute_charged", "success", "time_to_catch_s", "final_error_m",
          "updates", "failed_updates", "compute_total_s", "compute_median_s", "compute_p95_s",
          "plan_median_s", "ik_median_s", "joint_path_length_rad", "tcp_path_length_m",
          "grid_builds", "cache_hits", "lead_median_s", "message"]


def belt_x(t, speed, x_range, phase):
    """Target x at time t: back and forth along x_range at `speed` m/s (triangle wave).
    `phase` in [0, 1) is where in the back-and-forth cycle it starts."""
    lo, hi = x_range
    span = hi - lo
    if speed <= 0 or span <= 0:
        return lo + phase * span
    s = (phase * 2 * span + speed * t) % (2 * span)       # distance along one out-and-back cycle
    return lo + (s if s <= span else 2 * span - s)


class _Tray:
    """What the simulated sensor looks at: the tray's centre on the belt."""

    def __init__(self, episode):
        self.ep = episode

    def position(self, t):
        return np.array([belt_x(t, self.ep.speed, self.ep.x_range, self.ep.phase), self.ep.rest_y])


class Episode:
    """One run: one planner, one seed, one belt speed, one way of aiming."""

    def __init__(self, backend, seed, speed, x_range=None, timeout=None, charge_compute=True,
                 aim="now", prediction_model=None, record=False):
        if aim not in AIMS:
            raise ValueError(f"unknown aim {aim!r}; use one of {AIMS}")
        self.aim = aim
        self.prediction_model = (prediction_model or cfg.PREDICTION_MODEL) if aim == "predicted" else ""
        self.backend, self.seed, self.speed = backend, int(seed), float(speed)
        self.charge_compute = bool(charge_compute)
        self.x_range = tuple(cfg.MOVING_GOAL_BELT if x_range is None else x_range)
        self.timeout = cfg.MOVING_GOAL_TIMEOUT if timeout is None else timeout
        self.robot = PlanarArm()
        env = Environment.default()
        rng = np.random.default_rng(self.seed)
        self.phase = float(rng.uniform())
        self.rng = np.random.default_rng(rng.integers(2 ** 31))

        # common start: the box lifted above A (pick planned once with RRT-Connect)
        pick = TaskPlanner(self.robot, env, rng=np.random.default_rng(self.seed), return_home=False,
                           backend="rrt_connect").plan_pick_and_place(np.radians(cfg.HOME_CONFIG_DEG[:3]))
        lift = next((s for s in pick.steps if getattr(s, "kind", "") == "retreat" and s.held is not None), None)
        if lift is None:
            raise RuntimeError(f"could not plan the pick at A for seed {seed}: {pick.message}")
        self.held, self.q = lift.held, np.array(lift.path[-1], float)

        carrying = env.copy()
        carrying.object_station = None                    # the box is in the gripper
        self.free = CollisionChecker(self.robot, carrying, self.held, margin=cfg.PLANNING_MARGIN)
        self.tight = CollisionChecker(self.robot, carrying, self.held, margin=cfg.SAFETY_MARGIN)
        self.planner = make_planner(backend)
        self.angle = np.radians(cfg.GRASP_ANGLE_DEG)
        self.rest_y = env.stations["B"].object_rest_center(env.object_size)[1] + cfg.APPROACH_HEIGHT
        # the simulated sensor for aim="predicted" (its own seed: same readings for every planner)
        self.sensor = P.Sensor(rng=np.random.default_rng(self.seed + 7919))
        self.tray = _Tray(self)
        self.lead_s = []                                   # how far ahead each update aimed (s)
        self.aim_x = None                                  # tray x the last update aimed at
        self.frames = [] if record else None               # per-step history for catch_demo.py

    def tcp_for(self, x):
        """Where the tool must be for the held box to sit above the tray when its centre is at x."""
        return np.array([x, self.rest_y]) - rotation(self.angle) @ self.held.rel_pos

    def target_tcp(self, t):
        """Where the tool must be for the held box to sit above the tray at time t (the truth)."""
        return self.tcp_for(belt_x(t, self.speed, self.x_range, self.phase))

    def _aim_tcp(self, t):
        """Where to aim at time t, and the IK postures there. 'now': the tray's current
        position. 'predicted': where the sensor-based prediction says the tray will be
        when the arm gets there (see the module docstring)."""
        if self.aim == "now":
            self.aim_x = belt_x(t, self.speed, self.x_range, self.phase)
            tcp = self.target_tcp(t)
            return tcp, self.robot.ik_solutions(tcp, self.angle, self.rng, q_seed=self.q), 0.0
        times, xs = self.sensor.observe(self.tray, t)      # past, noisy readings only
        lo, hi = self.x_range
        lead, tcp, sols = 0.0, None, []
        for _ in range(LEAD_ROUNDS):
            if lead < 1e-3:
                x = float(np.clip(xs[-1], lo, hi))         # last reading: no time to look ahead
            else:
                pr = P.predict(times, xs, t, lead, lead, self.prediction_model)
                x = float(np.clip(pr.mean[-1], lo, hi))
            tcp = self.tcp_for(x)
            self.aim_x = x
            sols = self.robot.ik_solutions(tcp, self.angle, self.rng, q_seed=self.q)
            if not sols:
                break
            travel = min(float(np.linalg.norm(np.asarray(q) - self.q)) for q in sols) / cfg.JOINT_SPEED
            if abs(travel - lead) < 0.05:
                break
            lead = travel
        return tcp, sols, lead

    def error(self, t):
        return float(np.linalg.norm(self.robot.tcp(self.q) - self.target_tcp(t)))

    def _replan(self, t):
        """IK for the target at time t, then a path from the current pose. Returns
        (path or None, ik seconds, plan seconds, message)."""
        t0 = time.perf_counter()
        _, sols, lead = self._aim_tcp(t)
        self.lead_s.append(lead)
        t1 = time.perf_counter()
        checker = self.free
        goals = [q for q in sols if checker.is_valid(q)]
        if not checker.is_valid(self.q) or not goals:
            checker = self.tight
            goals = [q for q in sols if checker.is_valid(q)]
        if not goals:
            return None, t1 - t0, 0.0, "no collision-free posture at the target"
        problem = PlanningProblem(checker, self.robot.lower, self.robot.upper)
        res = self.planner.plan(self.q, goals, problem, cfg.MAX_ITERATIONS, self.rng)
        path = None
        if res.success:
            path = res.path
            if cfg.SHORTCUT_ITERATIONS > 0:
                path = shortcut_path(path, checker.edge_valid, cfg.SHORTCUT_ITERATIONS, self.rng)
            path = np.array(path)
        return path, t1 - t0, time.perf_counter() - t1, res.message

    def run(self):
        dt, period, tol = cfg.MOVING_GOAL_DT, cfg.MOVING_GOAL_PERIOD, cfg.MOVING_GOAL_TOLERANCE
        t, timer, path, seg = 0.0, period, None, 0
        joint_len = tcp_len = 0.0
        computes, ik_times, plan_times, failed = [], [], [], 0
        message = "timeout"
        while t < self.timeout:
            done = path is None or seg >= len(path) - 1
            if done or timer >= period:
                timer = 0.0
                if self.error(t) <= tol:
                    message = "caught"
                    break
                new, ik_s, plan_s, msg = self._replan(t)
                computes.append(ik_s + plan_s)
                ik_times.append(ik_s)
                plan_times.append(plan_s)
                if self.charge_compute:
                    t += ik_s + plan_s                       # the arm waits while it computes
                if new is None:
                    failed += 1
                    message = f"last update failed: {msg}"
                    path = None
                else:
                    path, seg = new, 0
            # follow the path for dt at JOINT_SPEED (joint-space distance)
            budget = cfg.JOINT_SPEED * dt
            while path is not None and seg < len(path) - 1 and budget > 0:
                step = path[seg + 1] - self.q
                d = float(np.linalg.norm(step))
                reached = d <= budget
                q_new = path[seg + 1] if reached else self.q + step * (budget / d)
                tcp_len += float(np.linalg.norm(self.robot.tcp(q_new) - self.robot.tcp(self.q)))
                joint_len += min(d, budget)
                budget -= min(d, budget)
                self.q = np.array(q_new, float)
                if reached:
                    seg += 1
            t += dt
            timer += dt
            if self.frames is not None:
                self.frames.append({"t": t, "q": self.q.copy(), "aim_x": self.aim_x,
                                    "true_x": belt_x(t, self.speed, self.x_range, self.phase)})
        caught = message == "caught"
        stats = getattr(self.planner, "stats", {})
        pct = lambda xs, p: float(np.percentile(xs, p)) if xs else float("nan")
        return {
            "planner": self.backend, "seed": self.seed, "belt_speed_m_s": self.speed,
            "aim": self.aim, "prediction_model": self.prediction_model,
            "compute_charged": self.charge_compute,
            "success": caught, "time_to_catch_s": t if caught else float("nan"),
            "final_error_m": self.error(t), "updates": len(computes), "failed_updates": failed,
            "compute_total_s": float(np.sum(computes)), "compute_median_s": pct(computes, 50),
            "compute_p95_s": pct(computes, 95), "plan_median_s": pct(plan_times, 50),
            "ik_median_s": pct(ik_times, 50), "joint_path_length_rad": joint_len,
            "tcp_path_length_m": tcp_len, "grid_builds": stats.get("grid_builds", ""),
            "cache_hits": stats.get("cache_hits", ""), "lead_median_s": pct(self.lead_s, 50),
            "message": message,
        }


def summarise(rows):
    print(f"\n{'planner':18s} {'aim':>9s} {'speed':>5s} {'caught':>7s} {'catch s (med)':>13s} "
          f"{'compute/update ms (med, p95)':>29s} {'joint rad (med)':>15s}")
    keys = sorted({(r["planner"], r["aim"], r["belt_speed_m_s"]) for r in rows}, key=lambda k: (k[2], k[0], k[1]))
    for planner, aim, speed in keys:
        rs = [r for r in rows if r["planner"] == planner and r["aim"] == aim and r["belt_speed_m_s"] == speed]
        ok = [r for r in rs if r["success"]]
        med = lambda key, src: float(np.median([r[key] for r in src])) if src else float("nan")
        print(f"{planner:18s} {aim:>9s} {speed:5.2f} {len(ok):3d}/{len(rs):<3d} {med('time_to_catch_s', ok):13.2f} "
              f"{1000 * med('compute_median_s', rs):14.0f} {1000 * med('compute_p95_s', rs):14.0f} "
              f"{med('joint_path_length_rad', ok):15.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Moving goal: catch a tray sliding along table B.")
    ap.add_argument("--runs", type=int, default=5, help="seeds per planner and speed")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--speeds", default="0.1,0.2,0.4", help="belt speeds (m/s), comma list")
    ap.add_argument("--planners", default=",".join(PLANNERS))
    ap.add_argument("--aims", default="now", help=f"comma list of {AIMS}: aim at the tray now or where it will be")
    ap.add_argument("--prediction-model", default=None,
                    help=f"model for --aims predicted (prediction.MODELS; default {cfg.PREDICTION_MODEL})")
    ap.add_argument("--free-compute", action="store_true",
                    help="do not charge computing time to the simulated clock")
    ap.add_argument("--out", default="", help="CSV path (default results/moving_goal_<time>.csv)")
    args = ap.parse_args(argv)
    planners = [p.strip() for p in args.planners.split(",") if p.strip()]
    speeds = [float(s) for s in args.speeds.split(",")]
    aims = [a.strip() for a in args.aims.split(",") if a.strip()]
    print(f"compute time {'NOT ' if args.free_compute else ''}charged to the clock; "
          f"belt {cfg.MOVING_GOAL_BELT} m, period {cfg.MOVING_GOAL_PERIOD} s, tolerance "
          f"{cfg.MOVING_GOAL_TOLERANCE} m, timeout {cfg.MOVING_GOAL_TIMEOUT} s, joint speed {cfg.JOINT_SPEED} rad/s")
    rows = []
    for speed in speeds:
        for seed in range(args.first_seed, args.first_seed + args.runs):
            for planner, aim in [(p, a) for p in planners for a in aims]:
                r = Episode(planner, seed, speed, charge_compute=not args.free_compute,
                            aim=aim, prediction_model=args.prediction_model).run()
                rows.append(r)
                print(f"speed {speed:.2f}  seed {seed:3d}  {planner:18s} {aim:9s} "
                      f"{'caught' if r['success'] else 'FAIL  '} {r['time_to_catch_s']:6.2f} s  "
                      f"updates {r['updates']:3d}  compute med {1000 * r['compute_median_s']:6.0f} ms")
    summarise(rows)
    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out or os.path.join(here, "results",
                                   f"moving_goal_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out}")
    return rows


if __name__ == "__main__":
    main()

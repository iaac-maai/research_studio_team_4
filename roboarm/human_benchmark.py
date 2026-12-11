"""
human_benchmark.py - compare how the robot reacts to a moving person.

For every run k the SAME static plan (RRT-Connect, planner seed k) and the SAME
person motion (random walk, seed k) are executed with each policy of
human_aware.py ("none", "stop", "replan", "replan_heat", "replan_repulsive"), so differences come from the policy
only. Simulated time step 1/30 s, animation speed 1x, a run fails if the task is
not finished within --timeout simulated seconds.

    python human_benchmark.py                       # 10 runs, separation config.HUMAN_MARGIN (0.2 m)
    python human_benchmark.py --runs 20 --distance 0.3
    python human_benchmark.py --margin-mode speed   # separation grows with the person's speed
    python human_benchmark.py --layout ../roboarm_mujoco/environments/easy.csv   # a team layout CSV
    python human_benchmark.py --person yields       # the person stops before walking into the arm
    python human_benchmark.py --person yields --patience 3   # ... and backs off after waiting 3 s
    python human_benchmark.py --check-period 0.2    # look at the person every 0.2 s (smaller swept zones)
    python human_benchmark.py --compute-charge measured   # the arm waits while RRT-Connect replans
    python human_benchmark.py --mover cart           # + a cart moving near table A (config.MOVERS)
    python human_benchmark.py --person none --mover cart   # only a moving cart, no person

Columns (per run, saved to a NEW file every time, so earlier results are never
overwritten: results/human_benchmark[_<layout>][_noperson|_yields][_patience<s>][_walk][_<mover>[-random]][_check<s>][_charge<s>]
_d<distance>_<margin mode>_<date>_<time>.csv; the tags only appear when the option differs from the default):
  layout             "config" (config.py's default scene) or the CSV file name
  person             "oblivious" (walks into the arm) or "yields" (waits HUMAN_YIELD_DISTANCE away)
  margin_mode        "fixed", "speed" or "directional" (see human_aware.safety_margin)
  success            task finished before the timeout
  task_time_s        simulated time until the task finished (or the timeout)
  min_gap_m          smallest robot-person distance (negative = overlap)
  contact_s          time in contact with the person (any)
  moving_contact_s   time in contact WHILE THE ARM WAS MOVING (the unsafe case;
                     contact with a stopped arm happens because the simulated
                     person does not avoid the robot)
  stops, stopped_s   how often / how long the arm waited
  replans, replans_ok, replan_compute_s   RRT-Connect replanning queries
                     (attempted, successful) and their real computing time
  check_period_s     seconds between safety checks (REPLAN_PERIOD = HUMAN_REACTION_TIME)
  compute_charge     REPLAN_TIME_CHARGE: 0 (not charged), seconds, or "measured"
  charged_s          simulated seconds the arm waited because of that charge
  mover, mover_pattern   moving obstacle that is not a person ("none" or "cart")
  mover_min_gap_m, mover_contact_s, mover_moving_contact_s   as above, for the moving obstacle
                     (contact while the arm moves = a collision)
  plan_length_rad    joint-space length of the static plan (all moves)
  arm_travel_rad     joint-space distance the arm actually moved (replanned detours included)
  tcp_travel_m       distance the gripper's tool centre point actually moved
  detour_ratio       arm_travel_rad / plan_length_rad (1 = the plan as made; > 1 = longer detours)
  near_s             time the arm spent closer than NEAR_DISTANCE (0.3 m) to the person
  prep_s             replan_heat / replan_repulsive: one-off static grid maps (independent of the
                     person), built at the first query of each gripper state; reported, never charged
"""
import argparse
import copy
import csv
import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np

import config as cfg

FIELDS = ["layout", "person", "pattern", "policy", "run", "planner_seed", "human_seed", "distance_m", "margin_mode", "success", "task_time_s",
          "min_gap_m", "contact_s", "moving_contact_s", "stops", "stopped_s", "replans", "replans_ok",
          "replan_compute_s", "person_wait_s", "mutual_wait_s", "patience_s", "backoffs",
          "check_period_s", "compute_charge", "charged_s", "mover", "mover_pattern", "mover_min_gap_m",
          "mover_contact_s", "mover_moving_contact_s", "plan_length_rad", "arm_travel_rad", "tcp_travel_m",
          "detour_ratio", "near_s", "prep_s"]

NEAR_DISTANCE = 0.3     # m: "near the person" (the arm closer than this to the person's body)


def apply_crossing_scene():
    """A wider version of the URSim demo cell (repulsive_ur10e.py) with the worker MOVING between
    the benches, never under a grasp pose: the arm has to carry over them, so only the path matters.
    ASSUMPTIONS for this comparison, not the lab layout."""
    cfg.STATIONS = {"A": {"x": 0.20, "table": (0.14, 0.26), "top": 0.75},
                    "B": {"x": 1.20, "table": (1.14, 1.26), "top": 0.75}}
    cfg.GEODESIC_EXTRA_MARGINS = (0.005, 0.01, 0.02)
    cfg.HUMAN_HEIGHT, cfg.HUMAN_RADIUS = 1.0, 0.15
    cfg.HUMAN_REGION = (0.50, 0.90)       # body (0.35-1.05 m) stays clear of both grasp poses
    cfg.HUMAN_SPEED_RANGE = (0.1, 0.4)    # m/s: shifting while kneeling, not walking


def apply_shared_bench_scene():
    """A SHARED WORKBENCH (ASSUMPTIONS, see docs/geodesic_replan.md): the worker stands beside
    table B, outside the arm's plane; what enters the plane is their forearm and hand, working
    on the near half of the table top. In this 2D side view that is a small capsule (radius 6 cm,
    15 cm tall) lying on the table top and moving along it, fast and with working pauses.
    The robot still places at the middle of B, beyond the hand's zone, so it has to pass by the hand."""
    st = cfg.STATIONS["B"]
    cfg.HUMAN_FLOOR_Y = st["top"]
    cfg.HUMAN_HEIGHT, cfg.HUMAN_RADIUS = 0.15, 0.06
    cfg.HUMAN_REGION = (st["table"][0] + 0.05, st["table"][0] + 0.25)   # 2.50-2.70 m: near part of the top
    cfg.HUMAN_SPEED_RANGE = (0.3, 1.5)    # m/s: reaching and working moves
    cfg.HUMAN_PAUSE_RANGE = (0.5, 3.0)    # s: holding a part, screwing, ...


def load_layout_env(path):
    """Environment for a team layout CSV, read with the team's one CSV reader
    (roboarm_mujoco/environments/layout.py, at the repository root)."""
    repo = str(Path(__file__).resolve().parent.parent)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from roboarm_mujoco.environments.layout import load_layout
    from environment import Environment
    return Environment.from_layout(load_layout(path))


def plan_length(plan):
    """Joint-space length (rad) of all the moves of a task plan."""
    from pick_place import Move
    from planner import path_length
    return float(sum(path_length(s.path) for s in plan.steps if isinstance(s, Move)))


def run_policy(plan, seed, policy, pattern, timeout, dt=1 / 30, env=None, person=True, mover="none",
               mover_pattern=None):
    from simulation import Simulation
    sim = Simulation(seed=seed, env=env)
    sim._accept_plan(copy.deepcopy(plan), sim.scene_version, log=False)
    if person:
        sim.toggle_human(pattern)
    if mover != "none":
        sim.toggle_mover(mover, mover_pattern)
    sim.set_human_policy(policy)
    sim.start_pause()
    t, min_gap, mover_gap, near = 0.0, float("inf"), float("inf"), 0.0
    near_distance = NEAR_DISTANCE
    while sim.state != "done" and t < timeout:
        sim.update(dt)
        t += dt
        gap = sim.human_clearance("person")
        min_gap = min(min_gap, gap)
        near += dt if gap < near_distance else 0.0
        mover_gap = min(mover_gap, sim.human_clearance("obstacle"))
    st = sim.guard.stats
    length = plan_length(plan)
    return {"policy": policy, "success": sim.state == "done", "task_time_s": t, "min_gap_m": min_gap,
            "contact_s": sim.human_contact_time, "moving_contact_s": sim.human_moving_contact_time,
            "stops": st["stops"], "stopped_s": st["stopped_s"], "replans": st["replans"],
            "replans_ok": st["replans_ok"], "replan_compute_s": st["replan_compute_s"],
            "person_wait_s": sim.human_wait_time, "mutual_wait_s": sim.mutual_wait_time,
            "patience_s": cfg.HUMAN_PATIENCE if cfg.HUMAN_PATIENCE is not None else "", "backoffs": sim.human_backoffs,
            "check_period_s": cfg.REPLAN_PERIOD, "compute_charge": cfg.REPLAN_TIME_CHARGE, "charged_s": st["charged_s"],
            "mover": mover, "mover_pattern": mover_pattern if mover != "none" else "", "mover_min_gap_m": mover_gap,
            "mover_contact_s": sim.mover_contact_time, "mover_moving_contact_s": sim.mover_moving_contact_time,
            "plan_length_rad": length, "arm_travel_rad": sim.arm_travel_rad, "tcp_travel_m": sim.tcp_travel_m,
            "detour_ratio": sim.arm_travel_rad / length if length > 0 else float("nan"),
            "near_s": near, "prep_s": st.get("prep_s", 0.0)}


def summarise(rows, policies):
    lines = ["| policy | success | task time (s, successful runs) | min gap (m) | runs with contact while moving "
             "| contact while moving (s) | contact, arm stopped (s) | stops | waiting (s) | replans ok / tried "
             "| replan compute (s) | person waiting (s) | both waiting (s) | runs hitting the mover while moving "
             "| arm travel (rad) | detour ratio | near the person (s) | static map, not charged (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in policies:
        r = [x for x in rows if x["policy"] == p]
        ok = [x for x in r if x["success"]]
        mean = lambda key, rr=r: np.mean([x[key] for x in rr]) if rr else float("nan")
        times = f"{mean('task_time_s', ok):.1f} ± {np.std([x['task_time_s'] for x in ok]):.1f}" if ok else "-"
        lines.append(
            f"| {p} | {len(ok)}/{len(r)} | {times} | {mean('min_gap_m'):.2f} "
            f"| {sum(x['moving_contact_s'] > 0 for x in r)}/{len(r)} | {mean('moving_contact_s'):.2f} "
            f"| {mean('contact_s') - mean('moving_contact_s'):.2f} | {mean('stops'):.1f} | {mean('stopped_s'):.1f} "
            f"| {sum(x['replans_ok'] for x in r)} / {sum(x['replans'] for x in r)} "
            f"| {mean('replan_compute_s'):.2f} | {mean('person_wait_s'):.1f} | {mean('mutual_wait_s'):.1f} "
            f"| {sum(x['mover_moving_contact_s'] > 0 for x in r)}/{len(r)} "
            f"| {mean('arm_travel_rad', ok):.1f} | {mean('detour_ratio', ok):.2f} "
            f"| {mean('near_s'):.1f} | {mean('prep_s'):.1f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare reactions to a moving person.")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--distance", type=float, default=cfg.HUMAN_MARGIN,
                        help="separation (m) used by both 'stop' (stop distance) and 'replan' (margin)")
    parser.add_argument("--margin-mode", choices=["fixed", "speed", "directional", "predicted"], default=cfg.HUMAN_MARGIN_MODE,
                        help="fixed separation; + person speed x HUMAN_REACTION_TIME all around; or swept ahead only")
    parser.add_argument("--prediction-model", default=cfg.PREDICTION_MODEL,
                        help="model for --margin-mode predicted (see prediction.MODELS)")
    parser.add_argument("--policies", default="none,stop,replan")
    parser.add_argument("--pattern", choices=["walk", "random"], default="random")
    parser.add_argument("--timeout", type=float, default=90.0, help="simulated seconds before a run fails")
    parser.add_argument("--layout", default="",
                        help="team layout CSV (default: the scene in config.py); the person walks in HUMAN_REGION")
    parser.add_argument("--person", choices=["oblivious", "yields", "none"], default=cfg.HUMAN_BEHAVIOUR,
                        help="oblivious: walks into the arm; yields: waits HUMAN_YIELD_DISTANCE away from it; "
                             "none: no person (e.g. with --mover)")
    parser.add_argument("--mover", choices=["none"] + sorted(cfg.MOVERS), default="none",
                        help="a moving obstacle that is not a person (config.MOVERS); its seed is the run's "
                             "seed + MOVER_SEED_OFFSET")
    parser.add_argument("--mover-pattern", choices=["walk", "random"], default=cfg.MOVER_PATTERN)
    parser.add_argument("--patience", type=float, default=None,
                        help="with --person yields: seconds waited before backing off (default: waits forever)")
    parser.add_argument("--check-period", type=float, default=cfg.REPLAN_PERIOD,
                        help="seconds between safety checks; also the reaction time of the speed, directional "
                             "and predicted margins (default config.REPLAN_PERIOD)")
    parser.add_argument("--compute-charge", default=str(cfg.REPLAN_TIME_CHARGE),
                        help="seconds the arm waits after each replanning query, or 'measured' "
                             "(default config.REPLAN_TIME_CHARGE = not charged)")
    parser.add_argument("--comfort", type=float, default=cfg.REPULSIVE_COMFORT,
                        help="replan_repulsive: also replan safe motions closer than this to the person (m, 0 = off)")
    parser.add_argument("--wait-retreat", action="store_true",
                        help="replan_heat / replan_repulsive: wait WAIT_GAP away from the person when they block "
                             "the end of the motion (instead of waiting in place)")
    parser.add_argument("--person-height", type=float, default=None,
                        help="m: body height of the person (default config.HUMAN_HEIGHT, 1.8 m); e.g. 1.0 for a "
                             "worker kneeling on the floor, whom the arm can carry over")
    parser.add_argument("--scene", choices=["config", "crossing", "shared_bench"], default="config",
                        help="crossing (needs ROBOARM_PROFILE=ur10e): benches A at 0.20 m and "
                             "B at 1.20 m, a kneeling worker (1.0 m, 0.30 m wide) moving BETWEEN them, so the arm "
                             "carries over the worker and the end poses stay clear of them")
    parser.add_argument("--near", type=float, default=NEAR_DISTANCE,
                        help="m: the arm counts as 'near the person' below this gap (near_s)")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    cfg.HUMAN_MARGIN = cfg.STOP_DISTANCE = args.distance
    cfg.RESUME_DISTANCE = args.distance + 0.2
    cfg.HUMAN_MARGIN_MODE = args.margin_mode
    cfg.PREDICTION_MODEL = args.prediction_model
    cfg.HUMAN_BEHAVIOUR = args.person if args.person != "none" else cfg.HUMAN_BEHAVIOUR
    if args.person == "none" and args.mover == "none":
        parser.error("--person none needs a --mover (otherwise nothing moves)")
    globals()["NEAR_DISTANCE"] = args.near
    if args.scene == "crossing":
        if cfg.PROFILE != "ur10e":
            parser.error("--scene crossing needs ROBOARM_PROFILE=ur10e")
        apply_crossing_scene()
    elif args.scene == "shared_bench":
        apply_shared_bench_scene()
    if args.person_height is not None:
        cfg.HUMAN_HEIGHT = args.person_height
    cfg.HUMAN_PATIENCE = args.patience
    cfg.REPULSIVE_COMFORT = args.comfort
    cfg.WAIT_RETREAT = args.wait_retreat
    if args.check_period <= 0:
        parser.error("--check-period must be > 0")
    cfg.REPLAN_PERIOD = cfg.HUMAN_REACTION_TIME = args.check_period
    try:
        cfg.REPLAN_TIME_CHARGE = (args.compute_charge if args.compute_charge == "measured"
                                  else float(args.compute_charge))
    except ValueError:
        parser.error("--compute-charge must be a number of seconds or 'measured'")
    if cfg.REPLAN_TIME_CHARGE != "measured" and cfg.REPLAN_TIME_CHARGE < 0:
        parser.error("--compute-charge must be >= 0")
    from simulation import Simulation
    env = load_layout_env(args.layout) if args.layout else None
    layout_name = Path(args.layout).stem if args.layout else "config"
    policies = args.policies.split(",")
    rows, skipped = [], []
    t_start = time.perf_counter()
    for k in range(args.first_seed, args.first_seed + args.runs):
        cfg.HUMAN_SEED = k
        planner = Simulation(seed=k, env=env)
        planner.request_plan()                  # the static plan, shared by all policies
        planner._worker.join()
        planner.update(0.0)
        if not planner.plan_valid:
            print(f"run {k}: static planning failed ({planner.status}), skipped")
            skipped.append(k)
            continue
        for p in policies:
            row = run_policy(planner.plan, k, p, args.pattern, args.timeout, env=env,
                             person=args.person != "none", mover=args.mover, mover_pattern=args.mover_pattern)
            row.update(layout=layout_name, person=args.person, pattern=args.pattern, run=k, planner_seed=k, human_seed=k, distance_m=args.distance,
                       margin_mode=args.margin_mode + (f"-{args.prediction_model}"
                                                       if args.margin_mode == "predicted" else ""))
            rows.append(row)
            print(f"run {k:2d} {p:6s} {'ok ' if row['success'] else 'TIMEOUT'} t={row['task_time_s']:5.1f}s "
                  f"min_gap={row['min_gap_m']:+.2f}m moving_contact={row['moving_contact_s']:.1f}s "
                  f"stops={row['stops']} replans={row['replans_ok']}/{row['replans']}"
                  + (f" mover_gap={row['mover_min_gap_m']:+.2f}m mover_hit={row['mover_moving_contact_s']:.1f}s"
                     if args.mover != "none" else "") + f" detour={row['detour_ratio']:.2f}", flush=True)
    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    mode_tag = args.margin_mode + (f"-{args.prediction_model}" if args.margin_mode == "predicted" else "")
    tag = ((f"_{layout_name}" if args.layout else "") + (f"_{args.scene}" if args.scene != "config" else "")
           + (f"_h{args.person_height:g}" if args.person_height is not None else "")
           + {"yields": "_yields", "none": "_noperson"}.get(args.person, "")
           + (f"_patience{args.patience:g}" if args.patience is not None else "")
           + ("_walk" if args.pattern == "walk" and args.person != "none" else "")
           + (f"_{args.mover}" + ("-random" if args.mover_pattern == "random" else "") if args.mover != "none" else "")
           + (f"_check{args.check_period:g}" if args.check_period != 0.5 else "")
           + (f"_charge{cfg.REPLAN_TIME_CHARGE:g}" if cfg.REPLAN_TIME_CHARGE not in (0, "measured") else "")
           + ("_chargemeasured" if cfg.REPLAN_TIME_CHARGE == "measured" else "")
           + (f"_comfort{args.comfort:g}" if args.comfort else "")
           + ("_retreat" if args.wait_retreat else ""))
    out = args.out or os.path.join("results",
                                   f"human_benchmark{tag}_d{args.distance:.2f}_{mode_tag}_{stamp}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    margin_text = {"fixed": "fixed",
                   "speed": f"speed: + person speed x {cfg.HUMAN_REACTION_TIME} s all around, max {cfg.HUMAN_MARGIN_MAX} m",
                   "directional": f"directional: + body swept person speed x {cfg.HUMAN_REACTION_TIME} s ahead, "
                                  f"max {cfg.HUMAN_MARGIN_MAX} m",
                   "predicted": f"predicted ({cfg.PREDICTION_MODEL}): body swept over the predicted range for "
                                f"{cfg.HUMAN_REACTION_TIME} s"}[args.margin_mode]
    print(f"\nlayout {layout_name}, person {args.person}, mover {args.mover}"
          f"{' (' + args.mover_pattern + ')' if args.mover != 'none' else ''}, static planning failed (skipped) for seeds {skipped or 'none'}")
    print(f"separation {args.distance:.2f} m (resume {cfg.RESUME_DISTANCE:.2f} m), margin {margin_text}, "
          f"pattern {args.pattern}, "
          f"timeout {args.timeout:.0f} s, check period {cfg.REPLAN_PERIOD} s, "
          f"compute charge {cfg.REPLAN_TIME_CHARGE}, "
          f"wall time {time.perf_counter() - t_start:.0f} s\n")
    print(summarise(rows, policies))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

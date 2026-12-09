"""Compare PPO, RRT-Connect and "go straight" on the same T1 tasks. No training.

From the repository root:

    python -m roboarm_mujoco.rl.compare --models "roboarm_mujoco/rl/results/ppo_split2_*"

All models must have the same training layouts. Models with sensors are
reported as "ppo_sensors", models without as "ppo"; models trained with the
geodesic reward as "ppo_geodesic" (or "ppo_geodesic_sensors").

It makes a new folder rl/results/compare_<date>_<time>/ with
    episodes.csv   one row per method, layout and task
    config.json    settings, models, versions, git commit, hardware
    report.md      the tables

Fairness
* Same start/goal pairs (seeds 1000-1099 per layout), robot and collision rules.
* RRT-Connect plans with the same collision shapes and no extra margin. Its
  path is then executed with step(), at most 0.04 rad per joint per step, and
  judged by in_collision(), like the policy.
* RRT-Connect has no step limit. "within 200 steps" gives both the same budget.
* A start/goal pair may have no path at all; nobody can solve such a task.
"""
import argparse
import csv
import datetime
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

from roboarm_mujoco.rl import arm_env
from roboarm_mujoco.rl.arm_env import MAX_STEP, MAX_STEPS, TOLERANCE, ReachEnv
from roboarm_mujoco.rl.train_ppo import EVAL_SEEDS, HERE, describe, evaluate, method_name, straight_action

import config as rcfg
from planner import PlanningProblem, RRTConnect, shortcut_path
from analysis import mean_ci, wilson_ci

LAYOUTS = ["easy", "one_obstacle", "cluttered", "default", "narrow_passage", "cluttered_hard"]
FIELDS = ["method", "backend", "layout", "training_seed", "task_seed", "outcome", "steps", "execution_time_s",
          "joint_path_length_rad", "tcp_path_length_m", "final_tcp_error_m", "inference_time_s",
          "rrt_iterations", "detail"]


def dense_targets(path):
    """Joint targets along the path, at most MAX_STEP per joint apart."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / MAX_STEP - 1e-9)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def run_rrt(layout, seeds, max_iterations=rcfg.MAX_ITERATIONS):
    env, rows = ReachEnv(layout), []
    b = env.backend
    for seed in seeds:
        _, info = env.reset(seed=seed)
        row = {"method": "rrt_connect", "backend": "kinematic", "layout": Path(layout).stem, "training_seed": "",
               "task_seed": seed, "steps": 0, "joint_path_length_rad": 0.0, "tcp_path_length_m": 0.0, "detail": ""}
        rng = np.random.default_rng(seed)
        problem = PlanningProblem(b._make_checker(b.env, closed=False), b.lower, b.upper)
        t0 = time.perf_counter()
        result = RRTConnect().plan(env.q_start, [env.q_goal], problem, max_iterations, rng)
        path = result.path
        if result.success:
            path = shortcut_path(path, problem.edge_valid, rcfg.SHORTCUT_ITERATIONS, rng)
        row["inference_time_s"] = time.perf_counter() - t0
        row["rrt_iterations"] = result.iterations
        state = b.get_state()
        outcome = "no_solution"
        if result.success:
            outcome = "timeout"                       # path executed but goal not reached
            for target in dense_targets([np.asarray(q) for q in path]):
                before, state = state, b.step(target)
                row["steps"] += 1
                row["joint_path_length_rad"] += float(np.linalg.norm(state["q"] - before["q"]))
                row["tcp_path_length_m"] += float(np.linalg.norm(state["tcp"] - before["tcp"]))
                if b.in_collision():
                    outcome = "collision"
                    break
                if np.max(np.abs(env.q_goal - state["q"])) <= TOLERANCE:
                    outcome = "success"
                    break
        else:
            row["detail"] = result.message
        row.update(outcome=outcome, execution_time_s=row["steps"] * arm_env.S.CONTROL_DT,
                   final_tcp_error_m=float(np.linalg.norm(state["tcp"] - env._tcp_goal)))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def ok_in_budget(r):
    return r["outcome"] == "success" and r["steps"] <= MAX_STEPS


def paired_lines(by):
    """PPO (each training seed) against RRT-Connect on tasks both solved."""
    out = ["", "Tasks that both PPO and RRT-Connect solved (average, 95 % bootstrap interval in [ ]):", "",
           "| PPO model | tasks | joint path, PPO minus RRT (rad) | tool path, PPO minus RRT (m) "
           "| moving time, PPO minus RRT (s) |", "|---|---|---|---|---|"]
    rrt = by.get("rrt_connect", {})
    for name, rows in by.items():
        if not name.startswith("ppo"):
            continue
        both = [s for s in rows if s in rrt and rows[s]["outcome"] == rrt[s]["outcome"] == "success"]
        d = [mean_ci([rows[s][k] - rrt[s][k] for s in both], 1, 2)
             for k in ("joint_path_length_rad", "tcp_path_length_m", "execution_time_s")]
        out.append(f"| {name} | {len(both)} | {' | '.join(d)} |")
    return out


def report(rows, train_layouts=("easy",)):
    out = ["# T1 reach: PPO vs RRT-Connect vs going straight", "",
           "Success has a 95 % Wilson interval in [ ]. Each PPO row is one training seed. "
           "Thinking time: policy forward passes, or planning + shortcutting (wall clock). "
           "Times, paths: averages over each method's own successes, so compare them with the paired table."]
    for layout in dict.fromkeys(r["layout"] for r in rows):
        by = {}
        for r in rows:
            if r["layout"] == layout:
                name = f"{r['method']} seed {r['training_seed']}" if r["method"].startswith("ppo") else r["method"]
                by.setdefault(name, {})[r["task_seed"]] = r
        out += ["", f"## {layout}" + (" (training layout)" if layout in train_layouts else " (never seen in training)"), "",
                "| method | success % | within 200 steps % | collision | timeout | no path found "
                "| moving time (s) | joint path (rad) | thinking time, all tasks (s) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for name, tasks in by.items():
            r = list(tasks.values())
            good = [x for x in r if x["outcome"] == "success"]
            low, high = wilson_ci(len(good), len(r))
            count = [sum(x["outcome"] == k for x in r) for k in ("collision", "timeout", "no_solution")]

            def mean(key, over=good):
                return f"{np.mean([x[key] for x in over]):.3f}" if over else "-"
            out.append(f"| {name} | {100 * len(good) / len(r):.0f} [{100 * low:.0f}, {100 * high:.0f}] "
                       f"| {100 * np.mean([ok_in_budget(x) for x in r]):.0f} | {count[0]} | {count[1]} | {count[2]} "
                       f"| {mean('execution_time_s')} | {mean('joint_path_length_rad')} "
                       f"| {mean('inference_time_s', r)} |")
        out += paired_lines(by)
        blocked = [s for s in by["straight"] if by["straight"][s]["outcome"] != "success"]
        if blocked:
            out += ["", f"Tasks where going straight fails ({len(blocked)}), solved by: " + ", ".join(
                f"{n} {sum(t[s]['outcome'] == 'success' for s in blocked)}" for n, t in by.items() if n != "straight")]
    return "\n".join(out) + "\n"


def load_models(patterns):
    """({(sensors, training seed, reward): (folder, model)}, training layouts).

    Refuses models made with another observation or task, or different training layouts."""
    from stable_baselines3 import PPO
    models, trained_on = {}, None
    for folder in sorted({f for p in patterns for f in glob.glob(p)}):
        config = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        if config["status"] != "finished":
            raise ValueError(f"{folder}: training did not finish")
        sensors = config.get("sensors", False)              # older runs had no sensors
        for key in ("TOLERANCE", "MAX_STEPS", "MAX_STEP", "GOAL_SCALE") + ("SENSOR_RANGE",) * sensors:
            if config["env"].get(key) != getattr(arm_env, key):
                raise ValueError(f"{folder}: trained with {key}={config['env'].get(key)}, "
                                 f"the environment now has {getattr(arm_env, key)}")
        layouts = config["layouts"] if "layouts" in config else [Path(config["layout"]).stem]
        if trained_on is not None and set(layouts) != set(trained_on):
            raise ValueError(f"{folder}: trained on {layouts}, another model on {trained_on}")
        trained_on = layouts
        key = (sensors, config["training_seed"], config.get("reward", "straight"))   # older runs: straight
        if key in models:
            raise ValueError(f"two {method_name(sensors, key[2])} models for training seed {key[1]}: "
                             f"{models[key][0]} and {folder}")
        models[key] = (folder, PPO.load(Path(folder) / "model.zip", device="cpu"))
    if not models:
        raise ValueError("no model folder matches --models")
    return models, trained_on


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare PPO, RRT-Connect and going straight (no training).")
    p.add_argument("--models", nargs="+", required=True, help="result folders or patterns from train_ppo")
    p.add_argument("--layouts", default=",".join(LAYOUTS))
    p.add_argument("--tasks", type=int, default=len(EVAL_SEEDS), help="tasks per layout (at most 100)")
    p.add_argument("--results", default=str(HERE / "results"))
    args = p.parse_args(argv)
    if not 1 <= args.tasks <= len(EVAL_SEEDS):
        p.error("--tasks must be 1 to 100")
    seeds = EVAL_SEEDS[:args.tasks]
    layouts = [arm_env.EASY.with_name(f"{n}.csv") for n in args.layouts.split(",")]
    missing = [str(f) for f in layouts if not f.exists()]
    if missing:
        p.error(f"layout not found: {missing}")
    try:
        models, trained_on = load_models(args.models)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    folder = Path(args.results) / f"compare_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True)
    config = describe(argparse.Namespace(label="compare", layouts=[], sensors=False, seed="", steps=""))
    for key in ("method", "label", "sensors", "training_seed", "requested_steps"):
        del config[key]
    config.update(models={f"{method_name(v, r)} seed {s}": Path(f).name for (v, s, r), (f, _) in models.items()},
                  training_layouts=trained_on, layouts=[f.stem for f in layouts],
                  eval_seeds=[seeds.start, seeds.stop - 1],
                  rrt={"max_iterations": rcfg.MAX_ITERATIONS, "step_size": rcfg.RRT_STEP_SIZE,
                       "shortcut_iterations": rcfg.SHORTCUT_ITERATIONS, "margin_m": 0.0})
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    for layout in layouts:
        for (sensors, seed, reward), (_, model) in models.items():
            rows += evaluate(method_name(sensors, reward), lambda _env, obs, m=model: m.predict(obs, deterministic=True)[0],
                             layout, seed, seeds, sensors)
        rows += evaluate("straight", straight_action, layout, "", seeds)
        rows += run_rrt(layout, seeds)
        print(f"{layout.stem} done", flush=True)
        with open(folder / "episodes.csv", "w", newline="", encoding="utf-8") as f:     # saved after every layout
            w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            w.writeheader()
            w.writerows(rows)
    text = report(rows, trained_on)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nsaved {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

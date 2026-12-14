"""Save the joint paths of a trained PPO policy as CSV files (for URSim). No training.

From the repository root:

    python -m roboarm_mujoco.rl.export_paths --model roboarm_mujoco/rl/results/<ppo folder> --layout easy --tasks 10

It makes a new folder rl/results/paths_<model folder>_<layout>_<date>_<time>/ with
    <layout>_task<seed>_<outcome>.csv   one row per control step: t (s), q1, q2, q3 (rad)
    episodes.csv                        one row per task: outcome, steps, file name
    config.json                         model, layout, seeds, units, git commit

Each path starts at t = 0 with q_start and then has one row every 0.02 s, as
executed by the kinematic backend (speed limit and collision check applied).
Paths that end in a collision or a timeout are saved too: check the outcome
before sending one to a robot.

The joints are the planar arm's three joints (the order of get_state()["q"]).
Matching them to UR10e joints is done on the URSim side.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

import numpy as np

from roboarm_mujoco.rl import arm_env, compare
from roboarm_mujoco.rl.arm_env import ReachEnv
from roboarm_mujoco.rl.train_ppo import EVAL_SEEDS, git, layout_path

HERE = Path(__file__).resolve().parent


def rollout(env, choose, seed):
    """Run one task; returns (rows [t, q1, q2, q3], final info)."""
    obs, info = env.reset(seed=seed)
    q = env.backend.get_state()["q"]
    rows, done = [[0.0, *q]], False
    while not done:
        obs, _, terminated, truncated, info = env.step(choose(env, obs))
        rows.append([info["steps"] * arm_env.S.CONTROL_DT, *env.backend.get_state()["q"]])
        done = terminated or truncated
    return rows, info


def main(argv=None):
    p = argparse.ArgumentParser(description="Save a PPO policy's joint paths as CSV (t, q1, q2, q3).")
    p.add_argument("--model", required=True, help="one result folder from train_ppo")
    p.add_argument("--layout", default="easy", help="layout name, e.g. easy or one_obstacle")
    p.add_argument("--tasks", type=int, default=10, help="evaluation tasks, from seed 1000 (at most 100)")
    p.add_argument("--results", default=str(HERE / "results"))
    args = p.parse_args(argv)
    if not 1 <= args.tasks <= len(EVAL_SEEDS):
        p.error(f"--tasks must be 1 to {len(EVAL_SEEDS)}")
    if not layout_path(args.layout).exists():
        p.error(f"layout not found: {args.layout}")

    models, trained_on = compare.load_models([args.model])       # same checks as compare.py
    if len(models) != 1:
        p.error("--model must match exactly one result folder")
    (sensors, training_seed, reward), (folder, model) = next(iter(models.items()))
    seeds = list(EVAL_SEEDS)[:args.tasks]

    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out = Path(args.results) / f"paths_{Path(folder).name}_{args.layout}_{stamp}"
    out.mkdir(parents=True)          # fails instead of overwriting

    env = ReachEnv(layout_path(args.layout), sensors=sensors)
    choose = lambda _env, obs: model.predict(obs, deterministic=True)[0]
    episodes = []
    for seed in seeds:
        rows, info = rollout(env, choose, seed)
        name = f"{args.layout}_task{seed}_{info['outcome']}.csv"
        with open(out / name, "x", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "q1", "q2", "q3"])
            w.writerows([f"{v:.6f}" for v in r] for r in rows)
        episodes.append({"task_seed": seed, "outcome": info["outcome"], "steps": info["steps"],
                         "final_tcp_error_m": info["final_tcp_error_m"], "file": name})
        print(f"task {seed}: {info['outcome']:9s} {info['steps']:3d} steps -> {name}")

    with open(out / "episodes.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(episodes[0]))
        w.writeheader()
        w.writerows(episodes)
    config = {
        "status": "pipeline check, not a result (PROTOCOL.md)",
        "model_folder": str(Path(folder).resolve()), "trained_on": trained_on, "sensors": sensors,
        "training_seed": training_seed, "reward": reward, "layout": args.layout, "task_seeds": seeds,
        "backend": "kinematic", "policy": "deterministic",
        "columns": {"t": "s (simulated)", "q1": "rad", "q2": "rad", "q3": "rad"},
        "control_dt_s": arm_env.S.CONTROL_DT, "max_joint_speed_rad_s": arm_env.S.MAX_JOINT_SPEED,
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--", ".")),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    ok = sum(e["outcome"] == "success" for e in episodes)
    print(f"{ok}/{len(episodes)} successful. Saved in {out}")


if __name__ == "__main__":
    main()

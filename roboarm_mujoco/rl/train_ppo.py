"""Train PPO on ReachEnv (T1) and test it on the evaluation tasks.

From the repository root:

    python -m roboarm_mujoco.rl.train_ppo --steps 2048 --seed 0 --label smoke     # does it run?
    python -m roboarm_mujoco.rl.train_ppo --steps 200000 --seed 0                 # pipeline check

With and without distance sensors, same layouts, steps and seed:

    python -m roboarm_mujoco.rl.train_ppo --steps 1000000 --seed 0 --label split2 --layouts easy,one_obstacle,cluttered
    python -m roboarm_mujoco.rl.train_ppo --steps 1000000 --seed 0 --label split2 --layouts easy,one_obstacle,cluttered --sensors

With the geodesic reward (progress measured along the shortest collision-free route, geodesic_reward.py):

    python -m roboarm_mujoco.rl.train_ppo --steps 1000000 --seed 0 --label split2 --layouts easy,one_obstacle,cluttered --reward geodesic

Every run makes a new folder rl/results/ppo_<label>[_sensors]_<layouts>_seed<seed>_<date>_<time>/ with
    config.json          settings, seeds, versions, git commit, hardware, training time
    training.monitor.csv one row per training episode (the learning curve)
    model.zip            the trained policy
    eval_episodes.csv    one row per training layout and evaluation task (seeds 1000-1099), for the
                         trained policy ("ppo", or "ppo_sensors") and for going straight to the goal
                         ("straight", no learning) on the same tasks

PPO uses the stable-baselines3 default settings: nothing is tuned yet.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from roboarm_mujoco.rl import arm_env
from roboarm_mujoco.rl.arm_env import ReachEnv

HERE = Path(__file__).resolve().parent
EVAL_SEEDS = range(1000, 1100)          # PROTOCOL.md section 3: never used in training
EPISODE_FIELDS = ["method", "backend", "layout", "training_seed", "task_seed", "outcome", "steps", "execution_time_s",
                  "joint_path_length_rad", "tcp_path_length_m", "final_tcp_error_m", "inference_time_s"]


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def layout_path(name):
    return arm_env.EASY.with_name(f"{name}.csv")


def method_name(sensors, reward="straight"):
    """ppo, ppo_sensors, ppo_geodesic or ppo_geodesic_sensors."""
    return "ppo" + "_geodesic" * (reward == "geodesic") + "_sensors" * bool(sensors)


def describe(args):
    """Everything needed to repeat the run."""
    # New (untracked) files count too, but only code and layouts: not results.
    changes = git("status", "--porcelain", "--untracked-files=all", "--",
                  ":/*.py", ":/roboarm_mujoco/environments/*.csv")
    reward = getattr(args, "reward", "straight")
    extra = {}
    if reward == "geodesic":
        from roboarm_mujoco.rl import geodesic_reward as g
        extra = {"geodesic": {"cell_rad": g.GEODESIC_CELL, "extra_margin_m": g.GEODESIC_EXTRA, "method": "heat",
                              "scipy": version("scipy")}}
    return extra | {
        "method": method_name(args.sensors, reward), "reward": reward,
        "label": args.label, "backend": "kinematic", "layouts": args.layouts, "sensors": args.sensors,
        "training_seed": args.seed, "requested_steps": args.steps,
        "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop - 1],
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": changes if changes == "unknown" else bool(changes),
        "env": {k: getattr(arm_env, k) for k in ("TOLERANCE", "MAX_STEPS", "MAX_STEP", "GOAL_SCALE", "SENSOR_RANGE", "PROGRESS", "STEP_COST",
                                                 "SUCCESS_REWARD", "COLLISION_COST")},
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("gymnasium", "stable-baselines3", "torch", "numpy")}},
        "hardware": {"cpu": platform.processor(), "cores": os.cpu_count(), "system": platform.platform()},
    }


def straight_action(env, _obs):
    left = env.q_goal - env.backend.get_state()["q"]
    return left / max(arm_env.MAX_STEP, np.max(np.abs(left)))


def evaluate(method, choose, layout, training_seed, seeds=EVAL_SEEDS, sensors=False):
    """Run one method on the evaluation tasks; one dict per episode."""
    env, rows = ReachEnv(layout, sensors=sensors), []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        done, thinking = False, 0.0
        while not done:
            t0 = time.perf_counter()
            action = choose(env, obs)
            thinking += time.perf_counter() - t0
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        row = {k: info[k] for k in EPISODE_FIELDS if k in info}
        row.update(method=method, backend="kinematic", layout=Path(layout).stem, training_seed=training_seed,
                   task_seed=seed, execution_time_s=info["steps"] * arm_env.S.CONTROL_DT, inference_time_s=thinking)
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Train PPO on ReachEnv (T1).")
    p.add_argument("--steps", type=int, required=True, help="training steps (PPO rounds up to a multiple of 2048)")
    p.add_argument("--seed", type=int, required=True, help="training seed (protocol: 0, 1, 2)")
    p.add_argument("--layouts", default="easy", help="training layouts, e.g. easy,one_obstacle,cluttered")
    p.add_argument("--sensors", action="store_true", help="let PPO see the nearest obstacles")
    p.add_argument("--reward", choices=arm_env.REWARDS, default="straight",
                   help="distance the progress reward uses: straight line (default) or geodesic")
    p.add_argument("--label", default="pipeline_check")
    p.add_argument("--results", default=str(HERE / "results"), help="folder for the results")
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be at least 1")
    if args.seed in EVAL_SEEDS:
        p.error("this seed is reserved for evaluation")
    args.layouts = args.layouts.split(",")
    if len(set(args.layouts)) < len(args.layouts):
        p.error("a layout is named twice")
    missing = [n for n in args.layouts if not layout_path(n).exists()]
    if missing:
        p.error(f"layout not found: {missing}")

    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    folder = Path(args.results) / (f"ppo_{args.label}{'_geodesic' * (args.reward == 'geodesic')}"
                                   f"{'_sensors' * args.sensors}_{'-'.join(args.layouts)}"
                                   f"_seed{args.seed}_{stamp}")
    folder.mkdir(parents=True)          # fails instead of overwriting
    config = describe(args)

    env = Monitor(ReachEnv([layout_path(n) for n in args.layouts], sensors=args.sensors, reward=args.reward),
                  str(folder / "training"),
                  info_keywords=("layout", "outcome", "is_success", "steps"))
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1)
    config["ppo"] = {k: getattr(model, k) for k in ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma",
                                                    "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm")}
    config["ppo"]["clip_range"] = float(model.clip_range(1.0))
    config["policy"] = str(model.policy)

    def save_config(status):
        config["status"] = status
        (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    save_config("training")             # stays like this if the run is interrupted
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.steps)
    config["training_time_s"] = time.perf_counter() - t0
    config["trained_steps"] = model.num_timesteps
    env.close()
    model.save(folder / "model.zip")

    rows, method = [], method_name(args.sensors, args.reward)
    for name in args.layouts:
        rows += evaluate(method, lambda _env, obs: model.predict(obs, deterministic=True)[0], layout_path(name),
                         args.seed, sensors=args.sensors)
        rows += evaluate("straight", straight_action, layout_path(name), "")
    with open(folder / "eval_episodes.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    save_config("finished")

    print(f"\ntrained {config['trained_steps']} steps in {config['training_time_s']:.0f} s (seed {args.seed})")
    for name, m in [(n, m) for n in args.layouts for m in (method, "straight")]:
        r = [x["outcome"] for x in rows if x["method"] == m and x["layout"] == name]
        print(f"{name:15s} {m:12s} " + ", ".join(f"{o} {r.count(o)}/{len(r)}" for o in ("success", "collision", "timeout")))
    print(f"saved {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

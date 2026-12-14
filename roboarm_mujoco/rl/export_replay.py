"""Export runs for the interactive replay page (replay.json). No training.

From the repository root:

    python -m roboarm_mujoco.rl.export_replay --compare roboarm_mujoco/rl/results/compare_20261210_080214 --out replay.json

For every layout it picks up to three tasks from the comparison's episodes
(seed 0 models), so the page shows wins AND losses:
    "geodesic wins"   geodesic PPO succeeds, going straight and straight-reward PPO do not
    "all succeed"     all three succeed
    "geodesic fails"  geodesic PPO fails, going straight succeeds
It replays going straight, PPO (straight reward) and PPO (geodesic reward) on
each task and stores the arm's capsules every second control step, plus the
success table of the whole comparison (all seeds).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from roboarm_mujoco.environments import validate as V
from roboarm_mujoco.environments.layout import load_layout
from roboarm_mujoco.rl import arm_env
from roboarm_mujoco.rl.arm_env import ReachEnv
from roboarm_mujoco.rl.render_video import DEFAULT_GEODESIC, DEFAULT_STRAIGHT, capsules, one_folder, rollout
from roboarm_mujoco.rl.train_ppo import straight_action

LAYOUTS = ["easy", "one_obstacle", "cluttered", "default", "narrow_passage", "cluttered_hard"]
TRAINING = {"easy", "one_obstacle", "cluttered"}
EVERY = 2


def r3(a):
    return np.round(np.asarray(a, float), 3).tolist()


def pick_tasks(rows, layout):
    o = {(r["method"], r["training_seed"], r["task_seed"]): r["outcome"] for r in rows if r["layout"] == layout}
    tasks = sorted({t for (_, _, t) in o})
    def ok(m, s, t):
        return o.get((m, s, t)) == "success"
    kinds = [("geodesic wins", lambda t: ok("ppo_geodesic", "0", t) and not ok("ppo", "0", t) and not ok("straight", "", t)),
             ("all succeed", lambda t: ok("ppo_geodesic", "0", t) and ok("ppo", "0", t) and ok("straight", "", t)),
             ("geodesic fails", lambda t: not ok("ppo_geodesic", "0", t) and ok("straight", "", t))]
    return [(kind, next(t for t in tasks if test(t))) for kind, test in kinds if any(test(t) for t in tasks)]


def main(argv=None):
    p = argparse.ArgumentParser(description="Export runs for the replay page.")
    p.add_argument("--compare", required=True, help="a compare_<date> folder")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    rows = list(csv.DictReader(open(Path(args.compare) / "episodes.csv", encoding="utf-8")))

    table = defaultdict(lambda: defaultdict(list))            # layout -> method -> [success 0/1, ...] per seed
    for r in rows:
        table[r["layout"]][(r["method"], r["training_seed"])].append(r["outcome"] == "success")
    summary = {}
    for lay in LAYOUTS:
        per = defaultdict(list)
        for (m, s), v in table[lay].items():
            per[m].append(100 * sum(v) / len(v))
        summary[lay] = {m: {"seeds": [round(x) for x in v], "mean": round(float(np.mean(v)), 1)} for m, v in per.items()}

    from stable_baselines3 import PPO
    models = {k: PPO.load(one_folder(pat) / "model.zip", device="cpu")
              for k, pat in (("straight", DEFAULT_STRAIGHT), ("geodesic", DEFAULT_GEODESIC))}
    methods = [("straight_line", straight_action),
               ("ppo", lambda _e, o: models["straight"].predict(o, deterministic=True)[0]),
               ("ppo_geodesic", lambda _e, o: models["geodesic"].predict(o, deterministic=True)[0])]

    scenes = []
    for lay in LAYOUTS:
        path = arm_env.EASY.with_name(f"{lay}.csv")
        checker = ReachEnv(path).backend._checker
        objects = []
        for r in load_layout(path):
            x0, y0, x1, y1 = V.bounds(r)
            objects.append({"name": r["name"], "type": r["type"], "shape": r["shape"],
                            "x": r["x"], "y": r["y"], "w": r["width"], "h": r["height"], "box": r3([x0, y0, x1, y1])})
        for kind, task in pick_tasks(rows, lay):
            runs = {}
            for name, choose in methods:
                qs, outcome, q_goal = rollout(path, int(task), choose)
                frames = list(range(0, len(qs), EVERY))
                if frames[-1] != len(qs) - 1:
                    frames.append(len(qs) - 1)
                caps = [capsules(checker, qs[i]) for i in frames]
                runs[name] = {"outcome": outcome, "steps": len(qs) - 1, "t": [i * arm_env.S.CONTROL_DT for i in frames],
                              "a": [r3(c[0]) for c in caps], "b": [r3(c[1]) for c in caps]}
            ga, gb, radii = capsules(checker, q_goal)
            scenes.append({"layout": lay, "held_out": lay not in TRAINING, "task": int(task), "kind": kind,
                           "goal": {"a": r3(ga), "b": r3(gb)}, "radii": r3(radii), "objects": objects, "runs": runs})
            print(lay, task, kind, {k: v["outcome"] for k, v in runs.items()})

    data = {"source": Path(args.compare).name, "models": {"ppo": one_folder(DEFAULT_STRAIGHT).name,
                                                           "ppo_geodesic": one_folder(DEFAULT_GEODESIC).name},
            "world": {"x": [V.X_MIN, V.X_MAX], "y_max": V.Y_MAX, "pedestal": r3(V.PEDESTAL)},
            "layouts": LAYOUTS, "training": sorted(TRAINING), "summary": summary, "scenes": scenes}
    Path(args.out).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"saved {args.out} ({Path(args.out).stat().st_size // 1024} KB, {len(scenes)} scenes)")


if __name__ == "__main__":
    main()

"""Checks for compare.py. No training happens here."""
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from roboarm_mujoco.rl import arm_env, compare


def test_dense_targets_keep_the_speed_limit_and_hit_every_waypoint():
    path = [np.zeros(3), np.array([0.1, -0.5, 0.0]), np.array([0.1, -0.5, 0.03])]
    t = np.array([path[0]] + compare.dense_targets(path))
    assert np.max(np.abs(np.diff(t, axis=0))) <= arm_env.MAX_STEP + 1e-9
    np.testing.assert_allclose(t[-1], path[-1])
    assert np.any(np.all(np.isclose(t, path[1]), axis=1))


def test_rrt_uses_the_same_tasks_and_is_repeatable():
    def run():
        return compare.run_rrt(arm_env.EASY, range(5000, 5010))
    a, b = run(), run()
    assert [(r["outcome"], r["steps"]) for r in a] == [(r["outcome"], r["steps"]) for r in b]
    assert [r["outcome"] for r in a].count("success") >= 8
    assert all(r["steps"] == 0 for r in a if r["outcome"] == "no_solution")


def test_no_solution_is_reported(monkeypatch):
    env = arm_env.ReachEnv(arm_env.EASY)
    blocked = []
    for seed in range(5000, 5100):              # find a task where going straight fails
        row, = compare.evaluate("straight", compare.straight_action, arm_env.EASY, "", [seed])
        if row["outcome"] == "collision":
            blocked.append(seed)
    row, = compare.run_rrt(arm_env.EASY, blocked[:1], max_iterations=1)
    assert row["outcome"] == "no_solution" and "No path" in row["detail"]


def make_model_folder(path, **changes):
    path.mkdir()
    env = {k: getattr(arm_env, k) for k in ("TOLERANCE", "MAX_STEPS", "MAX_STEP", "GOAL_SCALE")}
    config = {"status": "finished", "training_seed": 0, "env": env | changes.pop("env", {})} | changes
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_old_or_unfinished_models_are_refused(tmp_path):
    make_model_folder(tmp_path / "old", env={"GOAL_SCALE": None})
    make_model_folder(tmp_path / "half", status="training")
    with pytest.raises(ValueError, match="GOAL_SCALE"):
        compare.load_models([str(tmp_path / "old")])
    with pytest.raises(ValueError, match="did not finish"):
        compare.load_models([str(tmp_path / "half")])
    with pytest.raises(ValueError, match="no model"):
        compare.load_models([str(tmp_path / "nothing")])


def test_models_with_and_without_sensors(tmp_path, monkeypatch):
    from stable_baselines3 import PPO
    monkeypatch.setattr(PPO, "load", lambda *a, **k: "model")
    three = ["easy", "one_obstacle", "cluttered"]
    make_model_folder(tmp_path / "blind", layouts=three, sensors=False)
    make_model_folder(tmp_path / "seeing", layouts=three, sensors=True, env={"SENSOR_RANGE": arm_env.SENSOR_RANGE})
    models, trained_on = compare.load_models([str(tmp_path / "*")])
    assert set(models) == {(False, 0, "straight"), (True, 0, "straight")} and trained_on == three
    make_model_folder(tmp_path / "geodesic", layouts=three, sensors=False, reward="geodesic")
    models, _ = compare.load_models([str(tmp_path / "*")])
    assert (False, 0, "geodesic") in models and len(models) == 3
    (tmp_path / "geodesic" / "config.json").unlink()
    (tmp_path / "geodesic").rmdir()
    make_model_folder(tmp_path / "old", layout="easy.csv", training_seed=1)     # format before sensors
    assert compare.load_models([str(tmp_path / "old")])[1] == ["easy"]
    with pytest.raises(ValueError, match="trained on"):
        compare.load_models([str(tmp_path / "*")])
    make_model_folder(tmp_path / "seeing_old", layouts=three, sensors=True, env={"SENSOR_RANGE": 2.0})
    with pytest.raises(ValueError, match="SENSOR_RANGE"):
        compare.load_models([str(tmp_path / "seeing_old")])


def test_report_pairs_the_same_tasks():
    def row(method, task, outcome, joint, training_seed=""):
        return {"method": method, "layout": "easy", "training_seed": training_seed, "task_seed": task,
                "outcome": outcome, "steps": 50, "execution_time_s": 1.0, "joint_path_length_rad": joint,
                "tcp_path_length_m": 1.0, "inference_time_s": 0.01}
    rows = []
    for task, ppo in ((1, "success"), (2, "success"), (3, "collision")):
        rows += [row("ppo", task, ppo, 3.0, 0), row("rrt_connect", task, "success", 2.0),
                 row("straight", task, ppo, 2.0)]
    text = compare.report(rows)
    assert "| ppo seed 0 | 2 | 1.00 [1.00, 1.00] |" in text
    assert "solved by: ppo seed 0 0, rrt_connect 1" in text

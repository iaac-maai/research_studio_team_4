"""Checks for train_ppo.py. Learning is switched off, so no training happens here."""
import argparse
import csv
import json
import subprocess

import pytest

pytest.importorskip("stable_baselines3")
from stable_baselines3 import PPO

from roboarm_mujoco.rl import arm_env, train_ppo


def test_sensors_and_several_layouts(tmp_path, monkeypatch):
    sizes = []
    monkeypatch.setattr(PPO, "learn", lambda self, total_timesteps: sizes.append(self.observation_space.shape))
    monkeypatch.setattr(train_ppo.evaluate, "__defaults__", (range(5000, 5002), False))
    assert train_ppo.main(["--steps", "10", "--seed", "0", "--label", "t", "--layouts", "easy,one_obstacle",
                           "--sensors", "--results", str(tmp_path)]) == 0
    assert sizes == [(30,)]
    folder, = tmp_path.iterdir()
    assert folder.name.startswith("ppo_t_sensors_easy-one_obstacle_seed0_")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert config["sensors"] is True and config["layouts"] == ["easy", "one_obstacle"]
    with open(folder / "eval_episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["layout"], r["method"]) for r in rows[::2]] == [
        ("easy", "ppo_sensors"), ("easy", "straight"), ("one_obstacle", "ppo_sensors"), ("one_obstacle", "straight")]


def test_run_writes_every_file(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(PPO, "learn", lambda self, total_timesteps: asked.append(total_timesteps))
    assert train_ppo.main(["--steps", "10", "--seed", "0", "--label", "test", "--results", str(tmp_path)]) == 0
    assert asked == [10]
    folder, = tmp_path.iterdir()
    assert {f.name for f in folder.iterdir()} == {"config.json", "training.monitor.csv", "model.zip",
                                                  "eval_episodes.csv"}
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert config["status"] == "finished" and config["training_seed"] == 0
    PPO.load(folder / "model.zip", device="cpu")
    with open(folder / "eval_episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for method in ("ppo", "straight"):
        assert [int(r["task_seed"]) for r in rows if r["method"] == method] == list(train_ppo.EVAL_SEEDS)
    assert all(v != "" for r in rows for k, v in r.items() if k != "training_seed")


def test_new_uncommitted_code_is_noticed(tmp_path, monkeypatch):
    (tmp_path / "new.py").write_text("")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(train_ppo, "HERE", tmp_path)
    args = argparse.Namespace(label="t", layouts=["easy"], sensors=False, seed=0, steps=1)
    assert train_ppo.describe(args)["uncommitted_changes"] is True
    (tmp_path / "new.py").unlink()
    (tmp_path / "result.csv").write_text("")
    assert train_ppo.describe(args)["uncommitted_changes"] is False


def test_straight_is_repeatable():
    def run():
        rows = train_ppo.evaluate("straight", train_ppo.straight_action, arm_env.EASY, "", seeds=range(5000, 5005))
        return [(r["outcome"], r["steps"]) for r in rows]
    assert run() == run()


@pytest.mark.parametrize("args", [["--steps", "0", "--seed", "0"], ["--steps", "10", "--seed", "1000"], [],
                                  ["--steps", "10", "--seed", "0", "--layouts", "nothere"],
                                  ["--steps", "10", "--seed", "0", "--layouts", "easy,easy"]])
def test_bad_arguments_are_refused(args, tmp_path):
    with pytest.raises(SystemExit):
        train_ppo.main(args + ["--results", str(tmp_path)])
    assert not list(tmp_path.iterdir())

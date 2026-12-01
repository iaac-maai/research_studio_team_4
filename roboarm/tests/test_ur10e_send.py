"""ur10e_send.py: print-only by default, refuses unsafe options, never connects without --execute.

Runs the script as a separate process (it selects the UR10e profile itself).
These tests never contact a robot or URSim.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROBOARM = Path(__file__).resolve().parents[1]


def run(*args, profile=None):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy")
    env.pop("ROBOARM_PROFILE", None)
    if profile is not None:
        env["ROBOARM_PROFILE"] = profile
    return subprocess.run([sys.executable, "ur10e_send.py", *args], cwd=ROBOARM, env=env,
                          capture_output=True, text=True, timeout=300)


def test_print_only_by_default():
    res = run()
    assert res.returncode == 0, res.stderr
    assert "PRINT ONLY: nothing was connected or sent." in res.stdout
    assert "waypoints in total" in res.stdout
    assert "gripper CLOSE" in res.stdout and "not commanded" in res.stdout


def test_host_without_execute_does_not_connect():
    res = run("--host", "192.0.2.1")                  # TEST-NET address: nothing answers there
    assert res.returncode == 0, res.stderr
    assert "nothing was connected or sent" in res.stdout


@pytest.mark.parametrize("args", [["--execute"], ["--speed", "2"], ["--speed", "0"], ["--acceleration", "5"]])
def test_unsafe_or_incomplete_options_refused(args):
    res = run(*args)
    assert res.returncode == 2                          # argparse error, before planning
    assert "PRINT ONLY" not in res.stdout


def test_other_profile_refused():
    res = run(profile="default")
    assert res.returncode != 0
    assert "UR10e profile" in res.stderr


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_task_keeps_one_elbow_posture(seed):
    """Stations on one side + one-sided elbow limit: the planned task never flips the elbow."""
    res = run("--seed", str(seed))
    assert res.returncode == 0, res.stderr
    assert "waypoints in total" in res.stdout
    assert "elbow flips" not in res.stdout

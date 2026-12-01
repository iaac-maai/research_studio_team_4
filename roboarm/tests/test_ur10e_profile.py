"""The UR10e profile (profiles.py): defaults untouched, geometry equal to the official DH model.

The profile is chosen with ROBOARM_PROFILE before config.py is imported, so the
checks that need it run in a separate Python process.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import config as cfg
import profiles
import ur10e

ROBOARM = Path(__file__).resolve().parents[1]


def run_with_profile(code, profile="ur10e"):
    env = dict(os.environ, ROBOARM_PROFILE=profile, SDL_VIDEODRIVER="dummy")
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROBOARM, env=env,
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stdout + res.stderr
    return res.stdout


# --------------------------------------------------------------------------- default untouched
def test_default_profile_is_unchanged():
    assert cfg.PROFILE == "default"
    assert cfg.LINK_LENGTHS == [2.1, 1.8, 0.9]
    assert cfg.WRIST_OFFSET == 0.0
    assert cfg.PEDESTAL_HALF_WIDTH == 0.38
    assert cfg.ROBOT_BASE == (0.0, 0.45)


def test_unknown_profile_or_value_rejected():
    with pytest.raises(ValueError):
        profiles.apply({}, "ur99")
    profiles.PROFILES["_bad"] = {"NOT_A_CONFIG_VALUE": 1}
    try:
        with pytest.raises(KeyError):
            profiles.apply({"LINK_LENGTHS": []}, "_bad")
    finally:
        del profiles.PROFILES["_bad"]


def test_profile_values_exist_in_config():
    missing = [k for k in profiles.UR10E if not hasattr(cfg, k)]
    assert missing == []


# --------------------------------------------------------------------------- UR data
def test_lengths_come_from_the_dh_table():
    p = profiles.UR10E
    assert p["LINK_LENGTHS"] == [0.6127, 0.57155, 0.11655]           # |a2|, |a3|, d6
    assert p["WRIST_OFFSET"] == -0.11985                              # -d5
    assert p["ROBOT_BASE"][1] == pytest.approx(profiles.UR10E_MOUNT_HEIGHT + 0.1807)   # mount + d1


def test_dh_model_reaches_about_1_3_m():
    """Sanity check of the DH table: fully stretched, flange about 1.30 m from the shoulder axis in the plane."""
    T = ur10e.flange_pose([0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0])
    shoulder = ur10e.dh_frames([0.0] * 6)[1][:3, 3]
    assert np.hypot(T[0, 3] - shoulder[0], T[2, 3] - shoulder[2]) == pytest.approx(1.30, abs=0.01)


# --------------------------------------------------------------------------- profile in use
def test_planar_ur10e_matches_dh_model():
    out = run_with_profile("""
        import numpy as np, ur10e
        from robot import PlanarArm
        arm = PlanarArm()
        rng = np.random.default_rng(0)
        worst_p = worst_u = 0.0
        for _ in range(300):
            q2d = rng.uniform(-np.pi, np.pi, 3)
            T = ur10e.flange_pose([ur10e.BASE_ANGLE, *(-q2d), ur10e.WRIST2_ANGLE, 0.7])
            flange = arm.forward_kinematics(q2d)[-1]
            u = arm.tool_frame(q2d)[1]
            worst_p = max(worst_p, np.linalg.norm(ur10e.to_plane(T[:3, 3]) - flange))
            worst_u = max(worst_u, np.linalg.norm(np.array([-T[0, 2], T[2, 2]]) - u))
            assert abs(T[1, 3] + 0.17415) < 1e-9          # plane at a constant sideways distance d4
        print(worst_p, worst_u)
    """)
    worst_p, worst_u = map(float, out.split())
    assert worst_p < 1e-9 and worst_u < 1e-9


def test_ur10e_scene_is_usable():
    """Home pose collision-free, A and B reachable with the gripper down, and the task plans."""
    out = run_with_profile("""
        import numpy as np, config as cfg
        from collision import CollisionChecker
        from environment import Environment
        from robot import PlanarArm
        from simulation import Simulation
        arm, env = PlanarArm(), Environment.default()
        home = np.radians(cfg.HOME_CONFIG_DEG)
        print("home_valid", CollisionChecker(arm, env, gripper_closed=False).is_valid(home))
        rng = np.random.default_rng(0)
        for st in ("A", "B"):
            c = env.stations[st].object_rest_center(env.object_size)
            print("ik_" + st, len(arm.ik_solutions(c, np.radians(cfg.GRASP_ANGLE_DEG), rng)))
        sim = Simulation(seed=0)
        sim.request_plan(); sim._worker.join(); sim.update(0.0)
        print("plan", sim.state)
        print("person", cfg.HUMAN_HEIGHT, cfg.HUMAN_RADIUS, max(cfg.HUMAN_SPEED_RANGE))
        print("margins", cfg.HUMAN_MARGIN, cfg.STOP_DISTANCE, cfg.REPLAN_PERIOD)
    """)
    lines = dict(line.split(" ", 1) for line in out.strip().splitlines())
    assert lines["home_valid"] == "True"
    assert int(lines["ik_A"]) >= 1 and int(lines["ik_B"]) >= 1
    assert lines["plan"] == "ready"
    assert lines["person"] == "1.8 0.25 1.4"        # a real worker: not rescaled
    assert lines["margins"] == "0.2 0.2 0.5"        # separations depend on the person, not the arm


def test_planned_task_converts_to_ur10e():
    """A whole planned pick-and-place converts to UR joint paths within the joint limits."""
    out = run_with_profile("""
        import ur10e
        from pick_place import Move
        from simulation import Simulation
        sim = Simulation(seed=0)
        sim.request_plan(); sim._worker.join(); sim.update(0.0)
        n = 0
        for step in sim.plan.steps:
            if isinstance(step, Move):
                ur, _ = ur10e.path_to_ur(step.path)       # raises if a joint limit is broken
                assert ur.shape[1] == 6
                n += len(ur)
        print(n)
    """)
    assert int(out) > 10

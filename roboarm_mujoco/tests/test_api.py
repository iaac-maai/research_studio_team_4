"""Step 5: RobotSim follows the agreed interface (keys, shapes, types).

The team's contract test lives in roboarm_mujoco/rl/test_contract.py (RL
person). This file checks the same agreement until that exists.
"""
import numpy as np
import pytest

from roboarm_mujoco.robot_api import STATE_KEYS, RobotSim


def _check_state(s):
    assert set(s) == set(STATE_KEYS)
    for key, shape in (("q", (3,)), ("tcp", (2,)), ("box_pos", (2,))):
        assert isinstance(s[key], np.ndarray) and s[key].shape == shape and s[key].dtype == float
    assert isinstance(s["box_angle"], float)
    assert isinstance(s["gripper_closed"], bool)
    assert isinstance(s["holding"], bool)


def test_interface_methods_exist():
    for name in ("reset", "step", "set_gripper", "get_state", "in_collision"):
        assert callable(getattr(RobotSim, name))


def test_reset_step_and_state_types():
    sim = RobotSim()
    _check_state(sim.reset(seed=0))
    _check_state(sim.step(np.zeros(3) + sim.home))
    sim.set_gripper(True)
    s = sim.get_state()
    _check_state(s)
    assert s["gripper_closed"] is True
    assert isinstance(sim.in_collision(), bool)


def test_reset_restores_the_start():
    sim = RobotSim()
    first = sim.reset(seed=3)
    for _ in range(20):
        sim.step(sim.home + 0.3)
    sim.set_gripper(True)
    again = sim.reset(seed=3)
    for k in ("q", "tcp", "box_pos"):
        np.testing.assert_allclose(again[k], first[k])
    assert again["gripper_closed"] is False and sim.time == 0.0


def test_step_accepts_lists_and_rejects_wrong_size():
    sim = RobotSim()
    sim.step(list(sim.home))
    with pytest.raises(ValueError):
        sim.step(np.zeros(4))


def test_reset_from_csv():
    layout = pytest.importorskip("roboarm_mujoco.environments.layout",
                                 reason="environments/layout.py not written yet (environments person)")
    from pathlib import Path
    csvs = sorted((Path(layout.__file__).parent).glob("*.csv"))
    if not csvs:
        pytest.skip("no environment CSV files yet")
    sim = RobotSim()
    s = sim.reset(layout_csv=str(csvs[0]), seed=0)
    rows = layout.load_layout(str(csvs[0]))
    obj = next(r for r in rows if r["type"] == "box")
    np.testing.assert_allclose(s["box_pos"], [obj["x"], obj["y"]])


# ------------------------------------------------------------ q_start
def test_q_start_sets_the_start_pose_and_none_means_home():
    sim = RobotSim()
    start = sim.home + np.array([0.05, -0.05, 0.05])
    s = sim.reset(seed=0, q_start=start)
    np.testing.assert_allclose(s["q"], start, atol=1e-12)
    np.testing.assert_allclose(sim.target, start, atol=1e-12)        # the motors hold it, no jump back
    for _ in range(25):
        s = sim.step(start)
    assert np.max(np.abs(s["q"] - start)) < 1e-3
    np.testing.assert_allclose(sim.reset(seed=0)["q"], sim.home, atol=1e-12)


@pytest.mark.parametrize("bad", [[9.0, 0.0, 0.0],          # outside the joint limits
                                 [0.0, -1.5, 0.0],          # arm in collision
                                 [1.0, 2.0],                # wrong size
                                 [np.nan, 0.0, 0.0]])
def test_bad_q_start_is_rejected_and_leaves_the_arm_at_home(bad):
    sim = RobotSim()
    with pytest.raises(ValueError):
        sim.reset(seed=0, q_start=bad)
    s = sim.get_state()
    np.testing.assert_allclose(s["q"], sim.home, atol=1e-12)
    assert sim.in_collision() is False


# ------------------------------------------------------------ speed limit
def test_a_far_target_is_approached_at_most_0_04_rad_per_step():
    """A 1 rad jump in the request used to move the arm at ~10 rad/s. Now the
    motor target moves at most 0.04 rad per step. The real joints overshoot
    that speed briefly while starting (measured up to ~1.5x, the light wrist is
    jerked by the other joints), then follow it at the cap."""
    from roboarm_mujoco import settings as S
    from roboarm_mujoco.tests.helpers import open_layout
    assert S.MAX_JOINT_STEP == pytest.approx(0.04)
    sim = RobotSim.from_layout(open_layout())
    q0 = sim.reset(seed=0)["q"]
    far = q0 + np.array([1.0, -1.0, 1.0])
    prev_q, prev_target, speeds = q0, sim.target, []
    for _ in range(20):
        q = sim.step(far)["q"]
        assert np.max(np.abs(sim.target - prev_target)) <= S.MAX_JOINT_STEP + 1e-12
        speeds.append(np.max(np.abs(q - prev_q)) / S.CONTROL_DT)
        prev_q, prev_target = q, sim.target
    assert max(speeds) < 1.6 * S.MAX_JOINT_SPEED                 # start-up overshoot
    assert max(speeds[10:]) < 1.05 * S.MAX_JOINT_SPEED           # then at the cap


def test_a_far_target_is_still_reached():
    from roboarm_mujoco.tests.helpers import open_layout
    sim = RobotSim.from_layout(open_layout())
    goal = sim.home + np.array([-0.3, 0.3, 0.4])               # 0.4 rad: 10 steps at the cap
    for _ in range(40):
        s = sim.step(goal)
    assert np.max(np.abs(s["q"] - goal)) < 2e-3

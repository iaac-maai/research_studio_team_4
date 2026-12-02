"""Contract test: every robot backend must offer the team's agreed interface.

Owner: RL person. Run from the repository root:

    python -m pytest -q roboarm_mujoco/rl/test_contract.py

The agreed interface (team rules, roboarm_mujoco/README.md section 4):

    reset(layout_csv=None, seed=None, q_start=None) -> state   (q_start None = home pose)
    step(joint_targets)               -> state   absolute joint angles (rad), shape (3,), 0.02 s
    set_gripper(closed)
    get_state()                       -> dict with exactly the keys below
    in_collision()                    -> bool

The keys are written out here on purpose rather than imported from
robot_api.py: this file IS the contract, so a backend cannot change it by
changing its own constant.

q_start must raise ValueError if it is outside the joint limits or in
collision. RobotSim does not have q_start yet (needs the robot person's OK),
so those tests are skipped for it until it does.

Backends: the MuJoCo RobotSim and the kinematic KinematicSim.
"""
import inspect
from pathlib import Path

import numpy as np
import pytest

from roboarm_mujoco.environments.layout import load_layout

# ------------------------------------------------------------ the contract
STATE_KEYS = {"q", "tcp", "box_pos", "box_angle", "gripper_closed", "holding"}
ARRAY_SHAPES = {"q": (3,), "tcp": (2,), "box_pos": (2,)}
BOX_Y_TOLERANCE = 0.02      # m, = OBJECT_REST_GAP in roboarm/config.py
METHODS = ("reset", "step", "set_gripper", "get_state", "in_collision")

LAYOUT_DIR = Path(__file__).resolve().parent.parent / "environments"
LAYOUTS = sorted(LAYOUT_DIR.glob("*.csv"))


# ------------------------------------------------------------ backends
def make_mujoco():
    from roboarm_mujoco.robot_api import RobotSim
    return RobotSim()


def make_kinematic():
    from roboarm_mujoco.rl.kinematic_backend import KinematicSim
    return KinematicSim()


BACKENDS = [
    pytest.param(make_mujoco, id="mujoco"),
    pytest.param(make_kinematic, id="kinematic"),
]


@pytest.fixture(params=BACKENDS)
def robot(request):
    return request.param()


def check_state(s):
    """Every state the backend returns must look exactly like this."""
    assert isinstance(s, dict)
    assert set(s) == STATE_KEYS, f"keys differ: extra {set(s) - STATE_KEYS}, missing {STATE_KEYS - set(s)}"
    for key, shape in ARRAY_SHAPES.items():
        v = s[key]
        assert isinstance(v, np.ndarray), f"{key} is {type(v).__name__}, not ndarray"
        assert v.shape == shape, f"{key} has shape {v.shape}, expected {shape}"
        assert v.dtype == np.float64, f"{key} has dtype {v.dtype}, expected float64"
        assert np.all(np.isfinite(v)), f"{key} contains NaN or inf: {v}"
    assert type(s["box_angle"]) is float, f"box_angle is {type(s['box_angle']).__name__}, not float"
    assert -np.pi <= s["box_angle"] < np.pi, f"box_angle {s['box_angle']} not in [-pi, pi)"
    assert type(s["gripper_closed"]) is bool, "gripper_closed is not a bool"
    assert type(s["holding"]) is bool, "holding is not a bool"


# ------------------------------------------------------------ tests
def test_layout_files_exist():
    assert LAYOUTS, f"no layout CSVs found in {LAYOUT_DIR}"


def test_methods_exist(robot):
    for name in METHODS:
        assert callable(getattr(robot, name, None)), f"backend has no method {name}()"


def test_reset_returns_valid_state(robot):
    check_state(robot.reset(seed=0))
    check_state(robot.get_state())


def test_step_returns_valid_state(robot):
    q0 = robot.reset(seed=0)["q"]
    for _ in range(5):
        check_state(robot.step(q0 + 0.05))      # numpy array (3,)
    check_state(robot.step(list(q0)))           # a plain list is accepted too
    check_state(robot.get_state())


def test_step_moves_towards_target(robot):
    """Targets are absolute joint angles: the arm must get closer to them."""
    q0 = robot.reset(seed=0)["q"]
    target = q0 + np.array([0.1, -0.1, 0.1])
    for _ in range(50):                          # 1 s of simulated time
        s = robot.step(target)
    assert np.max(np.abs(s["q"] - target)) < np.max(np.abs(q0 - target))


def test_step_rejects_wrong_size(robot):
    robot.reset(seed=0)
    for bad in (np.zeros(2), np.zeros(4)):
        with pytest.raises(ValueError):
            robot.step(bad)


def test_gripper_flag(robot):
    robot.reset(seed=0)
    robot.set_gripper(True)
    assert robot.get_state()["gripper_closed"] is True
    robot.set_gripper(False)
    assert robot.get_state()["gripper_closed"] is False


def test_in_collision_is_bool(robot):
    robot.reset(seed=0)
    assert type(robot.in_collision()) is bool


def test_state_is_a_copy(robot):
    """Changing a returned array must not change the robot (RL code keeps old observations)."""
    s = robot.reset(seed=0)
    q_before = s["q"].copy()
    s["q"][:] = 99.0
    s["tcp"][:] = 99.0
    s["box_pos"][:] = 99.0
    again = robot.get_state()
    np.testing.assert_array_equal(again["q"], q_before)
    assert not np.any(again["tcp"] == 99.0) and not np.any(again["box_pos"] == 99.0)


def test_reset_is_repeatable(robot):
    """Same seed, same commands -> same states (needed for reproducible experiments)."""
    def run():
        s0 = robot.reset(seed=7)
        for _ in range(10):
            s = robot.step(s0["q"] + 0.2)
        return s0, s

    a0, a = run()
    b0, b = run()
    for key in ARRAY_SHAPES:
        np.testing.assert_array_equal(a0[key], b0[key])
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("csv", LAYOUTS, ids=[p.stem for p in LAYOUTS])
def test_every_layout_loads(robot, csv):
    """Each layout loads via reset(layout_csv=...); the box starts where the CSV says;
    the start pose is collision-free."""
    s = robot.reset(layout_csv=str(csv), seed=0)
    check_state(s)
    obj = next(r for r in load_layout(csv) if r["type"] == "box")
    # x exactly; y within OBJECT_REST_GAP (the kinematic model rests the box 2 cm above the table)
    assert s["box_pos"][0] == pytest.approx(obj["x"], abs=1e-9)
    assert abs(s["box_pos"][1] - obj["y"]) <= BOX_Y_TOLERANCE + 1e-9
    assert s["gripper_closed"] is False and s["holding"] is False
    assert robot.in_collision() is False, f"start pose collides in {csv.name}"


def need_q_start(robot):
    if "q_start" not in inspect.signature(robot.reset).parameters:
        pytest.skip("reset() has no q_start yet (needs the robot person's OK)")


def test_q_start_sets_the_start_pose(robot):
    need_q_start(robot)
    home = robot.reset(seed=0)["q"]
    start = home + np.array([0.05, -0.05, 0.05])
    np.testing.assert_allclose(robot.reset(seed=0, q_start=start)["q"], start, atol=1e-9)
    np.testing.assert_allclose(robot.reset(seed=0)["q"], home, atol=1e-9)      # None = home again


@pytest.mark.parametrize("bad", [[9.0, 0.0, 0.0], [0.0, -1.5, 0.0]], ids=["outside_limits", "in_collision"])
def test_bad_q_start_is_rejected(robot, bad):
    need_q_start(robot)
    with pytest.raises(ValueError):
        robot.reset(seed=0, q_start=bad)

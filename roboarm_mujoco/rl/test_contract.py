"""Contract test: every robot backend must offer the team's agreed interface.

Owner: RL person. Run from the repository root:

    python -m pytest -q roboarm_mujoco/rl/test_contract.py

The agreed interface (team rules, roboarm_mujoco/README.md section 4):

    reset(layout_csv=None, seed=None) -> state
    step(joint_targets)               -> state   absolute joint angles (rad), shape (3,), 0.02 s
    set_gripper(closed)
    get_state()                       -> dict with exactly the keys below
    in_collision()                    -> bool

The keys are written out here on purpose rather than imported from
robot_api.py: this file IS the contract, so a backend cannot change it by
changing its own constant.

reset(layout_csv=..., seed=...) is checked too. The RL environment needs
both arguments. This is a proposal to confirm with the team.

Backends: the MuJoCo RobotSim now. The kinematic (roboarm-based) adapter
is listed but skipped until someone builds it (owner not decided yet).
"""
from pathlib import Path

import numpy as np
import pytest

from roboarm_mujoco.environments.layout import load_layout

# ------------------------------------------------------------ the contract
STATE_KEYS = {"q", "tcp", "box_pos", "box_angle", "gripper_closed", "holding"}
ARRAY_SHAPES = {"q": (3,), "tcp": (2,), "box_pos": (2,)}
METHODS = ("reset", "step", "set_gripper", "get_state", "in_collision")

LAYOUT_DIR = Path(__file__).resolve().parent.parent / "environments"
LAYOUTS = sorted(LAYOUT_DIR.glob("*.csv"))


# ------------------------------------------------------------ backends
def make_mujoco():
    from roboarm_mujoco.robot_api import RobotSim
    return RobotSim()


BACKENDS = [
    pytest.param(make_mujoco, id="mujoco"),
    pytest.param(None, id="kinematic",
                 marks=pytest.mark.skip(reason="kinematic adapter not built yet (owner to be decided by the team)")),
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
    np.testing.assert_allclose(s["box_pos"], [obj["x"], obj["y"]], atol=1e-9)
    assert s["gripper_closed"] is False and s["holding"] is False
    assert robot.in_collision() is False, f"start pose collides in {csv.name}"

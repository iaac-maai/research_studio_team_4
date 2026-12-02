"""Extra checks for KinematicSim that go beyond the shared contract test."""
import numpy as np
import pytest

from roboarm_mujoco import settings as S
from roboarm_mujoco.rl.kinematic_backend import KinematicSim


@pytest.fixture
def sim():
    return KinematicSim()


def test_speed_limit(sim):
    """A far target moves each joint by exactly the limit, not further."""
    q0 = sim.get_state()["q"]
    q1 = sim.step(q0 + np.array([0.5, -0.5, 0.01]))["q"]
    np.testing.assert_allclose(q1 - q0, [0.04, -0.04, 0.01], atol=1e-12)
    assert S.MAX_JOINT_SPEED * S.CONTROL_DT == pytest.approx(0.04)


def test_stops_at_joint_limits(sim):
    for _ in range(300):
        s = sim.step([99.0, 99.0, 99.0])
    np.testing.assert_allclose(s["q"], sim.upper)


def test_arm_hitting_something_is_a_collision(sim):
    hit = False
    for _ in range(200):
        sim.step([0.0, 0.0, -1.5])            # arm flat, gripper pointing down
        hit = hit or sim.in_collision()
    assert hit


def test_collision_between_two_steps_is_seen(sim):
    """Start and end are free, but the movement between them is blocked."""
    path = sim._checker.interpolate(np.radians([0, 60, 0]), np.radians([180, -60, 0]), include_start=True)
    ok = sim._checker.valid_batch(path)
    first, last = np.flatnonzero(ok)[[0, -1]]
    assert not ok[first:last].all(), "this test needs a blocked movement"
    sim._q_before, sim._q = path[first], path[last]
    assert sim.in_collision() is True
    sim._q_before = sim._q
    assert sim.in_collision() is False


def test_failed_reset_changes_nothing(sim):
    before = sim.step(sim.home + 0.02)["q"]
    with pytest.raises(ValueError):
        sim.reset(q_start=[9.0, 0.0, 0.0])
    np.testing.assert_array_equal(sim.get_state()["q"], before)


def test_rejects_nan(sim):
    with pytest.raises(ValueError):
        sim.step([np.nan, 0.0, 0.0])

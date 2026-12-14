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


# ------------------------------------------------------------ distance sensors
@pytest.mark.parametrize("name", ["easy", "cluttered", "cluttered_hard"])
def test_sensors_agree_with_the_collision_checker(name):
    from roboarm_mujoco.rl.arm_env import EASY, is_free
    from roboarm_mujoco.rl.kinematic_backend import NOT_SENSED_BY_LINK_1, SENSOR_RANGE
    sim, rng, checked = KinematicSim(str(EASY.with_name(f"{name}.csv"))), np.random.default_rng(0), 0
    while checked < 30:
        q = rng.uniform(sim.lower, sim.upper)
        if not is_free(sim, q):
            continue
        checked += 1
        c, out = sim._checker, sim.sense()
        assert out.shape == (6, 3) and np.all(np.abs(out) <= 1)
        sa, sb, radii = c._parts(q[None])
        gap = c._env_clearance(sa, sb, radii)[0]
        gap[0, [n in NOT_SENSED_BY_LINK_1 for n in c.poly_names]] = np.inf
        for part in range(6):
            d, o = gap[part].min(), gap[part].argmin()
            if d >= SENSOR_RANGE:
                assert not out[part].any()
                continue
            assert out[part, 0] == pytest.approx(1 - d / SENSOR_RANGE)
            assert np.linalg.norm(out[part, 1:]) == pytest.approx(1)
            # moving the part that far in that direction makes it just touch, not more
            move = out[part, 1:] * d
            A, B = sa.copy(), sb.copy()
            A[0, part] += move
            B[0, part] += move
            assert c._env_clearance(A, B, radii)[0, part, o] == pytest.approx(0, abs=1e-6)


def test_sensors_do_not_change_the_robot():
    sim = KinematicSim()
    before, hit = sim.get_state()["q"], sim.in_collision()
    sim.sense()
    np.testing.assert_array_equal(sim.get_state()["q"], before)
    assert sim.in_collision() == hit
    assert not sim._checker.ignore[0, sim._checker.poly_names.index("Floor")]     # still a collision


def test_sensors_point_down_at_the_floor_and_work_while_colliding():
    from roboarm_mujoco.rl.arm_env import EASY
    sim, found = KinematicSim(str(EASY)), False
    for q in np.random.default_rng(1).uniform(sim.lower, sim.upper, (300, 3)):
        sim._q = sim._q_before = q                   # poses in collision too
        assert np.all(np.isfinite(sim.sense()))
        c = sim._checker
        sa, sb, radii = c._parts(q[None])
        gap = c._env_clearance(sa, sb, radii)[0]
        for part in range(1, 6):
            if min(sa[0, part, 1], sb[0, part, 1]) > 0 and gap[part].argmin() == c.poly_names.index("Floor") and 0 < gap[part].min() < 1:
                np.testing.assert_allclose(sim.sense()[part, 1:], [0, -1], atol=1e-9)
                found = True
    assert found

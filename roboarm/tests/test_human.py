"""Moving person (human.py): trajectories, body shape, collision integration."""
import numpy as np
import pytest

import config as cfg
from collision import CollisionChecker
from environment import Environment
from geometry import polygon_area
from human import Human, Trajectory, back_and_forth, default_human, random_walk, rolling
from robot import PlanarArm
from simulation import Simulation


# ------------------------------------------------------------ trajectories
def test_trajectory_interpolates_and_repeats():
    tr = Trajectory([0.0, 2.0, 3.0, 5.0], [0.0, 2.0, 2.0, 0.0])
    assert tr.period == 5.0
    assert tr.x(1.0) == pytest.approx(1.0)
    assert tr.x(2.5) == pytest.approx(2.0)          # pause
    assert tr.x(4.0) == pytest.approx(1.0)
    assert tr.x(6.0) == pytest.approx(tr.x(1.0))    # periodic
    assert tr.vx(1.0) == pytest.approx(1.0)
    assert tr.vx(2.5) == pytest.approx(0.0)
    assert tr.vx(4.0) == pytest.approx(-1.0)


def test_trajectory_rejects_bad_input():
    with pytest.raises(ValueError):
        Trajectory([0.0, 1.0, 1.0], [0.0, 1.0, 2.0])   # not strictly increasing
    with pytest.raises(ValueError):
        Trajectory([1.0, 2.0], [0.0, 1.0])             # must start at t = 0


def test_back_and_forth_speed_and_pauses():
    tr = back_and_forth(1.0, 3.0, speed=0.5, pause=1.0)
    assert tr.period == pytest.approx(2 * (4.0 + 1.0))
    t = np.linspace(0, tr.period, 500)
    assert tr.x(t).min() == pytest.approx(1.0) and tr.x(t).max() == pytest.approx(3.0)
    assert np.max(np.abs(tr.vx(t))) == pytest.approx(0.5)


def test_random_walk_is_repeatable_and_stays_in_region():
    a = random_walk(np.random.default_rng(5), 0.8, 3.2)
    b = random_walk(np.random.default_rng(5), 0.8, 3.2)
    c = random_walk(np.random.default_rng(6), 0.8, 3.2)
    np.testing.assert_allclose(a.xs, b.xs)
    np.testing.assert_allclose(a.times, b.times)
    assert not np.allclose(a.xs[:3], c.xs[:3])
    assert a.xs.min() >= 0.8 and a.xs.max() <= 3.2
    assert a.xs[-1] == pytest.approx(a.xs[0])        # closed loop -> no jump when it repeats
    t = np.linspace(0, a.period, 2000)
    speeds = np.abs(a.vx(t))
    assert speeds.max() <= cfg.HUMAN_SPEED_RANGE[1] + 1e-9
    assert np.any(speeds == 0.0)                     # it stops sometimes (irregular)
    # positions are continuous: no teleporting between close time samples
    assert np.max(np.abs(np.diff(a.x(t)))) < 0.05


# ------------------------------------------------------------ body
def test_body_polygon_is_convex_ccw_and_inside_capsule():
    h = Human("P", back_and_forth(1.0, 2.0), height=1.8, radius=0.25)
    poly = h.polygon(0.0)
    assert polygon_area(poly) > 0                    # counter-clockwise
    a, b = poly, np.roll(poly, -1, axis=0)
    c = np.roll(poly, -2, axis=0)
    turn = (b - a)[:, 0] * (c - b)[:, 1] - (b - a)[:, 1] * (c - b)[:, 0]
    assert np.all(turn >= -1e-12)                    # convex
    assert poly[:, 1].min() == pytest.approx(0.0) and poly[:, 1].max() == pytest.approx(1.8)
    # every vertex lies on the capsule surface (distance 0 from it)
    np.testing.assert_allclose(h.distance_to_points(poly, 0.0), 0.0, atol=1e-9)
    assert h.distance_to_points([1.0, 0.9], 0.0) == pytest.approx(-0.25)


def test_body_moves_with_trajectory():
    h = Human("P", back_and_forth(1.0, 3.0, speed=1.0, pause=0.0))
    assert h.position(0.0)[0] == pytest.approx(1.0)
    assert h.position(1.0)[0] == pytest.approx(2.0)
    np.testing.assert_allclose(h.polygon(1.0) - h.polygon(0.0), [[1.0, 0.0]] * len(h.polygon(0.0)))
    assert h.velocity(0.5)[0] == pytest.approx(1.0) and h.speed(2.5) == pytest.approx(1.0)
    lo, hi = h.occupied_interval(0.0, 1.0)
    assert lo == pytest.approx(1.0 - h.radius, abs=0.03) and hi == pytest.approx(2.0 + h.radius, abs=0.03)


def test_default_human_patterns():
    assert default_human("walk").trajectory.xs.min() == pytest.approx(cfg.HUMAN_REGION[0])
    assert default_human("random").trajectory.xs.max() <= cfg.HUMAN_REGION[1]
    with pytest.raises(ValueError):
        default_human("teleport")


def test_rolling_slows_down_and_stays_in_region():
    """Each push starts fast and loses speed steadily until it stops (like a ball)."""
    lo, hi = cfg.HUMAN_REGION
    tr = rolling(np.random.default_rng(3), lo, hi)
    assert tr.xs.min() >= lo - 1e-9 and tr.xs.max() <= hi + 1e-9
    assert tr.xs[-1] == pytest.approx(tr.xs[0])             # closed loop
    speeds = np.abs(np.diff(tr.xs) / np.diff(tr.times))
    assert speeds.max() <= cfg.PREDICTION_MAX_SPEED          # the "reachable" model stays valid
    # within each roll (between rests) the speed never increases
    rolls, current = [], []
    for v in speeds:
        if v < 1e-9:
            if current:
                rolls.append(current)
            current = []
        else:
            current.append(v)
    if current:
        rolls.append(current)
    assert len(rolls) >= 2
    for r in rolls:
        assert all(b <= a + 1e-9 for a, b in zip(r, r[1:]))
        assert r[0] > 2 * r[-1]                              # clearly slower at the end than at the push


def test_rolling_is_repeatable_with_a_seed():
    lo, hi = cfg.HUMAN_REGION
    a, b = rolling(np.random.default_rng(5), lo, hi), rolling(np.random.default_rng(5), lo, hi)
    assert np.array_equal(a.times, b.times) and np.array_equal(a.xs, b.xs)
    assert default_human("rolling", seed=5).trajectory.xs.max() <= hi + 1e-9


# ------------------------------------------------------------ integration
def test_environment_without_humans_is_unchanged():
    env = Environment.default()
    names = [n for n, _ in env.collision_polygons()]
    env.humans.append(default_human("walk"))
    assert [n for n, _ in env.collision_polygons()] == names + ["Person"]
    assert [n for n, _ in env.collision_polygons(include_humans=False)] == names
    static = env.without_humans()
    assert static.humans == [] and len(env.humans) == 1


def test_collision_checker_sees_person_at_env_time():
    robot = PlanarArm()
    env = Environment.default()
    q = np.radians(cfg.HOME_CONFIG_DEG)
    tcp = robot.tcp(q)
    # a person who stands under the tool at t = 0 and is far away at t = 10
    tall = tcp[1] + 0.5
    env.humans.append(Human("P", Trajectory([0.0, 1.0, 10.0, 20.0], [tcp[0], tcp[0], -3.9, -3.9]),
                            height=tall, radius=0.25))
    assert CollisionChecker(robot, env.without_humans()).is_valid(q)
    env.time = 0.0
    assert not CollisionChecker(robot, env).is_valid(q)
    env.time = 10.0
    assert CollisionChecker(robot, env).is_valid(q)


def test_simulation_person_walks_and_planner_ignores_it():
    sim = Simulation(seed=0)
    sim.toggle_human("walk")
    assert sim.human is not None
    x0 = sim.human.position(sim.env.time)[0]
    for _ in range(30):
        sim.update(1 / 30)
    assert sim.env.time == pytest.approx(1.0)
    assert sim.human.position(sim.env.time)[0] != pytest.approx(x0)  # walks even while idle
    assert np.isfinite(sim.human_clearance())
    # planning works on the static scene: the plan copy has no person
    sim.request_plan()
    sim._worker.join()
    sim.update(0.0)
    assert sim.state == "ready", sim.status
    sim.toggle_human()
    assert sim.human is None and sim.human_clearance() == float("inf")


def test_contact_time_is_counted():
    sim = Simulation(seed=0)
    tcp = sim.robot.tcp(sim.q)
    sim.env.humans.append(Human("P", Trajectory([0.0, 100.0], [tcp[0], tcp[0]]), height=tcp[1] + 0.5))
    assert sim.human_clearance() < 0
    for _ in range(10):
        sim.update(0.1)
    assert sim.human_contact_time == pytest.approx(1.0)

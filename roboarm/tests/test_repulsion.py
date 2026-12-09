"""Repulsive cost on the geodesic grid (repulsion.py + the cost option of geodesic.py)."""
import numpy as np
import pytest

pytest.importorskip("scipy")

import config as cfg
import geodesic as g
from planner import PlanningProblem
from repulsion import PersonRepulsion, arm_person_gap, static_person


def _square(n=41):
    grid = g.Grid([0.0, 0.0], [1.0, 1.0], 1.0 / (n - 1))
    a = np.ravel_multi_index((5, n // 2), grid.shape)
    b = np.ravel_multi_index((n - 6, n // 2), grid.shape)
    return grid, np.ones(grid.size, bool), a, b


def _bump(grid, beta, centre=(0.5, 0.5)):
    """A repulsive point in the middle of the straight line from a to b."""
    d = np.linalg.norm(grid.points() - np.array(centre), axis=1)
    return np.minimum(1.0 + beta / np.maximum(d, 0.02) ** 2, 50.0)


def test_unit_cost_gives_exactly_the_ordinary_heat_distance():
    grid, free, a, _ = _square()
    plain = g.HeatSolver(grid, free).distance(np.array([a]))
    ones = g.HeatSolver(grid, free, cost=np.ones(grid.size)).distance(np.array([a]))
    assert np.array_equal(plain, ones)
    assert np.array_equal(g.dijkstra_distance(grid, free, [a]),
                          g.dijkstra_distance(grid, free, [a], cost=np.ones(grid.size)))


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_uniform_cost_scales_the_distance(method):
    grid, free, a, b = _square()
    fn = g.heat_distance if method == "heat" else g.dijkstra_distance
    d1 = fn(grid, free, np.array([a]))
    d2 = fn(grid, free, np.array([a]), cost=np.full(grid.size, 2.0))
    assert d2[b] == pytest.approx(2.0 * d1[b], rel=0.02)


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_path_bends_away_from_a_repulsive_point(method):
    grid, free, a, b = _square()
    fn = g.heat_distance if method == "heat" else g.dijkstra_distance
    pts = grid.points()
    for beta, bends in ((0.0, False), (0.01, True)):
        d = fn(grid, free, np.array([a]), cost=_bump(grid, beta) if beta else None)
        cells = g.descend(grid, free, d, b, [a])
        assert cells is not None and cells[-1] == a
        closest = np.linalg.norm(pts[cells] - 0.5, axis=1).min()
        if bends:
            assert closest > 0.10            # keeps away from the point (measured: 0.125)
        else:
            assert closest < 0.03            # goes straight through it


def test_weighted_heat_is_close_to_weighted_dijkstra():
    grid, free, a, b = _square()
    cost = _bump(grid, 0.01)
    h = g.heat_distance(grid, free, np.array([a]), cost=cost)[b]
    d = g.dijkstra_distance(grid, free, [a], cost=cost)[b]
    assert h == pytest.approx(d, rel=0.15)


def test_cost_must_be_at_least_one():
    grid, free, *_ = _square(11)
    with pytest.raises(ValueError):
        g.HeatSolver(grid, free, cost=np.full(grid.size, 0.5))


def _scene():
    from collision import CollisionChecker
    from environment import Environment
    from robot import PlanarArm
    robot, env = PlanarArm(), Environment.default()
    return robot, env, CollisionChecker(robot, env, margin=cfg.PLANNING_MARGIN)


def test_gap_matches_the_person_model():
    robot, _, checker = _scene()
    person = static_person(1.2)
    rng = np.random.default_rng(0)
    Q = robot.sample(rng, 20)
    gap = arm_person_gap(robot, person, Q, checker.finger_offset)
    for q, g_ in zip(Q, gap):
        sa, sb, radii = robot.collision_parts(q, checker.finger_offset)
        assert g_ == pytest.approx(person.clearance_to_capsules(sa[0], sb[0], radii, 0.0), abs=1e-9)


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_beta_zero_planner_equals_the_ordinary_planner(method):
    robot, _, checker = _scene()
    problem = PlanningProblem(checker, robot.lower, robot.upper)
    start = np.radians(cfg.HOME_CONFIG_DEG[:3])
    goal = start + np.radians([30.0, 0.0, 0.0])
    rep = PersonRepulsion(robot, static_person(1.2), beta=0.0, finger_offset=checker.finger_offset)
    a = g.GeodesicPlanner(method, extras=(0.02,)).plan(start, [goal], problem)
    b = g.GeodesicPlanner(method, extras=(0.02,), repulsion=rep).plan(start, [goal], problem)
    assert a.success and b.success, (a.message, b.message)
    assert np.array_equal(np.array(a.path), np.array(b.path))

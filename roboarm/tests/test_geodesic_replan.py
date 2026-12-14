"""Replanning around a moving person with the heat method (geodesic_replan.py)."""
import numpy as np
import pytest

pytest.importorskip("scipy")

import config as cfg
import geodesic as g
from human_aware import HumanGuard, POLICIES, person_checker
from repulsion import arm_person_gap, densify_path, static_person


def _square(n=41):
    grid = g.Grid([0.0, 0.0], [1.0, 1.0], 1.0 / (n - 1))
    a = np.ravel_multi_index((5, n // 2), grid.shape)
    b = np.ravel_multi_index((n - 6, n // 2), grid.shape)
    return grid, np.ones(grid.size, bool), a, b


def _disc(grid, r=0.15):
    return np.linalg.norm(grid.points() - 0.5, axis=1) < r


def test_reweighted_with_a_cost_matches_a_fresh_solver():
    grid, free, a, _ = _square()
    cost = 1.0 + 0.01 / np.maximum(np.linalg.norm(grid.points() - 0.5, axis=1), 0.02) ** 2
    fresh = g.HeatSolver(grid, free, cost=cost).distance([a])
    reused = g.HeatSolver(grid, free).reweighted(cost).distance([a])
    assert np.allclose(fresh, reused)


def test_reweighting_keeps_the_original_solver_unchanged():
    grid, free, a, _ = _square()
    base = g.HeatSolver(grid, free)
    before = base.distance([a])
    base.reweighted(np.full(grid.size, 3.0))
    assert np.array_equal(before, base.distance([a]))


@pytest.mark.parametrize("r", [0.1, 0.15, 0.25])
def test_blocked_cells_act_like_an_obstacle(r):
    """A blocked disc (kept in the matrices, X = 0 there) gives a path that goes around it
    and is nearly as short as the exact shortest path with the disc removed (measured:
    within 4 %). The distance VALUE behind the disc is underestimated; only the path is used."""
    grid, free, a, b = _square()
    blocked = _disc(grid, r)
    ok = free & ~blocked
    d_heat = g.HeatSolver(grid, free).reweighted(np.where(blocked, 1e3, 1.0), blocked).distance([a])
    length = lambda cells: np.linalg.norm(np.diff(grid.points(cells), axis=0), axis=1).sum()
    cells = g.descend(grid, ok, d_heat, b, [a])
    exact = g.descend(grid, ok, g.dijkstra_distance(grid, ok, [a]), b, [a])
    assert cells is not None and not blocked[cells].any()
    assert length(cells) == pytest.approx(length(exact), rel=0.06)


def _scene(person_x=1.1, height=0.9):
    from collision import CollisionChecker
    from environment import Environment
    from repulsive_experiment import station_pose
    from robot import PlanarArm
    robot, env = PlanarArm(), Environment.default()
    static = CollisionChecker(robot, env, margin=cfg.PLANNING_MARGIN)
    rng = np.random.default_rng(0)
    qa, qb = station_pose(robot, static, "A", rng), station_pose(robot, static, "B", rng)
    env.humans = [static_person(person_x, height=height)]
    env.time = 0.0
    return robot, env, qa, qb


@pytest.mark.parametrize("kind", ["heat", "repulsive"])
def test_replanned_path_keeps_the_safety_margin(kind):
    from geodesic_replan import GeodesicReplanner
    robot, env, qa, qb = _scene()
    planner = GeodesicReplanner(kind)
    path, msg, prep = planner.plan(robot, env, qa, qb, None, np.random.default_rng(1))
    assert path is not None, msg
    assert np.allclose(path[0], qa) and np.allclose(path[-1], qb)
    checker = person_checker(robot, env.humans, 0.0, cfg.HUMAN_MARGIN, None, False)
    assert checker.path_valid(path)
    assert prep > 0                     # first query maps the static scene ...
    _, _, prep2 = planner.plan(robot, env, qa, qb, None, np.random.default_rng(1))
    assert prep2 == 0                   # ... later queries reuse it


def test_repulsive_replan_spends_less_time_near_the_person():
    from geodesic_replan import GeodesicReplanner
    robot, env, qa, qb = _scene()
    person = env.humans[0]
    near = {}
    for kind in ("heat", "repulsive"):
        path, msg, _ = GeodesicReplanner(kind).plan(robot, env, qa, qb, None, np.random.default_rng(1))
        assert path is not None, msg
        gap = arm_person_gap(robot, person, densify_path(path, 20), robot.finger_open)
        near[kind] = float(np.mean(gap < 0.3))
    assert near["repulsive"] <= near["heat"]


def test_person_moves_and_the_replanner_follows():
    """Same static map, person in a new place: the new path keeps the margin there."""
    from geodesic_replan import GeodesicReplanner
    robot, env, qa, qb = _scene(1.0)
    planner = GeodesicReplanner("repulsive")
    planner.plan(robot, env, qa, qb, None, np.random.default_rng(1))
    env.humans = [static_person(1.4, height=0.9)]
    path, msg, prep = planner.plan(robot, env, qa, qb, None, np.random.default_rng(1))
    assert path is not None, msg
    assert prep == 0
    assert person_checker(robot, env.humans, 0.0, cfg.HUMAN_MARGIN, None, False).path_valid(path)


@pytest.mark.parametrize("policy", ["replan_heat", "replan_repulsive"])
def test_new_policies_exist(policy):
    assert policy in POLICIES
    guard = HumanGuard(policy)
    assert guard.geodesic is not None and "prep_s" in guard.stats

"""Geodesic planner on a joint-space grid (geodesic.py): heat method and Dijkstra."""
import numpy as np
import pytest

pytest.importorskip("scipy")

import config as cfg
import geodesic as g
from planner import PlanningProblem, make_planner


def _centre_grid(n, dim):
    grid = g.Grid([0.0] * dim, [1.0] * dim, 1.0 / (n - 1))
    src = np.ravel_multi_index(tuple([n // 2] * dim), grid.shape)
    pts = grid.points()
    return grid, src, np.linalg.norm(pts - pts[src], axis=1)


@pytest.mark.parametrize("dim, n", [(2, 41), (3, 21)])
@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_distance_in_empty_space_is_close_to_euclidean(dim, n, method):
    grid, src, true = _centre_grid(n, dim)
    free = np.ones(grid.size, bool)
    d = (g.heat_distance if method == "heat" else g.dijkstra_distance)(grid, free, np.array([src]))
    far = true > 0.1
    rel = np.abs(d[far] - true[far]) / true[far]
    assert rel.mean() < 0.10                      # measured: 4-8 %
    assert d[src] == pytest.approx(0.0, abs=1e-9)


def _wall_world():
    """Unit square, wall at x = 0.5 from the floor up to y = 0.8: the way round is over the top."""
    grid = g.Grid([0.0, 0.0], [1.0, 1.0], 0.025)
    pts = grid.points()
    free = ~((np.abs(pts[:, 0] - 0.5) < 0.03) & (pts[:, 1] < 0.8))
    a = np.ravel_multi_index((10, 5), grid.shape)
    b = np.ravel_multi_index((30, 5), grid.shape)
    around = np.linalg.norm(pts[a] - [0.5, 0.8]) + np.linalg.norm([0.5, 0.8] - pts[b])
    return grid, free, a, b, around


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_distance_goes_around_a_wall_and_descent_stays_free(method):
    grid, free, a, b, around = _wall_world()
    d = (g.heat_distance if method == "heat" else g.dijkstra_distance)(grid, free, np.array([a]))
    assert d[b] == pytest.approx(around, rel=0.15)  # measured: +6 % heat, +10 % Dijkstra
    cells = g.descend(grid, free, d, b, [a])
    assert cells is not None and cells[-1] == a and free[cells].all()
    assert np.all(np.diff(d[cells]) < 0)            # always downhill
    assert np.isinf(d[~free]).all()


def test_unconnected_cells_have_infinite_distance():
    grid = g.Grid([0.0, 0.0], [1.0, 1.0], 0.05)
    pts = grid.points()
    free = np.abs(pts[:, 0] - 0.5) > 0.06           # a full wall: two separate halves
    src = np.ravel_multi_index((2, 2), grid.shape)
    other = np.ravel_multi_index((18, 2), grid.shape)
    for d in (g.heat_distance(grid, free, np.array([src])), g.dijkstra_distance(grid, free, np.array([src]))):
        assert np.isfinite(d[src]) and np.isinf(d[other])


def test_prefactored_solver_answers_many_goals_like_a_fresh_one():
    """One HeatSolver (factorised once) asked for several goals gives the same maps as
    building everything from scratch for each goal: moving the goal is only substitutions."""
    grid, free, a, b, _ = _wall_world()
    solver = g.HeatSolver(grid, free)
    for goal in (a, b, np.ravel_multi_index((20, 39), grid.shape)):
        fresh = g.heat_distance(grid, free, np.array([goal]))
        reused = solver.distance(np.array([goal]))
        assert np.array_equal(np.isinf(fresh), np.isinf(reused))
        assert np.allclose(fresh[np.isfinite(fresh)], reused[np.isfinite(reused)], atol=1e-9)
        assert reused[goal] == pytest.approx(0.0, abs=1e-9)
    assert solver.queries == 3


def test_prefactored_solver_with_two_goals_and_two_regions():
    grid = g.Grid([0.0, 0.0], [1.0, 1.0], 0.05)
    pts = grid.points()
    free = np.abs(pts[:, 0] - 0.5) > 0.06           # a full wall: two separate halves
    left = np.ravel_multi_index((2, 2), grid.shape)
    left2 = np.ravel_multi_index((2, 18), grid.shape)
    right = np.ravel_multi_index((18, 2), grid.shape)
    solver = g.HeatSolver(grid, free)
    assert solver.n_regions == 2
    d = solver.distance(np.array([left, left2]))
    assert np.isinf(d[right]) and min(d[left], d[left2]) == pytest.approx(0.0, abs=1e-9)
    near2 = np.ravel_multi_index((2, 16), grid.shape)  # 0.1 from the 2nd goal, 0.7 from the 1st
    assert d[near2] == pytest.approx(0.1, abs=0.05)      # distance to the NEAREST goal
    d = solver.distance(np.array([right]))           # same factorisation, other region
    assert d[right] == pytest.approx(0.0, abs=1e-9) and np.isinf(d[left])


def test_prefactored_solver_rejects_a_blocked_goal():
    grid, free, *_ = _wall_world()
    with pytest.raises(ValueError):
        g.HeatSolver(grid, free).distance(np.array([np.flatnonzero(~free)[0]]))


class _WallChecker:
    """2D toy world for the planner: a wall at x = 0.5 for y < `top`, kept `margin` away."""

    class _Robot:
        @staticmethod
        def within_limits(Q):
            Q = np.atleast_2d(Q)
            return np.all((Q >= 0.0) & (Q <= 1.0), axis=1)

    def __init__(self, top, margin=0.02):
        self.top, self.margin, self.robot, self.checks = top, margin, self._Robot(), 0

    def valid_batch(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        self.checks += len(Q)
        dx = np.abs(Q[:, 0] - 0.5) - 0.02
        dy = Q[:, 1] - self.top
        dist = np.where(dy > 0, np.hypot(np.maximum(dx, 0), dy), dx)     # distance to the wall
        return self.robot.within_limits(Q) & (dist > self.margin)

    def is_valid(self, q):
        return bool(self.valid_batch(q)[0])

    def edge_valid(self, qa, qb):
        t = np.linspace(0, 1, 50)[:, None]
        return bool(np.all(self.valid_batch(qa + t * (np.asarray(qb) - qa))))


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_planner_finds_a_valid_path_round_the_wall(method):
    checker = _WallChecker(top=0.7)
    problem = PlanningProblem(checker, [0.0, 0.0], [1.0, 1.0])
    start, goal = np.array([0.2, 0.1]), np.array([0.8, 0.1])
    res = g.GeodesicPlanner(method, cell=0.025, extras=(0.0, 0.02)).plan(start, [goal], problem)
    assert res.success, res.message
    path = np.array(res.path)
    assert np.allclose(path[0], start) and np.allclose(path[-1], goal) and res.goal_index == 0
    assert all(checker.edge_valid(a, b) for a, b in zip(path[:-1], path[1:]))
    assert path[:, 1].max() > 0.7                   # it went over the wall


def test_planner_reports_failure_when_there_is_no_way():
    checker = _WallChecker(top=1.5)                 # the wall closes the whole square
    problem = PlanningProblem(checker, [0.0, 0.0], [1.0, 1.0])
    res = g.GeodesicPlanner("heat", cell=0.05, extras=(0.0,)).plan(
        np.array([0.2, 0.1]), [np.array([0.8, 0.1])], problem)
    assert not res.success and "not connected" in res.message


def test_factory_and_extra_margin_is_restored():
    assert isinstance(make_planner("geodesic_heat"), g.GeodesicPlanner)
    assert make_planner("geodesic_dijkstra").method == "dijkstra"
    checker = _WallChecker(top=0.7)
    g.grid_free(checker, g.Grid([0, 0], [1, 1], 0.1), 0.05)
    assert checker.margin == 0.02                   # the margin is only raised during the call


def _default_scene():
    from collision import CollisionChecker
    from environment import Environment
    from robot import PlanarArm
    robot, env = PlanarArm(), Environment.default()
    return robot, env, lambda **kw: CollisionChecker(robot, env, margin=cfg.PLANNING_MARGIN, **kw)


def test_scene_key_changes_exactly_when_the_free_cells_can_change():
    from robot import HeldObject
    robot, env, checker = _default_scene()
    grid = g.Grid(robot.lower, robot.upper, 0.2)
    key = g.scene_key(checker(), grid, 0.02)
    assert key is not None and key == g.scene_key(checker(), grid, 0.02)     # same scene, new checker
    assert key != g.scene_key(checker(), grid, 0.05)                         # other extra margin
    assert key != g.scene_key(checker(), g.Grid(robot.lower, robot.upper, 0.1), 0.02)
    held = HeldObject((0.1, 0.1), np.array([0.2, 0.0]), 0.0)
    assert key != g.scene_key(checker(held=held), grid, 0.02)               # carrying the box
    movable = next(i for i, o in enumerate(env.obstacles) if o.movable)
    env.move_obstacle(movable, (0.1, 0.0))
    assert key != g.scene_key(checker(), grid, 0.02)                         # an obstacle was dragged
    robot.set_link_length(0, robot.lengths[0] + 0.1)
    assert g.scene_key(checker(), grid, 0.02) != key                         # link length slider
    assert g.scene_key(_WallChecker(top=0.7), grid, 0.02) is None            # unknown checker: no cache


@pytest.mark.parametrize("method", ["heat", "dijkstra"])
def test_second_query_in_the_same_scene_reuses_the_map(method):
    """Two queries in an unchanged scene: the free cells are mapped once and (heat) the
    matrices are factorised once; the paths equal those of a planner without a cache."""
    robot, env, checker = _default_scene()
    problem = PlanningProblem(checker(), robot.lower, robot.upper)
    start = np.radians(cfg.HOME_CONFIG_DEG[:3])
    goals = [start + np.radians([20.0, -20.0, 0.0]), start + np.radians([30.0, 0.0, 0.0])]
    assert all(problem.is_valid(q) for q in goals)
    cached = g.GeodesicPlanner(method, extras=(0.02,))
    fresh = g.GeodesicPlanner(method, extras=(0.02,))
    fresh.cache_size = 0
    for q in goals:
        a = cached.plan(start, [q], problem)
        b = fresh.plan(start, [q], problem)
        assert a.success and b.success, (a.message, b.message)
        assert np.allclose(np.array(a.path), np.array(b.path))
    assert cached.stats["grid_builds"] == 1 and cached.stats["cache_hits"] == 1
    assert fresh.stats["grid_builds"] == 2 and fresh.stats["cache_hits"] == 0
    if method == "heat":
        (entry,) = cached._cache.values()
        assert entry["solver"].queries == 2


def test_cache_forgets_the_oldest_scene():
    robot, env, checker = _default_scene()
    planner = g.GeodesicPlanner("dijkstra")
    planner.cache_size = 2
    grid = g.Grid(robot.lower, robot.upper, 0.2)
    for extra in (0.02, 0.05, 0.10, 0.02):
        planner._scene(checker(), grid, extra)
    assert planner.stats["grid_builds"] == 4 and len(planner._cache) == 2   # 0.02 was evicted, then rebuilt


def test_pick_and_place_with_the_geodesic_planner():
    """End to end on the default scene with the default grid (about 10 s). A coarser
    0.1 rad grid fails here: its steps cut through the safety margin."""
    from environment import Environment
    from pick_place import TaskPlanner
    from robot import PlanarArm
    robot = PlanarArm()
    plan = TaskPlanner(robot, Environment.default(), backend="geodesic_dijkstra",
                       rng=np.random.default_rng(0)).plan_pick_and_place(np.radians(cfg.HOME_CONFIG_DEG[:3]))
    assert plan.success, plan.message
    assert plan.metrics["joint_path_length_rad"] > 0

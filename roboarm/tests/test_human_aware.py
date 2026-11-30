"""Reacting to the moving person (human_aware.py): stop baseline and replanning."""
import numpy as np
import pytest

import config as cfg
from collision import CollisionChecker
from environment import Environment
from human import Human, Trajectory
from human_aware import HumanGuard, person_checker, replan_move
from robot import PlanarArm
from simulation import Simulation


def standing(x, **kw):
    """A person who stands still at x."""
    return Human("P", Trajectory([0.0, 100.0], [x, x]), **kw)


def ready_sim(seed=0):
    sim = Simulation(seed=seed)
    sim.request_plan()
    sim._worker.join()
    sim.update(0.0)
    assert sim.state == "ready", sim.status
    return sim


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        HumanGuard("dance")


def test_inflated_person_is_larger_everywhere():
    h = standing(1.0, height=1.8, radius=0.25)
    big = h.inflated(0.3)
    assert big.radius == pytest.approx(0.55) and big.height == pytest.approx(2.4)
    assert big.floor_y == pytest.approx(-0.3)
    np.testing.assert_allclose(big.axis(0.0)[0], h.axis(0.0)[0])   # same centre line
    np.testing.assert_allclose(big.axis(0.0)[1], h.axis(0.0)[1])


def test_replan_move_detours_around_person():
    robot, env = PlanarArm(), Environment.default()
    a, g = np.radians([129.0, -79.0, -127.0]), np.radians([134.0, -137.0, 60.0])
    static = CollisionChecker(robot, env, margin=cfg.PLANNING_MARGIN)
    assert static.edge_valid(a, g)                       # direct motion fine without the person
    env.humans = [standing(1.0)]
    near = person_checker(robot, env.humans, 0.0, 0.3, None, False)
    assert not near.edge_valid(a, g)                     # ... but it passes too close to the person
    path, msg = replan_move(robot, env, a, g, None, np.random.default_rng(0), margin=0.3)
    assert path is not None, msg
    np.testing.assert_allclose(path[0], a)
    np.testing.assert_allclose(path[-1], g)
    assert near.path_valid(path) and static.path_valid(path)


def test_replan_move_refuses_when_person_blocks_goal():
    robot, env = PlanarArm(), Environment.default()
    q = np.radians(cfg.HOME_CONFIG_DEG)
    tcp = robot.tcp(q)
    env.humans = [standing(tcp[0], height=tcp[1] + 0.5)]
    path, msg = replan_move(robot, env, np.radians([129.0, -79.0, -127.0]), q, None, np.random.default_rng(0))
    assert path is None and "blocks" in msg


def test_stop_policy_waits_and_resumes():
    sim = ready_sim()
    tcp = sim.robot.tcp(sim.q)
    sim.env.humans = [standing(tcp[0], height=tcp[1] + 0.5)]     # touching the arm
    sim.set_human_policy("stop")
    sim.start_pause()
    q0 = sim.q.copy()
    for _ in range(10):
        sim.update(1 / 30)
    assert sim.guard.holding and sim.guard.stats["stops"] == 1
    np.testing.assert_allclose(sim.q, q0)                         # did not move
    sim.env.humans = [standing(-4.0)]                             # the person leaves
    for _ in range(5):
        sim.update(1 / 30)
    assert not sim.guard.holding
    assert not np.allclose(sim.q, q0)
    assert sim.human_moving_contact_time == 0.0


def test_none_policy_ignores_person():
    sim = ready_sim()
    tcp = sim.robot.tcp(sim.q)
    sim.env.humans = [standing(tcp[0], height=tcp[1] + 0.5)]
    sim.set_human_policy("none")
    sim.start_pause()
    for _ in range(10):
        sim.update(1 / 30)
    assert not sim.guard.holding
    assert sim.human_moving_contact_time > 0.0                    # moved while touching


def test_replan_policy_finishes_task_with_walking_person():
    cfg_seed = cfg.HUMAN_SEED
    try:
        cfg.HUMAN_SEED = 3
        sim = ready_sim(seed=3)
        sim.toggle_human("random")
        sim.set_human_policy("replan")
        sim.start_pause()
        t = 0.0
        while sim.state != "done" and t < 120.0:
            sim.update(1 / 30)
            t += 1 / 30
    finally:
        cfg.HUMAN_SEED = cfg_seed
    assert sim.state == "done", sim.status
    assert sim.guard.stats["replan_checks"] > 0
    assert sim.human_moving_contact_time == 0.0

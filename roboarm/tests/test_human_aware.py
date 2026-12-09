"""Reacting to the moving person (human_aware.py): stop baseline and replanning."""
import numpy as np
import pytest

import config as cfg
from collision import CollisionChecker
from environment import Environment
from human import Human, Trajectory
from human_aware import (HumanGuard, forward_extension, person_checker, replan_move, safety_gap,
                         safety_margin, safety_polygon)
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


# --------------------------------------------------------------------------- #
# Speed-dependent separation (HUMAN_MARGIN_MODE = "speed")
# --------------------------------------------------------------------------- #
def walking(x0, speed, **kw):
    """A person who walks to the right at a constant `speed` (m/s), starting at x0."""
    return Human("P", Trajectory([0.0, 100.0], [x0, x0 + 100.0 * speed]), **kw)


def under_home_gripper(speed):
    """Robot at home and a person under its gripper, about 0.43 m below it:
    farther than the fixed 0.2 m, closer than 0.2 + 1 m/s x 0.5 s = 0.7 m."""
    robot = PlanarArm()
    q = np.radians(cfg.HOME_CONFIG_DEG)
    x = robot.tcp(q)[0]
    person = walking(x, speed, height=2.0) if speed else standing(x, height=2.0)
    sa, sb, radii = robot.collision_parts(q[None], robot.finger_open)
    gap = person.clearance_to_capsules(sa[0], sb[0], radii, 0.0)
    assert 0.3 < gap < 0.6, gap                     # the scenario this test relies on
    return robot, q, person, gap


def test_default_margin_mode_is_fixed():
    """Without changing config.py, behaviour is the same as before this feature."""
    assert cfg.HUMAN_MARGIN_MODE == "fixed"
    assert safety_margin(walking(0.0, 1.4), 0.0, 0.2) == 0.2


def test_speed_margin_grows_with_speed():
    kw = dict(mode="speed", reaction_time=0.5, max_margin=10.0)
    assert safety_margin(standing(0.0), 0.0, 0.2, **kw) == pytest.approx(0.2)   # standing: base only
    assert safety_margin(walking(0.0, 1.0), 0.0, 0.2, **kw) == pytest.approx(0.7)
    assert safety_margin(walking(0.0, -1.0), 0.0, 0.2, **kw) == pytest.approx(0.7)  # direction does not matter
    assert safety_margin(walking(0.0, 1.4), 0.0, 0.2, **kw) == pytest.approx(0.9)


def test_speed_margin_is_capped_but_never_below_base():
    assert safety_margin(walking(0.0, 5.0), 0.0, 0.2, mode="speed", reaction_time=0.5,
                         max_margin=1.0) == pytest.approx(1.0)
    assert safety_margin(standing(0.0), 0.0, 1.2, mode="speed", reaction_time=0.5,
                         max_margin=1.0) == pytest.approx(1.2)


def test_unknown_margin_mode_rejected():
    with pytest.raises(ValueError):
        safety_margin(standing(0.0), 0.0, 0.2, mode="guess")


def test_person_checker_speed_mode_keeps_walking_person_further(monkeypatch):
    robot, q, person, _ = under_home_gripper(speed=1.0)
    monkeypatch.setattr(cfg, "HUMAN_REACTION_TIME", 0.5)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MAX", 1.0)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "fixed")
    assert person_checker(robot, [person], 0.0, 0.2, None, False).is_valid(q)       # 0.43 m > 0.2 m
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "speed")
    assert not person_checker(robot, [person], 0.0, 0.2, None, False).is_valid(q)   # 0.43 m < 0.7 m


def test_person_checker_speed_mode_standing_person_same_as_fixed(monkeypatch):
    robot, q, person, _ = under_home_gripper(speed=0.0)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "speed")
    assert person_checker(robot, [person], 0.0, 0.2, None, False).is_valid(q)


@pytest.mark.parametrize("mode, expect_hold", [("fixed", False), ("speed", True)])
def test_stop_policy_uses_speed_margin(monkeypatch, mode, expect_hold):
    sim = ready_sim()
    _, _, person, gap = under_home_gripper(speed=1.0)
    assert sim.human_clearance() == float("inf")                  # no person yet
    sim.env.humans = [person]
    assert sim.human_clearance() == pytest.approx(gap)            # the sim starts at home too
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", mode)
    monkeypatch.setattr(cfg, "HUMAN_REACTION_TIME", 0.5)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MAX", 1.0)
    sim.set_human_policy("stop")
    sim.start_pause()
    sim.update(1 / 30)
    assert sim.guard.holding == expect_hold


# --------------------------------------------------------------------------- #
# Directional separation (HUMAN_MARGIN_MODE = "directional")
# --------------------------------------------------------------------------- #
DIR = dict(mode="directional", reaction_time=0.5, max_margin=1.0)


def test_directional_extension_points_where_the_person_walks():
    assert forward_extension(walking(0.0, 1.0), 0.0, 0.2, **DIR) == pytest.approx(0.5)
    assert forward_extension(walking(0.0, -1.0), 0.0, 0.2, **DIR) == pytest.approx(-0.5)
    assert forward_extension(standing(0.0), 0.0, 0.2, **DIR) == 0.0
    assert forward_extension(walking(0.0, 1.0), 0.0, 0.2, mode="speed") == 0.0     # only in directional mode
    assert forward_extension(walking(0.0, 3.0), 0.0, 0.2, **DIR) == pytest.approx(0.8)   # cap: 0.2 + 0.8 = 1.0
    assert safety_margin(walking(0.0, 1.0), 0.0, 0.2, mode="directional") == 0.2       # all-around part


def test_directional_shape_grows_ahead_only(monkeypatch):
    monkeypatch.setattr(cfg, "HUMAN_REACTION_TIME", 0.5)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MAX", 1.0)
    person = walking(1.0, 1.0)                                    # walks right, at x = 1.0 at t = 0
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "fixed")
    fixed = safety_polygon(person, 0.0, 0.2)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "directional")
    swept = safety_polygon(person, 0.0, 0.2)
    assert swept[:, 0].min() == pytest.approx(fixed[:, 0].min())          # nothing extra behind
    assert swept[:, 0].max() == pytest.approx(fixed[:, 0].max() + 0.5)    # 0.5 m ahead
    assert swept[:, 1].min() == pytest.approx(fixed[:, 1].min())          # same height
    assert swept[:, 1].max() == pytest.approx(fixed[:, 1].max())


def test_directional_standing_person_same_as_fixed(monkeypatch):
    robot, q, person, gap = under_home_gripper(speed=0.0)
    sa, sb, radii = robot.collision_parts(q[None], robot.finger_open)
    for mode in ("fixed", "directional"):
        monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", mode)
        assert safety_gap(person, 0.0, 0.2, sa[0], sb[0], radii) == pytest.approx(gap - 0.2)
        np.testing.assert_allclose(safety_polygon(person, 0.0, 0.2), person.inflated(0.2).polygon(0.0))


def test_clearance_swept_matches_a_sampled_sweep():
    """The exact swept distance equals the smallest distance over many shifted bodies."""
    robot = PlanarArm()
    q = np.radians(cfg.HOME_CONFIG_DEG)
    sa, sb, radii = robot.collision_parts(q[None], robot.finger_open)
    person = standing(0.2, height=1.9)
    for dx in (0.6, -0.6, 1.2):
        exact = person.clearance_swept(sa[0], sb[0], radii, 0.0, dx)
        sampled = min(standing(0.2 + s, height=1.9).clearance_to_capsules(sa[0], sb[0], radii, 0.0)
                      for s in np.linspace(0.0, dx, 601))
        assert exact == pytest.approx(sampled, abs=1e-3)


def beside_home_gripper(x_tcp, speed):
    """A person 0.9 m to the RIGHT of the gripper at home, tall enough (2.6 m: a
    geometric test case, not a realistic person) to be level with the fingers.
    Nothing else of the robot is further right, so speed < 0 = walking towards
    the arm, speed > 0 = walking away. Gap about 0.37 m."""
    return walking(x_tcp + 0.9, speed, height=2.6)


@pytest.mark.parametrize("speed, expect_hold", [(-1.0, True), (1.0, False)])
def test_stop_policy_directional_depends_on_direction(monkeypatch, speed, expect_hold):
    """Same person, same gap: walking TOWARDS the arm stops it, walking AWAY does not."""
    sim = ready_sim()
    person = beside_home_gripper(sim.robot.tcp(sim.q)[0], speed)
    sim.env.humans = [person]
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "directional")
    monkeypatch.setattr(cfg, "HUMAN_REACTION_TIME", 0.5)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MAX", 1.0)
    assert sim.human_clearance() > 0.2                    # far enough for the fixed rule
    sim.set_human_policy("stop")
    sim.start_pause()
    sim.update(1 / 30)
    assert sim.guard.holding == expect_hold


def test_person_checker_directional_depends_on_direction(monkeypatch):
    robot = PlanarArm()
    q = np.radians(cfg.HOME_CONFIG_DEG)
    x_tcp = robot.tcp(q)[0]
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "directional")
    monkeypatch.setattr(cfg, "HUMAN_REACTION_TIME", 0.5)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MAX", 1.0)
    towards = beside_home_gripper(x_tcp, -1.0)
    away = beside_home_gripper(x_tcp, 1.0)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "fixed")
    assert person_checker(robot, [towards], 0.0, 0.2, None, False).is_valid(q)   # fixed: far enough
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "directional")
    assert not person_checker(robot, [towards], 0.0, 0.2, None, False).is_valid(q)
    assert person_checker(robot, [away], 0.0, 0.2, None, False).is_valid(q)


# --------------------------------------------------------------------------- #
# Charging the replanning compute time (REPLAN_TIME_CHARGE)
# --------------------------------------------------------------------------- #
def test_compute_charge_values():
    from human_aware import compute_charge
    assert compute_charge(0.3, 0) == 0.0
    assert compute_charge(0.3, "measured") == 0.3
    assert compute_charge(0.3, 1.5) == 1.5
    with pytest.raises(ValueError):
        compute_charge(0.3, -1)


def _run_replan(monkeypatch, charge, seed=3, timeout=150.0):
    monkeypatch.setattr(cfg, "HUMAN_SEED", seed)
    monkeypatch.setattr(cfg, "REPLAN_TIME_CHARGE", charge)
    sim = ready_sim(seed=seed)
    sim.toggle_human("random")
    sim.set_human_policy("replan")
    sim.start_pause()
    t = 0.0
    while sim.state != "done" and t < timeout:
        sim.update(1 / 30)
        t += 1 / 30
    return sim, t


def test_default_does_not_charge_compute_time(monkeypatch):
    sim, _ = _run_replan(monkeypatch, 0.0)
    assert sim.guard.stats["replans"] > 0           # the scenario this test relies on
    assert sim.guard.stats["charged_s"] == 0.0


@pytest.mark.parametrize("charge", [1.0, 0.05])
def test_charged_replans_hold_the_arm_and_stay_safe(monkeypatch, charge):
    sim, t = _run_replan(monkeypatch, charge)
    st = sim.guard.stats
    # checks come every REPLAN_PERIOD of uncharged time, at each new move and once after each
    # successful charged query; a failed query must NOT trigger an immediate re-check
    assert st["replan_checks"] <= ((t - st["charged_s"]) / cfg.REPLAN_PERIOD + len(sim.plan.steps)
                                   + st["replans_ok"] + 1)
    assert st["replans"] > 0
    # every query costs `charge` s of simulated waiting (frames of 1/30 s, so up to one frame more)
    assert st["replans"] * charge <= st["charged_s"] + 1e-9 <= st["replans"] * (charge + 1 / 30) + 1e-9
    assert st["stopped_s"] >= st["charged_s"] - 1e-9  # charged time is time the arm held still
    assert sim.human_moving_contact_time == 0.0


def test_benchmark_records_check_period_and_charge(tmp_path, monkeypatch):
    import csv as _csv
    import human_benchmark
    for name in ("REPLAN_PERIOD", "HUMAN_REACTION_TIME", "REPLAN_TIME_CHARGE", "HUMAN_MARGIN", "STOP_DISTANCE",
                 "RESUME_DISTANCE", "HUMAN_MARGIN_MODE", "PREDICTION_MODEL", "HUMAN_BEHAVIOUR",
                 "HUMAN_PATIENCE", "HUMAN_SEED"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))   # restored after the test
    out = tmp_path / "b.csv"
    human_benchmark.main(["--runs", "1", "--first-seed", "3", "--policies", "replan",
                          "--check-period", "0.2", "--compute-charge", "0.5", "--out", str(out)])
    assert cfg.REPLAN_PERIOD == cfg.HUMAN_REACTION_TIME == 0.2
    row = next(_csv.DictReader(open(out)))
    assert float(row["check_period_s"]) == 0.2 and float(row["compute_charge"]) == 0.5
    assert float(row["charged_s"]) >= 0.5 * int(row["replans"])

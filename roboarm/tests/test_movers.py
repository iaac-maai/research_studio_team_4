"""Moving obstacles that are not people (human.default_mover) and the efficiency metrics."""
import csv

import numpy as np
import pytest

import config as cfg
from human import default_mover
from simulation import Simulation


def ready_sim(seed=1):
    sim = Simulation(seed=seed)
    sim.request_plan()
    sim._worker.join()
    sim.update(0.0)
    assert sim.state == "ready", sim.status
    return sim


def test_mover_is_an_obstacle_that_never_yields():
    m = default_mover("cart")
    assert m.kind == "obstacle" and not m.yields and m.name == "Cart"
    lo, hi = cfg.MOVERS["cart"]["region"]
    xs = m.trajectory.x(np.linspace(0, 60, 500))
    assert xs.min() >= lo - 1e-9 and xs.max() <= hi + 1e-9
    assert m.inflated(0.2).kind == "obstacle"


def test_mover_random_is_repeatable_and_unknown_rejected():
    a, b = default_mover("cart", "random", seed=5), default_mover("cart", "random", seed=5)
    assert np.array_equal(a.trajectory.xs, b.trajectory.xs)
    with pytest.raises(ValueError):
        default_mover("crane")
    with pytest.raises(ValueError):
        default_mover("cart", "dance")


def test_person_and_mover_are_toggled_independently():
    sim = Simulation(seed=0)
    sim.toggle_human("walk")
    sim.toggle_mover("cart")
    assert sim.human.kind == "person" and sim.mover.kind == "obstacle" and len(sim.env.humans) == 2
    sim.toggle_human()                              # remove the person, keep the cart
    assert sim.human is None and sim.mover is not None
    sim.toggle_human("random")                      # add the person back, cart stays
    assert sim.human is not None and sim.mover is not None
    sim.toggle_mover()                              # remove the cart
    assert sim.mover is None and sim.human is not None


def test_clearance_and_contacts_are_counted_per_kind(monkeypatch):
    """The cart walks into the arm with no reaction: contact is a mover contact, not a person contact."""
    monkeypatch.setattr(cfg, "HUMAN_SEED", 2)
    sim = ready_sim(seed=2)
    sim.toggle_mover("cart", "random")
    assert sim.human_clearance("person") == float("inf")
    sim.set_human_policy("none")
    sim.start_pause()
    t = 0.0
    while sim.state != "done" and t < 60:
        sim.update(1 / 30)
        t += 1 / 30
    assert sim.human_contact_time == 0.0
    assert sim.mover_moving_contact_time > 0.0       # the scenario this test relies on (seed 2 hits)
    assert sim.mover_contact_time >= sim.mover_moving_contact_time


def test_replan_reacts_to_the_mover(monkeypatch):
    monkeypatch.setattr(cfg, "HUMAN_SEED", 2)
    sim = ready_sim(seed=2)
    sim.toggle_mover("cart", "random")
    sim.set_human_policy("replan")
    sim.start_pause()
    t = 0.0
    while sim.state != "done" and t < 90:
        sim.update(1 / 30)
        t += 1 / 30
    assert sim.state == "done", sim.status
    assert sim.guard.stats["replan_checks"] > 0 and sim.mover_moving_contact_time == 0.0


def test_arm_travel_matches_the_plan_without_moving_bodies():
    """With nothing moving the arm follows the plan exactly: detour ratio 1."""
    from human_benchmark import plan_length
    sim = ready_sim(seed=1)
    length = plan_length(sim.plan)
    sim.start_pause()
    t = 0.0
    while sim.state != "done" and t < 60:
        sim.update(1 / 30)
        t += 1 / 30
    assert sim.state == "done"
    assert sim.arm_travel_rad == pytest.approx(length, rel=0.02)
    assert sim.tcp_travel_m > 0


def test_benchmark_with_cart_and_no_person(tmp_path, monkeypatch):
    import human_benchmark
    for name in ("REPLAN_PERIOD", "HUMAN_REACTION_TIME", "REPLAN_TIME_CHARGE", "HUMAN_MARGIN", "STOP_DISTANCE",
                 "RESUME_DISTANCE", "HUMAN_MARGIN_MODE", "PREDICTION_MODEL", "HUMAN_BEHAVIOUR",
                 "HUMAN_PATIENCE", "HUMAN_SEED"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    out = tmp_path / "b.csv"
    human_benchmark.main(["--runs", "1", "--first-seed", "2", "--policies", "none,replan",
                          "--person", "none", "--mover", "cart", "--mover-pattern", "random", "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert [r["mover"] for r in rows] == ["cart", "cart"] and rows[0]["person"] == "none"
    assert rows[0]["min_gap_m"] == "inf"                       # no person
    assert float(rows[0]["mover_moving_contact_s"]) > 0         # ignoring the cart hits it
    assert float(rows[1]["mover_moving_contact_s"]) == 0        # replanning does not
    assert float(rows[0]["detour_ratio"]) == pytest.approx(1.0, abs=0.02)


def test_benchmark_rejects_nothing_moving():
    import human_benchmark
    with pytest.raises(SystemExit):
        human_benchmark.main(["--runs", "1", "--person", "none"])

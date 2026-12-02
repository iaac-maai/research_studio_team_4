"""A person who yields: stops before walking into the arm, then carries on (Human.yields)."""
import numpy as np
import pytest

import config as cfg
from human import Human, Trajectory, default_human
from human_aware import safety_margin
from simulation import Simulation

DT = 1 / 30


def towards_gripper(sim, yields, speed=1.0):
    """A person starting 1.2 m right of the gripper (arm at home) and walking left
    into it. 2.6 m tall: a geometric test case, level with the fingers, so the
    walk leads straight into the gripper."""
    x0 = sim.robot.tcp(sim.q)[0] + 1.2
    return Human("P", Trajectory([0.0, 100.0], [x0, x0 - 100.0 * speed]), height=2.6, yields=yields)


def walk(sim, seconds):
    """Advance the idle simulation (the arm does not move) and record the smallest gap."""
    gaps = []
    for _ in range(int(round(seconds / DT))):
        sim.update(DT)
        gaps.append(sim.human_clearance())
    return min(gaps)


def test_default_person_is_oblivious():
    assert cfg.HUMAN_BEHAVIOUR == "oblivious"
    assert not default_human("walk").yields
    assert default_human("walk", behaviour="yields").yields
    with pytest.raises(ValueError):
        default_human("walk", behaviour="polite")


def test_oblivious_person_walks_into_the_arm():
    sim = Simulation(seed=0)
    sim.env.humans = [towards_gripper(sim, yields=False)]
    assert walk(sim, 2.0) < 0.0                       # overlaps the gripper
    assert sim.human_contact_time > 0.0
    assert sim.human_wait_time == 0.0


def test_yielding_person_stops_before_the_arm():
    sim = Simulation(seed=0)
    person = towards_gripper(sim, yields=True)
    sim.env.humans = [person]
    min_gap = walk(sim, 2.0)
    assert sim.human_contact_time == 0.0
    # stops before the step that would take it below HUMAN_YIELD_DISTANCE:
    # at most one step (1 m/s x 1/30 s) farther than that distance
    assert cfg.HUMAN_YIELD_DISTANCE <= min_gap <= cfg.HUMAN_YIELD_DISTANCE + 1.0 * DT
    assert person.waiting and sim.human_wait_time > 0.5
    x_before = person.position(sim.env.time)[0]
    walk(sim, 0.5)
    assert person.position(sim.env.time)[0] == pytest.approx(x_before)     # stays put


def test_yielding_person_carries_on_when_the_arm_leaves():
    sim = Simulation(seed=0)
    person = towards_gripper(sim, yields=True)
    sim.env.humans = [person]
    walk(sim, 2.0)
    assert person.waiting
    x_waiting = person.position(sim.env.time)[0]
    sim.q = np.radians([150.0, -20.0, -40.0])            # arm swung away to the left
    walk(sim, 0.5)
    assert not person.waiting
    assert person.position(sim.env.time)[0] < x_waiting - 0.3   # walking left again


def test_yielding_person_walking_away_does_not_wait():
    sim = Simulation(seed=0)
    x0 = sim.robot.tcp(sim.q)[0] + 0.7
    person = Human("P", Trajectory([0.0, 100.0], [x0, x0 + 100.0]), height=2.6, yields=True)
    sim.env.humans = [person]
    walk(sim, 1.0)
    assert sim.human_wait_time == 0.0


def test_waiting_person_counts_as_standing_for_the_margins():
    sim = Simulation(seed=0)
    person = towards_gripper(sim, yields=True)
    sim.env.humans = [person]
    walk(sim, 2.0)
    assert person.waiting
    assert person.speed(sim.env.time) == 0.0
    assert safety_margin(person, sim.env.time, 0.2, mode="speed", reaction_time=0.5, max_margin=1.0) == 0.2
    big = person.inflated(0.2)                            # safety shapes follow the waiting person
    assert big.delay == person.delay and big.waiting
    np.testing.assert_allclose(big.position(sim.env.time)[0], person.position(sim.env.time)[0])


# --------------------------------------------------------------------------- patience
def test_without_patience_the_person_waits_forever(monkeypatch):
    monkeypatch.setattr(cfg, "HUMAN_PATIENCE", None)
    sim = Simulation(seed=0)
    person = towards_gripper(sim, yields=True)
    sim.env.humans = [person]
    walk(sim, 6.0)
    assert person.waiting and sim.human_backoffs == 0


def test_impatient_person_backs_off_then_tries_again(monkeypatch):
    monkeypatch.setattr(cfg, "HUMAN_PATIENCE", 1.0)
    monkeypatch.setattr(cfg, "HUMAN_BACK_OFF", 1.0)
    sim = Simulation(seed=0)
    person = towards_gripper(sim, yields=True)          # walks LEFT into the gripper at 1 m/s
    sim.env.humans = [person]
    walk(sim, 0.9)                                       # reaches the yield distance and starts waiting
    walk(sim, 1.0)                                       # waits 1 s -> patience runs out
    assert sim.human_backoffs == 1 and person.backing > 0
    x_start_backing = person.position(sim.env.time)[0]
    assert person.velocity(sim.env.time)[0] > 0          # now walking back to the right
    walk(sim, 0.5)
    assert person.position(sim.env.time)[0] > x_start_backing + 0.3
    walk(sim, 2.5)                                       # back off ends, walks left again, waits again
    assert sim.human_backoffs >= 2
    assert sim.human_contact_time == 0.0                 # never touched the arm

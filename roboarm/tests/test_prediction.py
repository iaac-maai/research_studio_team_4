"""Predicting the person's motion (prediction.py): only past observations, sensible uncertainty."""
import numpy as np
import pytest

import config as cfg
import prediction as P
from geometry import point_in_convex_polygon
from human import Human, Trajectory


def walker(x0=0.5, speed=0.8):
    """A person walking at constant speed (m/s) to the right, starting at x0."""
    return Human("P", Trajectory([0.0, 100.0], [x0, x0 + 100.0 * speed]))


class NoFuture(Human):
    """A person that fails the test if anyone asks where they are after `now`."""
    now = 0.0

    def position(self, t):
        assert t <= self.now + 1e-9, f"asked for the future: t={t} > now={self.now}"
        return super().position(t)


def no_future_walker(now):
    h = NoFuture("P", Trajectory([0.0, 100.0], [0.5, 80.5]))
    h.now = now
    return h


# --------------------------------------------------------------------------- the sensor
def test_sensor_never_looks_at_the_future():
    h = no_future_walker(now=3.0)
    sensor = P.Sensor(rng=np.random.default_rng(0))
    times, xs = sensor.observe(h, 3.0)
    assert times[-1] <= 3.0 and len(times) == int(3.0 * cfg.PREDICTION_SENSOR_RATE) + 1
    h.now = 3.25                                           # later call only adds the new samples
    times, _ = sensor.observe(h, 3.25)
    assert len(times) == int(3.25 * cfg.PREDICTION_SENSOR_RATE) + 1


def test_predict_occupancy_never_looks_at_the_future():
    h = no_future_walker(now=5.0)
    for model in P.MODELS:
        occ = P.predict_occupancy(h, 5.0, 2.0, 0.5, model=model)   # raises if the future is queried
        assert [t for t, _ in occ] == pytest.approx([5.5, 6.0, 6.5, 7.0])


def test_sensor_noise_level():
    sensor = P.Sensor(rate=10.0, noise=0.03, rng=np.random.default_rng(1))
    times, xs = sensor.observe(walker(speed=0.0), 100.0)
    assert np.std(xs - 0.5) == pytest.approx(0.03, rel=0.15)


# --------------------------------------------------------------------------- the models
def test_constant_velocity_exact_without_noise():
    h = walker(speed=0.8)
    times, xs = P.Sensor(noise=0.0).observe(h, 4.0)
    pr = P.predict(times, xs, 4.0, 2.0, 0.25, "constant_velocity")
    truth = [h.position(t)[0] for t in pr.times]
    np.testing.assert_allclose(pr.mean, truth, atol=1e-9)


def test_kalman_follows_a_steady_walker_through_noise():
    h = walker(speed=0.8)
    times, xs = P.Sensor(rng=np.random.default_rng(2)).observe(h, 6.0)
    pr = P.predict(times, xs, 6.0, 1.0, 0.5, "kalman")
    truth = np.array([h.position(t)[0] for t in pr.times])
    assert np.max(np.abs(pr.mean - truth)) < 0.1


def test_snapshot_stays_put():
    times, xs = P.Sensor(noise=0.0).observe(walker(speed=0.8), 2.0)
    pr = P.predict(times, xs, 2.0, 1.0, 0.5, "snapshot")
    assert np.all(pr.mean == xs[-1])


@pytest.mark.parametrize("model", ["constant_velocity", "slowing", "kalman"])
def test_uncertainty_grows_with_horizon(model):
    times, xs = P.Sensor(rng=np.random.default_rng(3)).observe(walker(), 5.0)
    pr = P.predict(times, xs, 5.0, 2.0, 0.25, model)
    assert np.all(np.diff(pr.sigma) > 0)


def braking_ball(x0=0.5, v0=1.2, a=0.5, dt=0.01):
    """Pushed at v0 m/s, slowing down at a m/s^2 until it stops at x0 + v0^2 / (2a), then resting."""
    stop = v0 / a
    ts = np.arange(0.0, stop + 1e-9, dt)
    xs = x0 + v0 * ts - 0.5 * a * ts ** 2
    return Human("B", Trajectory(np.append(ts, 100.0), np.append(xs, xs[-1]))), x0 + v0 ** 2 / (2 * a)


def test_slowing_finds_where_a_braking_ball_stops():
    ball, stop_x = braking_ball()                            # stops at 1.94 m after 2.4 s
    times, xs = P.Sensor(noise=0.0).observe(ball, 1.0)
    pr = P.predict(times, xs, 1.0, 2.0, 0.25, "slowing")
    truth = np.array([ball.position(t)[0] for t in pr.times])
    np.testing.assert_allclose(pr.mean, truth, atol=0.01)
    assert pr.mean[-1] == pytest.approx(stop_x, abs=0.01)    # it stops; it does not roll back
    assert np.all(np.diff(pr.mean) >= -1e-9)


def test_slowing_beats_constant_velocity_on_a_braking_ball():
    ball, _ = braking_ball()
    times, xs = P.Sensor(rng=np.random.default_rng(6)).observe(ball, 1.5)
    err = {}
    for model in ("slowing", "constant_velocity"):
        pr = P.predict(times, xs, 1.5, 1.0, 1.0, model)
        err[model] = abs(pr.mean[-1] - ball.position(2.5)[0])
    assert err["slowing"] < err["constant_velocity"]


def test_slowing_follows_a_steady_walker():
    h = walker(speed=0.8)
    times, xs = P.Sensor(noise=0.0).observe(h, 4.0)
    pr = P.predict(times, xs, 4.0, 1.0, 0.25, "slowing")
    np.testing.assert_allclose(pr.mean, [h.position(t)[0] for t in pr.times], atol=1e-6)


def test_bad_arguments():
    with pytest.raises(ValueError):
        P.predict([0.0], [0.0], 1.0, 1.0, 0.5, model="crystal_ball")
    with pytest.raises(ValueError):
        P.predict([2.0], [0.0], 1.0, 1.0, 0.5)              # no observation before t
    with pytest.raises(ValueError):
        P.predict([0.0], [0.0], 1.0, 0.1, 0.5)              # horizon shorter than dt


# --------------------------------------------------------------------------- occupancy
def test_occupancy_contains_the_true_body_for_a_steady_walker():
    h = walker(speed=0.8)
    for model in ("constant_velocity", "kalman"):
        occ = P.predict_occupancy(h, 5.0, 2.0, 0.5, model=model, sensor=P.Sensor(rng=np.random.default_rng(4)))
        for t, poly in occ:
            a, b = h.axis(t)                                  # the true body's centre line
            for p in (a, b, (a + b) / 2):
                assert point_in_convex_polygon(p, poly), (model, t)


def test_occupancy_is_wider_further_ahead():
    occ = P.predict_occupancy(walker(), 5.0, 2.0, 0.5, model="kalman")
    widths = [np.ptp(poly[:, 0]) for _, poly in occ]
    assert all(w2 > w1 for w1, w2 in zip(widths, widths[1:]))
    assert widths[0] >= 2 * cfg.HUMAN_RADIUS                  # never thinner than the body


# --------------------------------------------------------------------------- the "predicted" margin mode
def test_sensor_history_only_samples_recent_past():
    sensor = P.Sensor(history=2.0)
    times, _ = sensor.observe(walker(), 10.0)
    assert times[0] == pytest.approx(8.0) and times[-1] == pytest.approx(10.0)
    times, _ = sensor.observe(walker(), 10.5)              # later calls continue from there
    assert times[-1] == pytest.approx(10.5) and len(times) == 26


def test_predicted_interval_uses_only_the_past_and_covers_a_steady_walker():
    h = no_future_walker(now=6.0)
    lo, hi = P.predicted_interval(h, 6.0, horizon=0.5)      # raises if the future is queried
    truth = walker(speed=0.8)
    for t in (6.0, 6.25, 6.5):
        assert lo <= truth.position(t)[0] <= hi
    assert P.predicted_interval(h, 6.0, horizon=0.5) == (lo, hi)   # repeatable


def test_predicted_mode_keeps_the_future_body_clear(monkeypatch):
    from human_aware import MARGIN_MODES, safety_polygon
    assert "predicted" in MARGIN_MODES
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "predicted")
    h = walker(speed=0.8)
    poly = safety_polygon(h, 6.0, 0.2)
    for t in (6.0, 6.5):                                     # now and one reaction time later
        a, b = h.axis(t)
        assert point_in_convex_polygon((a + b) / 2, poly)
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "fixed")
    assert np.ptp(poly[:, 0]) > np.ptp(safety_polygon(h, 6.0, 0.2)[:, 0])   # wider than the fixed margin


@pytest.mark.parametrize("model", ["kalman", "reachable"])
def test_stop_policy_reacts_to_an_approaching_person_in_predicted_mode(monkeypatch, model):
    from simulation import Simulation
    monkeypatch.setattr(cfg, "HUMAN_MARGIN_MODE", "predicted")
    monkeypatch.setattr(cfg, "PREDICTION_MODEL", model)
    sim = Simulation(seed=0)
    sim.request_plan(); sim._worker.join(); sim.update(0.0)
    x_tcp = sim.robot.tcp(sim.q)[0]
    # 2.6 m tall (level with the fingers), 0.9 m right of the gripper, walking towards it at 1 m/s
    sim.env.humans = [Human("P", Trajectory([0.0, 100.0], [x_tcp + 3.9, x_tcp - 96.1]), height=2.6)]
    sim.env.time = 3.0                                        # the person has been seen for 3 s
    assert sim.human_clearance() > 0.2                        # far enough for the fixed rule
    sim.set_human_policy("stop")
    sim.start_pause()
    sim.update(1 / 30)
    assert sim.guard.holding

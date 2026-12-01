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


@pytest.mark.parametrize("model", ["constant_velocity", "kalman"])
def test_uncertainty_grows_with_horizon(model):
    times, xs = P.Sensor(rng=np.random.default_rng(3)).observe(walker(), 5.0)
    pr = P.predict(times, xs, 5.0, 2.0, 0.25, model)
    assert np.all(np.diff(pr.sigma) > 0)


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

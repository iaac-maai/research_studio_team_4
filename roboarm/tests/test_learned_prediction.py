"""Learned prediction model (learned_prediction.py): learns from examples, never sees the future."""
import numpy as np
import pytest

import learned_prediction as L
import prediction as P
from human import Human, Trajectory


def walker(x0=0.5, speed=0.8):
    return Human("P", Trajectory([0.0, 100.0], [x0, x0 + 100.0 * speed]))


class NoFuture(Human):
    """Fails the test if anyone asks where it is after `now`."""
    now = 0.0

    def position(self, t):
        assert t <= self.now + 1e-9, f"asked for the future: t={t} > now={self.now}"
        return super().position(t)


def test_learns_constant_speed_from_examples():
    """Shown walkers at a few speeds (exact readings), it predicts a NEW speed correctly."""
    Xs, Ys = [], []
    for speed in (-0.9, -0.4, 0.3, 0.7, 1.1):
        X, Y, _ = L.examples(walker(speed=speed), P.Sensor(noise=0.0), (0.5, 1.0), 2.0, 20.0, 0.5)
        Xs.append(X)
        Ys.append(Y)
    model = L.fit(np.vstack(Xs), np.vstack(Ys), (0.5, 1.0), ridge=1e-8)
    h = walker(speed=0.5)
    times, xs = P.Sensor(noise=0.0).observe(h, 10.0)
    for horizon in (0.5, 1.0):
        pr = L.predict(model, times, xs, 10.0, horizon)
        assert pr.mean[0] == pytest.approx(h.position(10.0 + horizon)[0], abs=1e-3)


def test_predicting_never_reads_the_future():
    X, Y, _ = L.examples(walker(), P.Sensor(noise=0.0), (1.0,), 2.0, 10.0, 0.5)
    model = L.fit(X, Y, (1.0,))
    h = NoFuture("P", Trajectory([0.0, 100.0], [0.5, 80.5]))
    h.now = 5.0
    times, xs = P.Sensor(rng=np.random.default_rng(0)).observe(h, 5.0)   # raises if the future is read
    L.predict(model, times, xs, 5.0, 1.0)


def test_only_trained_horizons_and_enough_readings():
    X, Y, _ = L.examples(walker(), P.Sensor(noise=0.0), (1.0,), 2.0, 10.0, 0.5)
    model = L.fit(X, Y, (1.0,))
    times, xs = P.Sensor(noise=0.0).observe(walker(), 5.0)
    with pytest.raises(ValueError):
        L.predict(model, times, xs, 5.0, 2.0)                # not trained for 2 s
    with pytest.raises(ValueError):
        L.predict(model, times[:3], xs[:3], 5.0, 1.0)        # fewer readings than the window


def test_practice_and_exam_seeds_do_not_overlap():
    assert not set(L.TRAIN_SEEDS) & set(L.TEST_SEEDS)


def test_model_has_a_sensible_uncertainty():
    X, Y = L.dataset(["random"], range(101, 106), (0.5, 2.0))
    model = L.fit(X, Y, (0.5, 2.0))
    s05, s2 = model["horizons"]["0.5"]["sigma"], model["horizons"]["2"]["sigma"]
    assert 0 < s05 < s2                                      # less sure further ahead

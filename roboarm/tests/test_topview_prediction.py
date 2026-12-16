"""Top-view worker demo (topview_prediction.py): walks turn the right way, the model learns, no future."""
import numpy as np
import pytest

import topview_prediction as T


def _turn(walk):
    """Signed turn from start to end direction (positive = left / counter-clockwise)."""
    p = walk.points
    a, b = p[5] - p[0], p[-1] - p[-6]
    return np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)


def test_walk_kinds_turn_the_right_way():
    assert abs(_turn(T.make_walk("straight", 3))) < 1e-6
    assert _turn(T.make_walk("right", 3)) < -np.radians(60)
    assert _turn(T.make_walk("left", 3)) > np.radians(60)


def test_walk_speed_and_stop():
    w = T.make_walk("right", 5)
    d = np.linalg.norm(w.position(1.1) - w.position(1.0))
    assert d == pytest.approx(0.1 * w.speed, rel=0.05)              # walks at its speed
    assert np.allclose(w.position(w.duration + 5), w.points[-1])    # then stands at the end


def test_sensor_only_gives_the_past():
    w = T.make_walk("straight", 1)
    times, xy = T.Sensor2D(w, 1).readings(2.0)
    assert times[-1] <= 2.0 and len(times) == len(xy)


def test_model_learns_straight_walking_exactly_without_noise():
    Xs, Ys = [], []
    for seed in range(20):
        w = T.make_walk("straight", 500 + seed)
        X, Y = T.examples(w, T.Sensor2D(w, seed, noise=0.0), (1.0,), stop_margin=1.0)   # no stopping
        Xs.append(X)
        Ys.append(Y)
    model = T.fit(np.vstack(Xs), np.vstack(Ys), (1.0,), ridge=1e-9)
    w = T.make_walk("straight", 999)
    _, xy = T.Sensor2D(w, 0, noise=0.0).readings(3.0)
    assert np.linalg.norm(T.predict(model, xy)[0] - w.position(4.0)) < 0.02


def test_practice_and_exam_walks_do_not_overlap():
    assert not set(T.TRAIN_SEEDS) & set(T.TEST_SEEDS)

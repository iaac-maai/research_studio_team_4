"""
prediction.py - predict where the moving person will be in the next seconds.

The rule: a real robot only knows what its sensor has seen. So every predictor
here uses ONLY past, noisy observations of the person's position (from
`Sensor`), never the simulated person's future trajectory, even though
human.py knows it.

Models (each returns a mean position and an uncertainty for future instants):
  snapshot             the person stays where they were last seen (what the
                       reactions in human_aware.py assume today)
  constant_velocity    straight line fitted to the last PREDICTION_WINDOW s of
                       observations, continued into the future
  slowing              curve x + v*T + a*T^2/2 fitted to the last PREDICTION_ACCEL_WINDOW s
                       (the tennis formula): also estimates braking, and a braking
                       object STOPS at zero speed instead of rolling back
  kalman               Kalman filter with a constant-velocity model: filters
                       the sensor noise and propagates its own uncertainty
  reachable            no guess about direction: anywhere the person can reach
                       at their top speed (PREDICTION_MAX_SPEED) from the last
                       observation. Safe by construction if they never walk
                       faster; the reference, as in speed and separation monitoring

Uncertainty: sigma (m) grows with the horizon. The predicted OCCUPANCY at a
future instant is the person's body swept over [mean - k*sigma, mean + k*sigma]
along the floor (k = PREDICTION_SIGMAS), as a convex polygon like every other
obstacle.

Agreed interface (team rules):
    predict_occupancy(human, t, horizon, dt) -> [(time, convex CCW polygon), ...]

All numbers in config.py under "Prediction" are ASSUMPTIONS (sensor rate and
noise, the person's acceleration) until checked with a real sensor.
"""
from dataclasses import dataclass

import numpy as np

import config as cfg
from geometry import convex_hull

MODELS = ("snapshot", "constant_velocity", "slowing", "kalman", "reachable")


# --------------------------------------------------------------------------- #
# Sensor: past positions only
# --------------------------------------------------------------------------- #
class Sensor:
    """A simulated position sensor: samples the person's x position at `rate` Hz
    with Gaussian noise of `noise` m. It never looks past the time it is asked about."""

    def __init__(self, rate=None, noise=None, rng=None, history=None):
        """history: on the first observe(), only sample the last `history` seconds
        (None = from time 0)."""
        self.history = history
        self.rate = float(cfg.PREDICTION_SENSOR_RATE if rate is None else rate)
        self.noise = float(cfg.PREDICTION_SENSOR_NOISE if noise is None else noise)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.times, self.xs = [], []

    def observe(self, human, t):
        """Record every sample due up to time t (inclusive). Returns (times, xs) seen so far."""
        if not self.times and self.history is not None:
            self._next = max(0, int(np.ceil((t - self.history) * self.rate - 1e-9)))
        k = getattr(self, "_next", 0) if not self.times else int(round(self.times[-1] * self.rate)) + 1
        while k / self.rate <= t + 1e-9:
            ts = k / self.rate
            self.times.append(ts)
            self.xs.append(float(human.position(ts)[0]) + self.rng.normal(0.0, self.noise))
            k += 1
        return np.array(self.times), np.array(self.xs)


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    times: np.ndarray    # (H,) future instants (s)
    mean: np.ndarray     # (H,) predicted x of the body centre (m)
    sigma: np.ndarray    # (H,) one-standard-deviation uncertainty of that x (m)


def _future_times(t, horizon, dt):
    n = int(round(horizon / dt))
    if n < 1:
        raise ValueError("horizon must be at least one dt")
    return t + dt * np.arange(1, n + 1)


def _slowing_position(x_t, v, a, tau):
    """Position tau s after now for speed v and acceleration a, like a rolling ball:
    when it is braking (a against v) it STOPS once its speed reaches zero instead of
    rolling back; when speeding up, its speed is capped at PREDICTION_MAX_SPEED."""
    if abs(a) < 1e-12:
        return x_t + v * tau
    if v * a < 0:                                            # braking
        te = min(tau, -v / a)                                # time until it stops
        return x_t + v * te + 0.5 * a * te ** 2
    vmax = max(cfg.PREDICTION_MAX_SPEED, abs(v))             # speeding up (or starting from rest)
    te = min(tau, (vmax - abs(v)) / abs(a))                  # time until top speed
    v_end = v + a * te
    return x_t + v * te + 0.5 * a * te ** 2 + v_end * (tau - te)


def predict(times, xs, t, horizon, dt, model="kalman"):
    """Predict the person's x over (t, t + horizon] every dt seconds from past
    observations (times <= t, xs). Returns a Prediction."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; use one of {MODELS}")
    times, xs = np.asarray(times, float), np.asarray(xs, float)
    keep = times <= t + 1e-9
    times, xs = times[keep], xs[keep]
    if len(times) == 0:
        raise ValueError("no observation before t")
    future = _future_times(t, horizon, dt)
    tau = future - t
    noise = cfg.PREDICTION_SENSOR_NOISE
    accel = cfg.PREDICTION_MAX_ACCEL

    if model == "reachable":
        # half-width k * sigma = top speed x time + k * sensor noise
        k = cfg.PREDICTION_SIGMAS
        mean = np.full_like(tau, xs[-1])
        sigma = cfg.PREDICTION_MAX_SPEED * tau / k + noise
        return Prediction(future, mean, sigma)

    if model == "snapshot" or len(times) < 2:
        mean = np.full_like(tau, xs[-1])
        sigma = np.full_like(tau, noise)
        return Prediction(future, mean, sigma)

    if model == "constant_velocity":
        w = times >= t - cfg.PREDICTION_WINDOW - 1e-9
        tw, xw = times[w], xs[w]
        if len(tw) < 2:
            tw, xw = times[-2:], xs[-2:]
        # least-squares line x = x_t + v * (time - t)
        A = np.column_stack([np.ones_like(tw), tw - t])
        (x_t, v), *_ = np.linalg.lstsq(A, xw, rcond=None)
        cov = noise ** 2 * np.linalg.inv(A.T @ A)          # parameter uncertainty from the sensor noise
        sigma_fit = np.sqrt(cov[0, 0] + 2 * cov[0, 1] * tau + cov[1, 1] * tau ** 2)
        mean = x_t + v * tau
        sigma = sigma_fit + 0.5 * accel * tau ** 2           # the person may change speed
        return Prediction(future, mean, sigma)

    if model == "slowing":
        w = times >= t - cfg.PREDICTION_ACCEL_WINDOW - 1e-9
        tw, xw = times[w], xs[w]
        if len(tw) < 3:
            tw, xw = times[-3:], xs[-3:]
        if len(tw) < 3:                                      # too few points for a curve: fall back to a line
            return predict(times, xs, t, horizon, dt, "constant_velocity")
        # least-squares curve x = x_t + v * s + a * s^2 / 2, with s = time - t (the tennis formula)
        s = tw - t
        A = np.column_stack([np.ones_like(s), s, 0.5 * s ** 2])
        (x_t, v, a), *_ = np.linalg.lstsq(A, xw, rcond=None)
        mean = np.array([_slowing_position(x_t, v, a, h) for h in tau])
        J = np.column_stack([np.ones_like(tau), tau, 0.5 * tau ** 2])
        cov = noise ** 2 * np.linalg.inv(A.T @ A)          # parameter uncertainty from the sensor noise
        sigma_fit = np.sqrt(np.einsum("ij,jk,ik->i", J, cov, J))
        sigma = sigma_fit + 0.5 * accel * tau ** 2           # it may be pushed again or change its braking
        return Prediction(future, mean, sigma)

    # Kalman filter, state (x, v), white-acceleration model, over the last few seconds
    w = times >= t - cfg.PREDICTION_KALMAN_HISTORY - 1e-9
    tw, xw = times[w], xs[w]
    q, r = accel ** 2, noise ** 2
    state = np.array([xw[0], 0.0])
    P = np.diag([r, 1.5 ** 2])                               # walking speed unknown at first (up to ~1.5 m/s)
    H = np.array([[1.0, 0.0]])

    def propagate(state, P, h):
        F = np.array([[1.0, h], [0.0, 1.0]])
        Q = q * np.array([[h ** 4 / 4, h ** 3 / 2], [h ** 3 / 2, h ** 2]])
        return F @ state, F @ P @ F.T + Q

    last = tw[0]
    for ts, z in zip(tw[1:], xw[1:]):
        state, P = propagate(state, P, ts - last)
        S = H @ P @ H.T + r
        K = P @ H.T / S
        state = state + (K * (z - H @ state)).ravel()
        P = (np.eye(2) - K @ H) @ P
        last = ts
    state, P = propagate(state, P, t - last)                 # bring it to time t
    mean, sigma = [], []
    for h in tau:
        s, Ph = propagate(state, P, h)
        mean.append(s[0])
        sigma.append(np.sqrt(Ph[0, 0]))
    return Prediction(future, np.array(mean), np.array(sigma))


# --------------------------------------------------------------------------- #
# Occupancy polygons
# --------------------------------------------------------------------------- #
def body_polygon_between(human, x0, x1):
    """Convex polygon of `human`'s body swept along the floor from x0 to x1."""
    base = human.polygon(0.0) - np.array([float(human.position(0.0)[0]), 0.0])   # body centred at x = 0
    return convex_hull(np.vstack([base + np.array([x0, 0.0]), base + np.array([x1, 0.0])]))


def occupancy(human, prediction, k=None):
    """[(time, polygon)]: the body swept over mean +- k * sigma at each predicted instant."""
    k = cfg.PREDICTION_SIGMAS if k is None else k
    return [(float(ti), body_polygon_between(human, m - k * s, m + k * s))
            for ti, m, s in zip(prediction.times, prediction.mean, prediction.sigma)]


def predict_occupancy(human, t, horizon, dt, model="kalman", sensor=None):
    """The agreed interface: where the person may be over (t, t + horizon], every dt s.

    Observations come from `sensor` (a Sensor; a new one with fixed seed if None),
    which only samples the person at times <= t.
    Returns a list of (time, convex CCW polygon).
    """
    sensor = sensor if sensor is not None else Sensor()
    times, xs = sensor.observe(human, t)
    return occupancy(human, predict(times, xs, t, horizon, dt, model))


def predicted_interval(human, t, horizon=None, model=None):
    """(lo, hi): the range of x the person's body centre may cover from now until
    t + horizon, from past noisy observations only (used by human_aware's
    "predicted" margin mode). The sensor noise is seeded by t, so the same call
    always gives the same answer."""
    horizon = cfg.HUMAN_REACTION_TIME if horizon is None else horizon
    model = cfg.PREDICTION_MODEL if model is None else model
    sensor = Sensor(rng=np.random.default_rng(int(round(t * 1000)) % 2 ** 32),
                    history=cfg.PREDICTION_KALMAN_HISTORY)
    times, xs = sensor.observe(human, t)
    pr = predict(times, xs, t, horizon, min(0.1, horizon), model)
    k = cfg.PREDICTION_SIGMAS
    lo = min(xs[-1], float(np.min(pr.mean - k * pr.sigma)))
    hi = max(xs[-1], float(np.max(pr.mean + k * pr.sigma)))
    return lo, hi

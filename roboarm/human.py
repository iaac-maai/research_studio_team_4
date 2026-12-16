"""
human.py - a person who walks through the robot's workspace (a MOVING obstacle).

Why this exists
---------------
Every other obstacle in this simulator is static: RRT-Connect plans once and the
arm follows that path. A worker on a construction site moves, and not always in
a predictable way, so a path that was collision-free a second ago may not be
now. This module only MODELS the person (shape + motion over time). It does not
make the planner react to the person; replanning, speed-dependent safety margins
and metrics are separate, later steps that build on the functions here.

Model
-----
* Body: in this side view the person is a vertical "capsule" (a rounded
  rectangle) standing on the floor: `height` tall and 2 * `radius` wide. For the
  collision checker it is approximated by a CONVEX polygon, the same kind of
  shape as every other obstacle, so collision.py needs no changes.
* Motion: a `Trajectory` is a list of timed waypoints (t, x). Between two
  waypoints the person walks in a straight line at constant speed; two equal
  consecutive x values mean the person stands still (a pause). After the last
  waypoint the trajectory repeats from the start (it is generated as a closed
  loop), so the person can be simulated for any length of time.
* The person walks only along x (the floor). The person is assumed to be IN the
  arm's plane, so the body can overlap the drawing of a table or pillar: in a
  real site the person would be beside it. Only person-robot contact matters.

Everything is deterministic for a given random generator, so experiments
(and the later comparison of planners) can be repeated with a seed.
"""
from dataclasses import dataclass, field

import numpy as np

import config as cfg


@dataclass
class Trajectory:
    """Piecewise-linear x(t), repeated with period `times[-1]`."""
    times: np.ndarray      # (N,) strictly increasing, times[0] == 0 (s)
    xs: np.ndarray         # (N,) positions along the floor (m); xs[-1] == xs[0] for a smooth loop

    def __post_init__(self):
        self.times = np.asarray(self.times, float)
        self.xs = np.asarray(self.xs, float)
        if self.times.ndim != 1 or self.times.shape != self.xs.shape or len(self.times) < 2:
            raise ValueError("times and xs must be 1D arrays of the same length (>= 2)")
        if self.times[0] != 0.0 or np.any(np.diff(self.times) <= 0):
            raise ValueError("times must start at 0 and be strictly increasing")

    @property
    def period(self):
        return float(self.times[-1])

    def _local(self, t):
        return np.mod(np.asarray(t, float), self.period)

    def x(self, t):
        """Position(s) along the floor at time(s) t."""
        return np.interp(self._local(t), self.times, self.xs)

    def vx(self, t):
        """Horizontal velocity (m/s) at time(s) t (the slope of the segment t is on)."""
        tl = self._local(t)
        i = np.clip(np.searchsorted(self.times, tl, side="right") - 1, 0, len(self.times) - 2)
        return (self.xs[i + 1] - self.xs[i]) / (self.times[i + 1] - self.times[i])


# --------------------------------------------------------------------------- #
# trajectory generators
# --------------------------------------------------------------------------- #
def back_and_forth(x_min, x_max, speed=cfg.HUMAN_WALK_SPEED, pause=cfg.HUMAN_PAUSE):
    """Regular patrol: walk x_min -> x_max, wait `pause` s, walk back, wait, repeat."""
    if x_max <= x_min or speed <= 0:
        raise ValueError("need x_max > x_min and speed > 0")
    walk = (x_max - x_min) / speed
    times, xs = [0.0], [x_min]
    for target in (x_max, x_min):
        times.append(times[-1] + walk)
        xs.append(target)
        if pause > 0:
            times.append(times[-1] + pause)
            xs.append(target)
    return Trajectory(times, xs)


def random_walk(rng, x_min, x_max, n_legs=cfg.HUMAN_RANDOM_LEGS,
                speed_range=cfg.HUMAN_SPEED_RANGE, pause_range=cfg.HUMAN_PAUSE_RANGE,
                min_leg=0.3, start=None):
    """Irregular motion, like a worker on site: walk to a random spot at a random
    speed, sometimes stop for a random time, change direction, ...

    The last leg returns to the start so the trajectory can repeat smoothly.
    """
    if x_max - x_min < 2 * min_leg:
        raise ValueError("walking region is too small")
    x = float(rng.uniform(x_min, x_max)) if start is None else float(start)
    times, xs = [0.0], [x]

    def leg(target):
        dist = abs(target - xs[-1])
        if dist > 1e-9:
            times.append(times[-1] + dist / rng.uniform(*speed_range))
            xs.append(target)
        if rng.random() < 0.5:                      # stop here for a moment
            times.append(times[-1] + rng.uniform(*pause_range))
            xs.append(target)

    for _ in range(n_legs):
        for _ in range(20):                         # avoid tiny, invisible steps
            target = float(rng.uniform(x_min, x_max))
            if abs(target - xs[-1]) >= min_leg:
                break
        leg(target)
    leg(xs[0])
    if len(times) < 2:                              # degenerate: never moved
        times.append(1.0)
        xs.append(xs[0])
    return Trajectory(times, xs)


def rolling(rng, x_min, x_max, n_rolls=cfg.HUMAN_RANDOM_LEGS, decel_range=cfg.ROLL_DECEL_RANGE,
            pause_range=cfg.HUMAN_PAUSE_RANGE, min_leg=0.3, sample_dt=0.05, start=None):
    """Like a ball that is pushed and then slows down: each roll starts fast and
    loses speed at a constant deceleration `a` (random in decel_range) until it
    stops at a random spot; then a random pause and the next push.

    Each roll is chosen by where it stops (distance d) and how fast it slows (a),
    so the push speed is v0 = sqrt(2 a d) and it lasts v0 / a seconds. The smooth
    curve x(t) = x0 + direction * (v0 t - a t^2 / 2) is stored as short straight
    pieces every `sample_dt` s. The last roll returns to the start (closed loop).
    """
    if x_max - x_min < 2 * min_leg:
        raise ValueError("rolling region is too small")
    if decel_range[0] <= 0 or decel_range[1] < decel_range[0]:
        raise ValueError("decel_range must be positive (low, high)")
    x = float(rng.uniform(x_min, x_max)) if start is None else float(start)
    times, xs = [0.0], [x]

    def roll(target):
        d = abs(target - xs[-1])
        if d > 1e-9:
            a = float(rng.uniform(*decel_range))
            v0 = float(np.sqrt(2 * a * d))
            duration = v0 / a
            x0, direction, t0 = xs[-1], np.sign(target - xs[-1]), times[-1]
            n = max(2, int(np.ceil(duration / sample_dt)))
            for tau in np.linspace(0.0, duration, n + 1)[1:]:
                times.append(t0 + float(tau))
                xs.append(x0 + direction * (v0 * tau - 0.5 * a * tau ** 2))
            xs[-1] = target                         # exact stop point (no rounding drift)
        times.append(times[-1] + float(rng.uniform(*pause_range)))   # rest before the next push
        xs.append(target)

    for _ in range(n_rolls):
        for _ in range(20):                         # avoid tiny, invisible rolls
            target = float(rng.uniform(x_min, x_max))
            if abs(target - xs[-1]) >= min_leg:
                break
        roll(target)
    roll(xs[0])
    return Trajectory(times, xs)


# --------------------------------------------------------------------------- #
# the person
# --------------------------------------------------------------------------- #
@dataclass
class Human:
    name: str
    trajectory: Trajectory
    height: float = cfg.HUMAN_HEIGHT
    radius: float = cfg.HUMAN_RADIUS
    floor_y: float = 0.0
    arc_points: int = 6                 # polygon vertices per rounded end
    # Behaviour towards the robot (see Simulation._advance_time):
    #   yields = False  "oblivious": follows the trajectory whatever the robot does
    #   yields = True   "polite": does not step closer than HUMAN_YIELD_DISTANCE
    #                   to the robot; waits on the spot and then carries on
    yields: bool = False
    # Seconds the person has waited so far. The body is where the trajectory
    # puts it at time (t - delay): waiting pauses the trajectory, it does not
    # change its shape. `waiting` is True during a frame spent waiting.
    delay: float = 0.0
    waiting: bool = False
    # Patience (Simulation._advance_time, HUMAN_PATIENCE): seconds waited in a row,
    # and seconds left to back off. While backing off, the trajectory plays in
    # reverse (delay grows twice as fast as time), so the person retraces their route.
    waited: float = 0.0
    backing: float = 0.0
    # "person" or "obstacle" (a moving cart or machine, see default_mover): obstacles never
    # yield and their contacts are reported apart from contacts with people.
    kind: str = "person"
    _template: np.ndarray = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.height <= 2 * self.radius:
            raise ValueError("height must be larger than the body width")
        # Capsule centred on x = 0, standing on the floor. The polygon's vertices
        # lie ON the true capsule and the shape is convex, so it is slightly
        # smaller than the capsule (at most radius * (1 - cos(pi / (2 * arcs)))).
        r = self.radius
        bottom, top = self.floor_y + r, self.floor_y + self.height - r
        a = np.linspace(0.0, np.pi, self.arc_points + 1)
        upper = np.stack([r * np.cos(a), top + r * np.sin(a)], axis=1)            # head, right -> left
        lower = np.stack([-r * np.cos(a), bottom - r * np.sin(a)], axis=1)        # feet, left -> right
        self._template = np.concatenate([upper, lower])                          # CCW

    def inflated(self, margin):
        """The same person with a body `margin` metres larger all around
        (used to keep a safety distance)."""
        twin = Human(self.name, self.trajectory, self.height + 2 * margin, self.radius + margin,
                     self.floor_y - margin, self.arc_points, self.yields, self.delay, self.waiting)
        twin.waited, twin.backing, twin.kind = self.waited, self.backing, self.kind
        return twin

    def _x(self, t):
        """Position(s) along the floor at time(s) t, with the waiting delay applied."""
        return self.trajectory.x(np.asarray(t, float) - self.delay)

    # ------------------------------------------------------------ state
    def position(self, t):
        """(x, y) of the body centre at time t."""
        return np.array([float(self._x(t)), self.floor_y + self.height / 2])

    def velocity(self, t):
        """(vx, vy) in m/s at time t (vy is always 0: the person walks on the floor)."""
        if self.waiting:
            return np.zeros(2)
        vx = float(self.trajectory.vx(t - self.delay))
        return np.array([-vx if self.backing > 0 else vx, 0.0])

    def speed(self, t):
        return abs(float(self.velocity(t)[0]))

    def axis(self, t):
        """Centre segment of the body capsule at time t: (bottom point, top point)."""
        x = float(self._x(t))
        return (np.array([x, self.floor_y + self.radius]),
                np.array([x, self.floor_y + self.height - self.radius]))

    def polygon(self, t):
        """Convex CCW polygon of the body at time t (used by the collision checker)."""
        return self._template + np.array([float(self._x(t)), 0.0])

    def distance_to_points(self, points, t):
        """Distance (m) from point(s) to the body surface at time t (negative inside)."""
        from geometry import point_segment_distance
        a, b = self.axis(t)
        return point_segment_distance(np.asarray(points, float), a, b) - self.radius

    def clearance_to_capsules(self, seg_a, seg_b, radii, t):
        """Smallest gap (m) between capsules (segments seg_a[i]-seg_b[i] with
        radius radii[i], e.g. the robot's parts) and the body at time t.
        Uses the exact body capsule; <= 0 means contact."""
        from geometry import segment_segment_distance
        a, b = self.axis(t)
        d = segment_segment_distance(np.asarray(seg_a, float), np.asarray(seg_b, float), a, b)
        return float(np.min(d - np.asarray(radii, float) - self.radius))

    # ------------------------------------------------- swept body (directional margin)
    def polygon_swept(self, t, dx):
        """Convex CCW polygon covering the body at time t AND the same body moved
        `dx` metres along the floor: the area the body sweeps if it keeps walking
        in a straight line. dx = 0 gives exactly polygon(t)."""
        body = self.polygon(t)
        if abs(dx) < 1e-12:
            return body
        from geometry import convex_hull
        return convex_hull(np.vstack([body, body + np.array([dx, 0.0])]))

    def clearance_swept(self, seg_a, seg_b, radii, t, dx):
        """Like clearance_to_capsules, but to the body swept `dx` metres along the
        floor (exact: the swept capsule is a rectangle around the swept centre
        line, grown by the body radius). dx = 0 gives clearance_to_capsules."""
        if abs(dx) < 1e-12:
            return self.clearance_to_capsules(seg_a, seg_b, radii, t)
        from geometry import segment_segment_distance
        a, b = self.axis(t)
        shift = np.array([dx, 0.0])
        corners = [a, a + shift, b + shift, b]                      # rectangle swept by the centre line
        sa, sb = np.asarray(seg_a, float), np.asarray(seg_b, float)
        d = np.min([segment_segment_distance(sa, sb, c0, c1)
                    for c0, c1 in zip(corners, corners[1:] + corners[:1])], axis=0)
        x0, x1 = sorted((a[0], a[0] + dx))
        inside = (sa[:, 0] > x0) & (sa[:, 0] < x1) & (sa[:, 1] > a[1]) & (sa[:, 1] < b[1])
        d = np.where(inside, 0.0, d)                                # a part fully inside the rectangle
        return float(np.min(d - np.asarray(radii, float) - self.radius))

    def occupied_interval(self, t0, t1, samples=50):
        """(x_min, x_max) of the body over the time window [t0, t1] (sampled).

        A planner that knows the person's future motion could treat this whole
        band as blocked: a simple form of "prediction" for later steps.
        """
        xs = self._x(np.linspace(t0, t1, samples))
        return float(xs.min() - self.radius), float(xs.max() + self.radius)


def default_human(pattern=None, seed=None, region=None, behaviour=None):
    """The person used by the simulator: `pattern` is "walk", "random" or "rolling"
    (pushed, then slowing down like a ball; see rolling()),
    `behaviour` is "oblivious" or "yields" (see Human.yields).
    Unset arguments are read from config.py when called (so they can be changed at run time)."""
    behaviour = behaviour or cfg.HUMAN_BEHAVIOUR
    if behaviour not in ("oblivious", "yields"):
        raise ValueError(f"unknown human behaviour {behaviour!r} (use 'oblivious' or 'yields')")
    pattern = pattern or cfg.HUMAN_PATTERN
    seed = cfg.HUMAN_SEED if seed is None else seed
    x_min, x_max = region or cfg.HUMAN_REGION
    if pattern == "walk":
        traj = back_and_forth(x_min, x_max)
    elif pattern == "random":
        traj = random_walk(np.random.default_rng(seed), x_min, x_max, speed_range=cfg.HUMAN_SPEED_RANGE,
                           min_leg=min(0.3, (x_max - x_min) / 3))
    elif pattern == "rolling":
        traj = rolling(np.random.default_rng(seed), x_min, x_max, min_leg=min(0.3, (x_max - x_min) / 3))
    else:
        raise ValueError(f"unknown human pattern {pattern!r} (use 'walk', 'random' or 'rolling')")
    return Human("Person", traj, height=cfg.HUMAN_HEIGHT, radius=cfg.HUMAN_RADIUS,
                 floor_y=getattr(cfg, "HUMAN_FLOOR_Y", 0.0), yields=behaviour == "yields")


def default_mover(kind=None, pattern=None, seed=None):
    """A moving obstacle that is not a person (config.MOVERS): e.g. a cart pushed
    along the floor. Same body model and trajectory generators as the person; never yields.
    The random seed is HUMAN_SEED + MOVER_SEED_OFFSET unless given."""
    kind = kind or cfg.MOVER_KIND
    if kind not in cfg.MOVERS:
        raise ValueError(f"unknown mover {kind!r} (use one of {sorted(cfg.MOVERS)})")
    spec = cfg.MOVERS[kind]
    pattern = pattern or cfg.MOVER_PATTERN
    seed = cfg.HUMAN_SEED + cfg.MOVER_SEED_OFFSET if seed is None else seed
    x_min, x_max = spec["region"]
    if pattern == "walk":
        traj = back_and_forth(x_min, x_max, speed=spec["walk_speed"])
    elif pattern == "random":
        traj = random_walk(np.random.default_rng(seed), x_min, x_max, speed_range=spec["speed_range"])
    else:
        raise ValueError(f"unknown mover pattern {pattern!r} (use 'walk' or 'random')")
    return Human(spec["name"], traj, height=spec["height"], radius=spec["radius"],
                 floor_y=spec["floor_y"], yields=False, kind="obstacle")

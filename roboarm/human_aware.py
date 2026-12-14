"""
human_aware.py - how the robot reacts to the moving person while it executes a plan.

The plan (pick_place.py) is made once, for the static scene. While the arm
follows it, a "policy" decides every frame whether the arm may keep moving:

  none    follow the plan blindly (the person is ignored; contacts can happen)
  stop    baseline: STOP when the person is closer than STOP_DISTANCE and wait
          until the gap is larger than RESUME_DISTANCE (hysteresis, so the arm
          does not flicker between moving and stopped at the threshold)
  replan_heat / replan_repulsive
          the same, but the new path comes from the heat-method geodesic on the
          joint grid (geodesic_replan.py): the shortest path around the person's
          safety zone, or (repulsive) the shortest in the metric 1 + beta/gap^2,
          which keeps the arm away from the person, not just outside the margin
  replan  every REPLAN_PERIOD seconds, check whether the REST of the current
          motion still keeps HUMAN_MARGIN from the person where the person is
          NOW. If not, run RRT-Connect again from the current pose to the end of
          that motion, treating the person (inflated by HUMAN_MARGIN) as an
          obstacle. If no path exists (e.g. the person stands where the arm has
          to go, or the move is a straight approach that cannot detour), wait
          and try again at the next check.

The separation (HUMAN_MARGIN, STOP_DISTANCE, RESUME_DISTANCE) is a base value.
HUMAN_MARGIN_MODE decides how it depends on the person's CURRENT velocity
(see safety_margin and forward_extension):
  fixed        base, all around
  speed        base + speed x HUMAN_REACTION_TIME, all around
  directional  base all around, plus the body swept speed x HUMAN_REACTION_TIME
               ahead, in the direction the person walks (nothing extra behind).
               Assumes the person does not turn back within that time.


Important simplifications (see README):
  * The planner sees a SNAPSHOT of the person: no prediction of where the person
    will be. The margin and the check period have to absorb the person's motion
    in between (at 1.4 m/s a person covers 0.7 m in 0.5 s).
  * Simulated time stops while RRT-Connect runs; its real computing time is
    measured and reported (replan_compute_s). By default it is not charged to
    the robot; with REPLAN_TIME_CHARGE the arm holds still for that time after
    each query while the person keeps moving (see config.py).
  * The person does not react to the robot. A person who walks into a waiting
    arm still counts as contact.
"""
import time

import numpy as np

import config as cfg
from collision import CollisionChecker
from planner import PlanningProblem, make_planner, shortcut_path

POLICIES = ("none", "stop", "replan", "replan_heat", "replan_repulsive")
# planner used by each replanning policy (same trigger, same checks, same shortcut budget)
REPLAN_PLANNERS = {"replan": "rrt", "replan_heat": "heat", "replan_repulsive": "repulsive"}
MARGIN_MODES = ("fixed", "speed", "directional", "predicted")


def safety_margin(human, t, base, mode=None, reaction_time=None, max_margin=None):
    """Separation (m) to keep from `human` at time t.

    fixed       : base
    speed       : base + |person speed| x reaction_time, capped at max_margin
                  (the distance the person can walk before the robot reacts; a
                  simplified form of ISO/TS 15066 speed and separation monitoring,
                  without the robot's own stopping distance)
    directional : base (the part ahead of the person is forward_extension)

    Unset arguments are read from config.py when called, so scripts can change them.
    The cap never makes the margin smaller than `base`.
    """
    mode = cfg.HUMAN_MARGIN_MODE if mode is None else mode
    if mode in ("fixed", "directional", "predicted"):
        return float(base)
    if mode == "speed":
        reaction_time = cfg.HUMAN_REACTION_TIME if reaction_time is None else reaction_time
        max_margin = cfg.HUMAN_MARGIN_MAX if max_margin is None else max_margin
        return float(min(base + human.speed(t) * reaction_time, max(base, max_margin)))
    raise ValueError(f"unknown margin mode {mode!r}; use one of {MARGIN_MODES}")


def forward_extension(human, t, base, mode=None, reaction_time=None, max_margin=None):
    """Signed distance (m) along the floor by which the person's body is swept
    AHEAD of them: velocity x reaction_time in "directional" mode (so a person
    walking left gets a negative value), 0 in the other modes. Uses only the
    current velocity, never the person's future trajectory. Its length is capped
    so that base + extension <= max_margin."""
    mode = cfg.HUMAN_MARGIN_MODE if mode is None else mode
    if mode not in MARGIN_MODES:
        raise ValueError(f"unknown margin mode {mode!r}; use one of {MARGIN_MODES}")
    if mode != "directional":
        return 0.0
    reaction_time = cfg.HUMAN_REACTION_TIME if reaction_time is None else reaction_time
    max_margin = cfg.HUMAN_MARGIN_MAX if max_margin is None else max_margin
    vx = float(human.velocity(t)[0])
    length = min(abs(vx) * reaction_time, max(0.0, max_margin - base))
    return float(np.sign(vx) * length)


def _swept_body(human, t, base):
    """(body, dx): the body to keep clear at time t is `body` swept dx metres along
    the floor. Directional: the person swept ahead. Predicted: a stand-in body at
    the low end of the predicted range, swept to its high end. Otherwise dx = 0."""
    if cfg.HUMAN_MARGIN_MODE == "predicted":
        from human import Human, Trajectory
        from prediction import predicted_interval
        lo, hi = predicted_interval(human, t)
        stand_in = Human(human.name, Trajectory([0.0, 1.0], [lo, lo]), human.height, human.radius,
                         human.floor_y, human.arc_points)
        return stand_in, hi - lo
    return human, forward_extension(human, t, base)


class _SafetyShape:
    """The area to keep the robot out of, for one person at one instant: the body
    swept as _swept_body says, inflated by safety_margin. Has the `name` and
    `polygon(t)` that Environment.collision_polygons expects of a person."""

    def __init__(self, human, t, base):
        self.name = human.name
        body, dx = _swept_body(human, t, base)
        self._poly = body.inflated(safety_margin(human, t, base)).polygon_swept(t, dx)

    def polygon(self, t=None):
        return self._poly


def safety_polygon(human, t, base):
    """Convex polygon of the area kept free around `human` at time t (also drawn in the app)."""
    return _SafetyShape(human, t, base).polygon()


def safety_gap(human, t, base, seg_a, seg_b, radii):
    """How much farther than required the robot capsules are from the person:
    (distance to the body, swept ahead in directional mode) - safety_margin.
    Negative = closer than allowed."""
    body, dx = _swept_body(human, t, base)
    return body.clearance_swept(seg_a, seg_b, radii, t, dx) - safety_margin(human, t, base)


class _PersonScene:
    """A 'scene' that contains only the (inflated) people at one instant."""

    def __init__(self, humans, t):
        self.polys = [(h.name, h.polygon(t)) for h in humans]

    def collision_polygons(self, include_object=True, include_humans=True):
        return self.polys


def person_checker(robot, humans, t, margin, held, gripper_closed):
    """CollisionChecker that only looks at the people at time t, each as its
    safety shape (inflated by safety_margin, swept by forward_extension). The
    static obstacles are not needed: the plan already avoids them."""
    shapes = [_SafetyShape(h, t, margin) for h in humans]
    return CollisionChecker(robot, _PersonScene(shapes, t), held, gripper_closed=gripper_closed, margin=0.0)


def replan_move(robot, env, q, goal, held, rng, margin=cfg.HUMAN_MARGIN,
                max_iterations=cfg.REPLAN_MAX_ITERATIONS, shortcut_iterations=cfg.SHORTCUT_ITERATIONS,
                backend=None):
    """RRT-Connect from q to goal in `env` (static obstacles + people at env.time,
    each person replaced by its safety shape, see _SafetyShape).
    Returns (path or None, message)."""
    scene = env.without_humans()
    scene.humans = [_SafetyShape(h, env.time, margin) for h in env.humans]
    scene.time = env.time
    closed = held is not None
    free = CollisionChecker(robot, scene, held, gripper_closed=closed, margin=cfg.PLANNING_MARGIN)
    tight = CollisionChecker(robot, scene, held, gripper_closed=closed, margin=cfg.SAFETY_MARGIN)
    if not tight.is_valid(q):
        return None, "a moving body (person or cart) is too close to the arm"
    if not tight.is_valid(goal):
        return None, "a moving body (person or cart) blocks the end of the motion"
    checker = free if (free.is_valid(q) and free.is_valid(goal)) else tight
    problem = PlanningProblem(checker, robot.lower, robot.upper)
    res = make_planner(backend).plan(np.asarray(q, float), [np.asarray(goal, float)], problem,
                                     max_iterations, rng)
    if not res.success:
        return None, res.message
    path = res.path
    if shortcut_iterations > 0:
        path = shortcut_path(path, checker.edge_valid, shortcut_iterations, rng)
    return np.array(path), "ok"


def compute_charge(measured, charge=None):
    """Simulated seconds the arm holds still after a replanning query that took
    `measured` real seconds (see config.REPLAN_TIME_CHARGE)."""
    charge = cfg.REPLAN_TIME_CHARGE if charge is None else charge
    if charge == "measured":
        return float(measured)
    charge = float(charge)
    if charge < 0:
        raise ValueError("REPLAN_TIME_CHARGE must be >= 0 or 'measured'")
    return charge


class HumanGuard:
    """Per-frame decision 'move or hold' for one policy, plus the statistics
    needed to compare policies (stops, waiting time, replans, compute time)."""

    def __init__(self, policy=cfg.HUMAN_POLICY, rng=None):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")
        self.policy = policy
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.geodesic = None
        if REPLAN_PLANNERS.get(policy) in ("heat", "repulsive"):
            from geodesic_replan import GeodesicReplanner
            self.geodesic = GeodesicReplanner(REPLAN_PLANNERS[policy])
        self.reset()

    def reset(self):
        self.holding = False
        self.reason = ""
        self._timer = 0.0
        self._checked_step = None
        self._busy = 0.0            # simulated seconds still "spent" computing (REPLAN_TIME_CHARGE)
        self._recheck = False       # check the new path as soon as the charge is paid
        self.stats = {"stops": 0, "stopped_s": 0.0, "replan_checks": 0, "replans": 0,
                      "replans_ok": 0, "replan_compute_s": 0.0, "charged_s": 0.0, "prep_s": 0.0}

    # ------------------------------------------------------------ helpers
    def _set_hold(self, hold, reason=""):
        if hold and not self.holding:
            self.stats["stops"] += 1
        self.holding, self.reason = hold, reason

    def update(self, sim, dt):
        """Return True if the arm must hold its pose during this frame."""
        if self.policy == "none" or not sim.env.humans or sim.state != "running":
            self.holding = False
            return False
        if self.policy == "stop":
            self._update_stop(sim)
        elif self._busy > 0:
            # Still "computing" the last query: hold, then check the new path again at once
            self._busy -= dt
            self.stats["charged_s"] += dt
            self._set_hold(True, "replanning (compute time charged): waiting")
            if self._busy <= 0 and self._recheck:
                self._checked_step = None   # check the new path at once
        else:
            self._update_replan(sim, dt)
        if self.holding:
            self.stats["stopped_s"] += dt
        return self.holding

    # ------------------------------------------------------------ baseline
    def _update_stop(self, sim):
        # Gap to each person, compared with that person's own (possibly speed-dependent) distance
        t = sim.env.time
        sa, sb, radii = sim.robot.collision_parts(sim.q[None], sim.finger, sim.held)
        if self.holding:
            hold = any(safety_gap(h, t, cfg.RESUME_DISTANCE, sa[0], sb[0], radii) <= 0 for h in sim.env.humans)
        else:
            hold = any(safety_gap(h, t, cfg.STOP_DISTANCE, sa[0], sb[0], radii) < 0 for h in sim.env.humans)
        self._set_hold(hold, "person nearby: waiting")

    # ------------------------------------------------------------ replanning
    def _rest_gap(self, sim, path):
        """Smallest gap (m) between the arm along `path` and any moving body, now."""
        from repulsion import arm_person_gap, densify_path
        Q = densify_path(np.asarray(path, float), 5) if len(path) > 1 else np.asarray(path, float)
        return float(min(arm_person_gap(sim.robot, h, Q, sim.finger, sim.held, sim.env.time).min()
                         for h in sim.env.humans))

    def _path_until(self, sim, s_end):
        """Poses of the current move from the arm's pose to arc length s_end (inclusive)."""
        step = sim.plan.steps[sim.step_index]
        P, cum = np.asarray(step.path, float), sim._cum
        j0 = int(np.searchsorted(cum, sim.step_s, side="right"))
        j1 = int(np.searchsorted(cum, s_end + 1e-9, side="right"))
        return np.vstack([sim.q[None], P[j0:j1]])

    def _try_retreat(self, sim, step):
        """WAIT_RETREAT: the person blocks the end of this motion. If the arm is closer than
        WAIT_GAP to them, move to the nearest pose WAIT_GAP away and wait there (the same guard
        then checks the way to the goal every REPLAN_PERIOD). Compute measured and charged."""
        if not cfg.WAIT_RETREAT or self.geodesic is None or not sim.env.humans:
            return
        if self._rest_gap(sim, sim.q[None]) >= cfg.WAIT_GAP:
            return                                    # already waiting far enough away
        self.stats["retreats"] = self.stats.get("retreats", 0) + 1
        t0 = time.perf_counter()
        to_wait, tail, _, prep = self.geodesic.retreat(sim.robot, sim.env, sim.q, step.path[-1], sim.held, self.rng)
        self.stats["prep_s"] += prep
        compute = time.perf_counter() - t0 - prep
        self.stats["replan_compute_s"] += compute
        self._busy += compute_charge(compute)
        if to_wait is None:
            return
        self.stats["retreats_ok"] = self.stats.get("retreats_ok", 0) + 1
        to_wait = np.asarray(to_wait, float)
        s_wait = float(np.sum(np.linalg.norm(np.diff(to_wait, axis=0), axis=1)))
        sim.replace_current_move(np.vstack([to_wait, np.asarray(tail, float)[1:]]))
        self._retreat = (sim.step_index, s_wait)
        self._set_hold(self._busy > 0, "moving away from the person to wait")

    def _rest_cost(self, sim, path):
        """Repulsive cost (integral of 1 + beta/gap^2 along the joint path) of a path, now."""
        from geodesic_replan import _BodiesRepulsion, _safety_parts
        from collision import CollisionChecker
        parts = [(h, 0.0, 0.0) for h in sim.env.humans]
        chk = CollisionChecker(sim.robot, sim.env.without_humans(), sim.held, gripper_closed=sim.held is not None)
        return _BodiesRepulsion(parts, self.geodesic.beta, sim.env.time).path_cost(path, chk)[0]

    def _comfort_replan(self, sim, step, rest):
        """replan_repulsive only (REPULSIVE_COMFORT > 0): the rest of the motion is SAFE but
        passes closer than the comfort distance to the person. Then the arm does NOT stop:
        it keeps following its (safe) path while the repulsive replan runs "in the background".
        To be honest about that time, the new path starts from the pose the arm will have
        reached after `est` seconds along its current path, and is used only if the measured
        compute time was within `est` (else it is discarded as too late: the arm simply goes on).
        The new path is kept only if its repulsive cost is at least 5 % lower than the old rest. Tried again only
        after the person has moved COMFORT_MOVE m. Compute is recorded in comfort_compute_s."""
        comfort = cfg.REPULSIVE_COMFORT
        if self.policy != "replan_repulsive" or not comfort or sim._cum is None or getattr(self, "_retreat", None):
            return
        xs = tuple(float(h.position(sim.env.time)[0]) for h in sim.env.humans)
        last = getattr(self, "_comfort_last", None)
        if last is not None and last[0] == sim.step_index and \
                max(abs(a - b) for a, b in zip(last[1], xs)) < cfg.COMFORT_MOVE:
            return
        gap = self._rest_gap(sim, rest)
        if gap >= comfort:
            return
        if self._rest_gap(sim, np.asarray(step.path, float)[-1:]) < gap + 0.02:
            # the closest point is the END pose of the move: no other path can avoid it
            self.stats["comfort_end_limited"] = self.stats.get("comfort_end_limited", 0) + 1
        est = getattr(self, "_comfort_est", 0.3)
        v = cfg.JOINT_SPEED * step.speed_factor * sim.speed
        cum, P = sim._cum, np.asarray(step.path, float)
        s_split = sim.step_s + est * v
        if s_split >= cum[-1] - 1e-6:
            return
        self._comfort_last = (sim.step_index, xs)
        i = int(np.searchsorted(cum, s_split, side="right") - 1)
        f = (s_split - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
        q_split = P[i] + f * (P[i + 1] - P[i])
        j = int(np.searchsorted(cum, sim.step_s, side="right"))
        prefix = [sim.q] + list(P[j:i + 1]) + [q_split]
        self.stats["comfort_replans"] = self.stats.get("comfort_replans", 0) + 1
        t0 = time.perf_counter()
        path, _, prep = self.geodesic.plan(sim.robot, sim.env, q_split, step.path[-1], sim.held, self.rng)
        self.stats["prep_s"] += prep
        compute = time.perf_counter() - t0 - prep
        self.stats["comfort_compute_s"] = self.stats.get("comfort_compute_s", 0.0) + compute
        if compute > est:
            self.stats["comfort_late"] = self.stats.get("comfort_late", 0) + 1
            self._comfort_est = min(1.5 * compute, 3.0)
            return
        if path is None:
            return
        new = np.vstack([np.asarray(prefix, float), np.asarray(path, float)[1:]])
        if self._rest_cost(sim, new) < 0.95 * self._rest_cost(sim, rest):
            self.stats["comfort_replans_ok"] = self.stats.get("comfort_replans_ok", 0) + 1
            sim.replace_current_move(new)

    def _update_replan(self, sim, dt):
        from pick_place import Move
        step = sim.plan.steps[sim.step_index] if sim.step_index < len(sim.plan.steps) else None
        if not isinstance(step, Move):
            self._set_hold(False)
            return
        retreat = getattr(self, "_retreat", None)
        if retreat is not None and retreat[0] != sim.step_index:
            retreat = self._retreat = None
        if retreat is not None and sim.step_s >= retreat[1] - 1e-9:
            self._set_hold(True, "waiting away from the person")   # arrived: wait here
        self._timer += dt
        new_step = self._checked_step != sim.step_index
        if not new_step and self._timer < cfg.REPLAN_PERIOD:
            return
        self._timer = 0.0
        self._checked_step = sim.step_index
        self.stats["replan_checks"] += 1
        closed = sim.held is not None
        rest = np.vstack([sim.q[None], sim.remaining_move_path()])
        checker = person_checker(sim.robot, sim.env.humans, sim.env.time, cfg.HUMAN_MARGIN, sim.held, closed)
        if retreat is not None and sim.step_s < retreat[1] - 1e-9:
            # still on the way to the waiting pose: only that part must be safe now
            to_wait = self._path_until(sim, retreat[1])
            if checker.path_valid(to_wait):
                self._set_hold(False)
                return
            self._retreat = retreat = None          # the way out got blocked: fall back to replanning
        if checker.path_valid(rest):
            self._retreat = None
            self._set_hold(False)
            if step.kind in ("transit", "carry"):
                self._comfort_replan(sim, step, rest)
            return
        if step.kind not in ("transit", "carry"):
            self._set_hold(True, "person near the straight approach: waiting")
            return
        self.stats["replans"] += 1
        t0 = time.perf_counter()
        prep = 0.0
        if self.geodesic is not None:
            path, message, prep = self.geodesic.plan(sim.robot, sim.env, sim.q, step.path[-1], sim.held, self.rng)
        else:
            path, message = replan_move(sim.robot, sim.env, sim.q, step.path[-1], sim.held, self.rng)
        # the one-off static map (independent of the person) is reported apart, not charged
        self.stats["prep_s"] += prep
        compute = time.perf_counter() - t0 - prep
        self.stats["replan_compute_s"] += compute
        self._busy = compute_charge(compute)
        self._recheck = False       # only a NEW path is checked again right after the charge
        if path is None:
            fails = self.stats.setdefault("fail_reasons", {})
            fails[message] = fails.get(message, 0) + 1
            self._set_hold(True, f"no safe path ({message}): waiting")
            if retreat is None and "blocks the end" in message:
                self._try_retreat(sim, step)
            return
        self.stats["replans_ok"] += 1
        self._retreat = None
        sim.replace_current_move(path)
        # With a compute charge the arm waits, then the new path is checked against
        # where the person is by then (a failed query just waits for the next check)
        self._recheck = self._busy > 0
        self._set_hold(self._busy > 0, "replanning (compute time charged): waiting")

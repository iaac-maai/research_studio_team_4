"""KinematicSim: the robot without physics, behind the team's agreed interface.

It offers the same functions as RobotSim (robot_api.py), but the arm simply
moves to its target, at most MAX_JOINT_SPEED x CONTROL_DT per joint per step.
The robot, collisions and layouts are roboarm's own code, not copies.

Choices made to match RobotSim:
* Touching means distance <= 0 (no safety margin).
* Collisions: arm or gripper with an obstacle, table, floor, pedestal or
  itself. Ceiling and side walls are left out: RobotSim has none.
  The box does not count, as in RobotSim.
* The whole movement of a step is checked, because without physics the arm
  could jump through something thin between two steps.

Limits: no grasping yet (`holding` is always False, the box never moves), which
is enough for T1 reach. The box rests OBJECT_REST_GAP (2 cm) above its table.
"""
import numpy as np

from roboarm_mujoco import paths  # noqa: F401  (puts roboarm/ on sys.path)
from roboarm_mujoco import scene
from roboarm_mujoco import settings as S
from roboarm_mujoco.environments.layout import load_layout
import config as rcfg
from collision import CollisionChecker
from environment import Environment
from geometry import cross2
from robot import PlanarArm

SENSOR_RANGE = 1.0        # m: obstacles further away are not sensed
NOT_SENSED_BY_LINK_1 = {"Floor", "Pedestal"}     # always close to it: they would hide other obstacles
NOT_IN_ROBOTSIM = {"Ceiling", "Left wall", "Right wall"}
MAX_STEP = S.MAX_JOINT_SPEED * S.CONTROL_DT      # rad per joint per step


class KinematicSim:
    def __init__(self, layout_csv=None, seed=None):
        self.robot = PlanarArm()
        self.lower, self.upper = self.robot.lower.copy(), self.robot.upper.copy()
        self.env = None
        self.reset(layout_csv, seed)

    @property
    def home(self):
        return np.radians(rcfg.HOME_CONFIG_DEG)

    @staticmethod
    def _make_env(rows):
        env = Environment.from_layout(rows)
        env.obstacles = [o for o in env.obstacles if o.name not in NOT_IN_ROBOTSIM]
        return env

    def _make_checker(self, env, closed):
        return CollisionChecker(self.robot, env, gripper_closed=closed, include_free_object=False, margin=0.0)

    # ------------------------------------------------------------ interface
    def reset(self, layout_csv=None, seed=None, q_start=None):
        """Arm at q_start (None = home), gripper open, box on its table.

        layout_csv None keeps the current layout (default scene on first call).
        Raises ValueError, and changes nothing, if q_start is outside the joint
        limits or in collision.
        """
        if layout_csv is not None:
            env = self._make_env(load_layout(layout_csv))
        else:
            env = self.env if self.env is not None else self._make_env(scene.default_layout())
        checker = self._make_checker(env, closed=False)
        q = self.home
        if q_start is not None:
            q = np.array(q_start, float)
            if q.shape != (3,) or not np.all(np.isfinite(q)):
                raise ValueError("q_start must be 3 finite joint angles (rad)")
            if not self.robot.within_limits(q):
                raise ValueError(f"q_start {q} is outside the joint limits")
            if not checker.is_valid(q):
                raise ValueError(f"q_start {q} is in collision")
        self.env, self._checker = env, checker
        self.rng = np.random.default_rng(seed)
        self._gripper_closed = False
        self._q, self._q_before = q, q.copy()
        return self.get_state()

    def step(self, joint_targets):
        """One control step (0.02 s) towards absolute joint angles (rad), shape (3,)."""
        target = np.asarray(joint_targets, float).reshape(3)
        if not np.all(np.isfinite(target)):
            raise ValueError("joint targets must be finite")
        target = np.clip(target, self.lower, self.upper)
        self._q_before = self._q
        self._q = self._q + np.clip(target - self._q, -MAX_STEP, MAX_STEP)
        return self.get_state()

    def set_gripper(self, closed):
        self._gripper_closed = bool(closed)
        self._checker = self._make_checker(self.env, self._gripper_closed)

    def get_state(self):
        return {
            "q": self._q.copy(),
            "tcp": np.array(self.robot.tcp(self._q), float),
            "box_pos": np.array(self.env.object_center, float),
            "box_angle": float(self.env.object_angle),
            "gripper_closed": self._gripper_closed,
            "holding": False,
        }

    def in_collision(self):
        """True if the arm touches something now or did during the last step."""
        path = self._checker.interpolate(self._q_before, self._q, include_start=True)
        return not bool(np.all(self._checker.valid_batch(path)))

    # ------------------------------------------------------------ not in RobotSim
    def sense(self):
        """Distance sensors: (parts, 3) array, one row per arm part (see part_names).

        Column 0: how close the nearest obstacle is, from 0 (SENSOR_RANGE or more
        away) to 1 (touching). Columns 1-2: direction to it (right, up; length 1).
        All 0 if nothing is in range. If the part's centre line is inside an
        obstacle there is no direction: 1, 0, 0.
        The same obstacles as in_collision(), except NOT_SENSED_BY_LINK_1. The
        arm itself and the box are not sensed.
        """
        c = self._checker
        sa, sb, radii = c._parts(self._q[None])
        sa, sb = sa[0], sb[0]
        # Only exact distances for part/obstacle pairs whose bounding boxes are in range.
        reach = (radii + SENSOR_RANGE)[:, None]
        lo, hi = np.minimum(sa, sb) - reach, np.maximum(sa, sb) + reach
        near = np.all((lo[:, None] <= c.poly_hi) & (hi[:, None] >= c.poly_lo), axis=-1) & ~c.ignore
        near[0] &= [name not in NOT_SENSED_BY_LINK_1 for name in c.poly_names]
        out = np.zeros((len(radii), 3))
        part, obstacle = np.nonzero(near)
        if len(part) == 0:
            return out
        distance, vector = self._to_obstacle(sa[part, None], sb[part, None], c.pad_a[obstacle], c.pad_b[obstacle])
        for p in np.unique(part):
            pairs = np.nonzero(part == p)[0]
            k = pairs[np.argmin(distance[pairs])]
            gap = distance[k] - radii[p]
            if gap < SENSOR_RANGE:
                out[p, 0] = 1.0 - max(gap, 0.0) / SENSOR_RANGE
                if distance[k] > 1e-9:
                    out[p, 1:] = vector[k] / distance[k]
        return out

    @staticmethod
    def _to_obstacle(a, b, ea, eb):
        """Distance and shortest vector from segments a-b, shape (K, 1, 2), to
        obstacles with edges ea-eb, shape (K, E, 2). Distance 0 if they overlap."""
        u, v, w = b - a, eb - ea, ea - a
        uu = np.maximum(np.sum(u * u, axis=-1), 1e-12)
        vv = np.maximum(np.sum(v * v, axis=-1), 1e-12)
        uw, vw, uv = np.sum(u * w, axis=-1), np.sum(v * w, axis=-1), np.sum(u * v, axis=-1)

        def part(t):
            return np.clip(t, 0.0, 1.0)[..., None]
        # without overlap, the closest points include an end of a-b or of an edge
        vectors = np.concatenate([w + part(-vw / vv) * v,                 # a to the edge
                                  w - u + part((uv - vw) / vv) * v,       # b to the edge
                                  w - part(uw / uu) * u,                  # a-b to ea
                                  w + v - part((uw + uv) / uu) * u], axis=1)   # a-b to eb
        squared = np.sum(vectors ** 2, axis=-1)
        rows = np.arange(len(squared))
        best = np.argmin(squared, axis=1)
        distance = np.sqrt(squared[rows, best])
        side_a, side_b = -cross2(v, w), cross2(v, u - w)                  # > 0: on the inner side of the edge
        inside = np.all(side_a > 0, axis=1) | np.all(side_b > 0, axis=1)
        crossing = np.any((side_a * side_b < 0) & (cross2(u, w) * cross2(u, w + v) < 0), axis=1)
        distance[inside | crossing] = 0.0
        return distance, vectors[rows, best]

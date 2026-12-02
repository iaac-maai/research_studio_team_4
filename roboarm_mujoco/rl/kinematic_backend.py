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
from robot import PlanarArm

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

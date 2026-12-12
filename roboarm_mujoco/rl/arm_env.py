"""ReachEnv: the Gymnasium environment for task T1 (reach), see PROTOCOL.md.

The arm starts at a random collision-free pose and must reach another one
(joint angles), without touching anything.

Observation (12 numbers, scaled to about -1..1)
    joint angles (3), angles left to the goal (3), joint speeds (3),
    tool position (2), time left (1)
    "Angles left" are divided by GOAL_SCALE and capped at -1..1, so that small
    distances near the goal are easy to see (changed 2026-12-02, PROTOCOL.md).
    Without sensors it does not see obstacles: it cannot learn to avoid them in general.
    ReachEnv(sensors=True) adds 18 numbers (30 in total): for each of the 6 arm
    parts, how close the nearest obstacle is (0 = 1 m or more away, 1 = touching)
    and its direction (right, up). See KinematicSim.sense().
Layouts
    One CSV, or a list: then every reset() picks one at random.
Action (3 numbers, -1..1)
    How far to turn each joint in this step: 1 = 0.04 rad (2 rad/s). The target
    is moved in these small steps because RobotSim.step() itself does not limit
    the speed of a large target jump.
Reward
    + PROGRESS x (distance to goal before - after), in rad (straight-line joint distance)
    - STEP_COST every step, + SUCCESS_REWARD at the goal, - COLLISION_COST on collision
    ReachEnv(reward="geodesic") measures the distance along the shortest collision-free
    route instead (heat method, see geodesic_reward.py); everything else is the same.
    Tasks the geodesic grid cannot connect use the straight line for that episode
    (info["reward_distance"]). Building the map takes up to 1.5 min per layout.
End of an episode (info["outcome"])
    "success"    every joint within TOLERANCE of the goal, no collision
    "collision"  the backend's in_collision() is True (wins over success)
    "timeout"    MAX_STEPS steps used (Gymnasium calls this "truncated")

    env = ReachEnv()
    obs, info = env.reset(seed=1000)        # this start/goal pair can be repeated
    obs, info = env.reset(options={"q_start": a, "q_goal": b})      # or choose it

The same seed and layout always give the same pair: use sample_task() for RRT-Connect.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np

from roboarm_mujoco import settings as S
from roboarm_mujoco.rl.kinematic_backend import SENSOR_RANGE, KinematicSim

TOLERANCE = 0.05          # rad, per joint
MAX_STEPS = 200           # 4 s
MAX_STEP = S.MAX_JOINT_SPEED * S.CONTROL_DT      # rad per joint per step
PROGRESS = 1.0
STEP_COST = 0.01
SUCCESS_REWARD = 10.0
COLLISION_COST = 10.0
REWARDS = ("straight", "geodesic")
BASE_OBS, SENSOR_OBS = 12, 18
GOAL_SCALE = 0.5          # rad: an angle left of this size or more is seen as 1
TCP_SCALE = 5.0           # m, about the arm's reach
EASY = Path(__file__).resolve().parent.parent / "environments" / "easy.csv"


def is_free(backend, q):
    """True if the arm can stand at q (inside the limits, no collision)."""
    try:
        backend.reset(q_start=q)
    except ValueError:
        return False
    return True


def sample_task(backend, rng, max_tries=10000):
    """Random (q_start, q_goal): both collision-free, not already at the goal.

    This only checks the two poses, not that a path between them exists.
    """
    def free_pose():
        for _ in range(max_tries):
            q = rng.uniform(backend.lower, backend.upper)
            if is_free(backend, q):
                return q
        raise RuntimeError("no collision-free pose found in this layout")

    q_start = free_pose()
    while True:
        q_goal = free_pose()
        if np.max(np.abs(q_goal - q_start)) > 2 * TOLERANCE:
            return q_start, q_goal


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, layout_csv=EASY, backend=None, sensors=False, reward="straight"):
        """layout_csv: one path or a list of paths.
        backend: any robot whose reset() has q_start (default: KinematicSim).
        sensors: also see the nearest obstacles; the backend needs sense().
        reward: "straight" (default) or "geodesic"; the backend needs roboarm's checker."""
        self.layouts = [str(f) for f in (layout_csv if isinstance(layout_csv, (list, tuple)) else [layout_csv])]
        if not self.layouts:
            raise ValueError("give at least one layout")
        self.backend = KinematicSim() if backend is None else backend
        self.sensors = bool(sensors)
        if self.sensors and not hasattr(self.backend, "sense"):
            raise ValueError("this backend has no distance sensors (sense())")
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        if reward == "geodesic" and not hasattr(self.backend, "_checker"):
            raise ValueError("the geodesic reward needs a backend with roboarm's collision checker")
        self.reward = reward
        self._fields = {}               # layout -> GeodesicField, built on first use
        self.layout = self.layouts[0]
        self.backend.reset(layout_csv=self.layout)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(BASE_OBS + SENSOR_OBS * self.sensors,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self._outcome = "not reset"

    # ------------------------------------------------------------ helpers
    def _distance(self):
        return float(np.linalg.norm(self.q_goal - self._q))

    def _field(self):
        """The geodesic field of the current layout (built once per layout)."""
        if self.layout not in self._fields:
            from roboarm_mujoco.rl.geodesic_reward import GeodesicField     # needs scipy: only imported here
            b = self.backend
            self._fields[self.layout] = GeodesicField(b._checker, b.lower, b.upper)
        return self._fields[self.layout]

    def _progress_distance(self):
        """Distance to the goal that the progress reward uses (rad). Geodesic: if the
        arm is in a region the grid does not connect to the goal, the last value is kept
        (no progress reward there); episodes that start unconnected use the straight line."""
        if self.reward == "straight" or not self._geodesic_ok:
            return self._distance()
        d = self._field()(self._q)
        if np.isfinite(d):
            self._last_geodesic = d
        return self._last_geodesic

    def _obs(self, state):
        b = self.backend
        middle, half = (b.upper + b.lower) / 2, (b.upper - b.lower) / 2
        parts = [
            (self._q - middle) / half,
            np.clip((self.q_goal - self._q) / GOAL_SCALE, -1.0, 1.0),
            self._speed / S.MAX_JOINT_SPEED,
            state["tcp"] / TCP_SCALE,
            [1.0 - self._steps / MAX_STEPS],
        ]
        if self.sensors:
            parts.append(b.sense().ravel())
        return np.concatenate(parts).astype(np.float32)

    def _info(self, state):
        return {
            "outcome": self._outcome,                  # None while the episode runs
            "is_success": self._outcome == "success",
            "layout": Path(self.layout).stem,
            "q_start": self.q_start.copy(),
            "q_goal": self.q_goal.copy(),
            "steps": self._steps,
            "joint_path_length_rad": self._joint_path,
            "tcp_path_length_m": self._tcp_path,
            "final_tcp_error_m": float(np.linalg.norm(state["tcp"] - self._tcp_goal)),
            "reward_distance": "geodesic" if self.reward == "geodesic" and self._geodesic_ok else "straight",
        }

    # ------------------------------------------------------------ Gymnasium
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if ("q_start" in options) != ("q_goal" in options):
            raise ValueError("give both q_start and q_goal, or neither")
        if len(self.layouts) > 1:           # no random draw for one layout: its tasks stay the same
            if "q_start" in options:
                raise ValueError("q_start and q_goal need an environment with one layout")
            self.layout = self.layouts[self.np_random.integers(len(self.layouts))]
            self.backend.reset(layout_csv=self.layout)
        if "q_start" in options:
            self.q_start = np.array(options["q_start"], float)
            self.q_goal = np.array(options["q_goal"], float)
        else:
            self.q_start, self.q_goal = sample_task(self.backend, self.np_random)
        self._tcp_goal = self.backend.reset(q_start=self.q_goal)["tcp"]     # ValueError if not free
        state = self.backend.reset(q_start=self.q_start)
        if self.backend.in_collision():
            raise ValueError("q_start is in collision")
        self._q, self._tcp = state["q"], state["tcp"]
        self._target = self._q.copy()
        self._speed = np.zeros(3)
        self._steps, self._joint_path, self._tcp_path = 0, 0.0, 0.0
        self._geodesic_ok = False
        if self.reward == "geodesic":
            field = self._field()
            field.set_goal(self.q_goal)
            self._last_geodesic = field(self._q)
            self._geodesic_ok = bool(np.isfinite(self._last_geodesic))
        self._outcome = None
        return self._obs(state), self._info(state)

    def step(self, action):
        if self._outcome is not None:
            raise RuntimeError("call reset() first: no episode is running")
        action = np.asarray(action, float).reshape(3)
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or inf")
        b = self.backend
        self._target = np.clip(self._target + MAX_STEP * np.clip(action, -1.0, 1.0), b.lower, b.upper)

        before = self._progress_distance()
        state = b.step(self._target)
        self._joint_path += float(np.linalg.norm(state["q"] - self._q))
        self._tcp_path += float(np.linalg.norm(state["tcp"] - self._tcp))
        self._speed = (state["q"] - self._q) / S.CONTROL_DT
        self._q, self._tcp = state["q"], state["tcp"]
        self._steps += 1

        reward = PROGRESS * (before - self._progress_distance()) - STEP_COST
        if b.in_collision():
            self._outcome = "collision"
            reward -= COLLISION_COST
        elif np.max(np.abs(self.q_goal - self._q)) <= TOLERANCE:
            self._outcome = "success"
            reward += SUCCESS_REWARD
        elif self._steps >= MAX_STEPS:
            self._outcome = "timeout"
        terminated = self._outcome in ("success", "collision")
        return self._obs(state), float(reward), terminated, self._outcome == "timeout", self._info(state)

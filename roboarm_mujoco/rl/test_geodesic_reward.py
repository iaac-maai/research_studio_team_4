"""Checks for ReachEnv(reward="geodesic"). No training happens here.

The grid is made coarse (0.2 rad instead of 0.08) so the tests take seconds."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("scipy")
from gymnasium.utils.env_checker import check_env

from roboarm_mujoco.rl import arm_env, geodesic_reward
from roboarm_mujoco.rl.arm_env import ReachEnv
from roboarm_mujoco.rl.train_ppo import method_name

CLUTTERED = arm_env.EASY.with_name("cluttered.csv")


@pytest.fixture(autouse=True)
def coarse_grid(monkeypatch):
    monkeypatch.setattr(geodesic_reward, "GEODESIC_CELL", 0.2)


def test_straight_is_the_default_and_other_rewards_are_refused():
    assert ReachEnv(CLUTTERED).reward == "straight"
    with pytest.raises(ValueError, match="reward"):
        ReachEnv(CLUTTERED, reward="other")
    assert method_name(False, "geodesic") == "ppo_geodesic" and method_name(True) == "ppo_sensors"


def test_only_the_reward_changes():
    """Same tasks, observations, motion and outcomes; only the reward may differ."""
    straight, geo = ReachEnv(CLUTTERED), ReachEnv(CLUTTERED, reward="geodesic")
    check_env(geo, skip_render_check=True)
    rng = np.random.default_rng(0)
    differs = False
    for seed in range(5000, 5005):
        a, b = straight.reset(seed=seed), geo.reset(seed=seed)
        np.testing.assert_array_equal(a[0], b[0])
        for _ in range(60):
            action = rng.uniform(-1, 1, 3)
            sa, sb = straight.step(action), geo.step(action)
            np.testing.assert_array_equal(sa[0], sb[0])
            assert sa[2:4] == sb[2:4] and sa[4]["outcome"] == sb[4]["outcome"]
            differs |= sa[1] != sb[1]
            if sa[2] or sa[3]:
                break
    assert differs


def test_geodesic_distance_goes_around_obstacles():
    env = ReachEnv(CLUTTERED, reward="geodesic")
    ratios = []
    for seed in range(5000, 5020):
        env.reset(seed=seed)
        field = env._field()
        assert field(env.q_goal) == 0.0
        d = field(env.q_start)
        if np.isfinite(d):
            ratios.append(d / np.linalg.norm(env.q_goal - env.q_start))
    assert min(ratios) > 0.85            # never much shorter than the straight line (the heat method is approximate)
    assert max(ratios) > 2.0             # some tasks need a long way round


def test_progress_reward_uses_the_geodesic_distance():
    env = ReachEnv(CLUTTERED, reward="geodesic")
    for seed in range(5000, 5020):
        _, info = env.reset(seed=seed)
        if info["reward_distance"] == "geodesic":
            break
    field = env._field()
    before = field(env.backend.get_state()["q"])
    _, reward, terminated, _, info = env.step([0.5, -0.5, 0.5])
    after = field(env.backend.get_state()["q"])
    assert not terminated and np.isfinite(after)
    assert reward == pytest.approx(arm_env.PROGRESS * (before - after) - arm_env.STEP_COST)


def test_unconnected_start_uses_the_straight_line(monkeypatch):
    monkeypatch.setattr(geodesic_reward.GeodesicField, "__call__", lambda self, q: np.inf)
    straight, geo = ReachEnv(CLUTTERED), ReachEnv(CLUTTERED, reward="geodesic")
    _, info = geo.reset(seed=5000)
    straight.reset(seed=5000)
    assert info["reward_distance"] == "straight"
    assert geo.step([0.5, 0.5, 0.5])[1] == straight.step([0.5, 0.5, 0.5])[1]


def test_one_map_per_layout():
    files = [arm_env.EASY.with_name(f"{n}.csv") for n in ("default", "cluttered")]
    env = ReachEnv(files, reward="geodesic")
    for seed in range(10):
        env.reset(seed=seed)
    assert set(env._fields) == {str(f) for f in files}

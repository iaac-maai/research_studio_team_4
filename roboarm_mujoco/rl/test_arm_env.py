"""Checks for ReachEnv. No training happens here."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from roboarm_mujoco.rl import arm_env
from roboarm_mujoco.rl.arm_env import ReachEnv, sample_task
from roboarm_mujoco.rl.kinematic_backend import KinematicSim


@pytest.fixture
def env():
    return ReachEnv()


def near_home(env, offset):
    home = env.backend.home
    return {"q_start": home, "q_goal": home + offset}


def run(env, action, limit=1000):
    total = 0.0
    for _ in range(limit):
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return total, terminated, truncated, info
    raise AssertionError("the episode did not end")


def test_gymnasium_checker(env):
    check_env(env, skip_render_check=True)


def test_same_seed_same_task(env):
    _, a = env.reset(seed=1000)
    _, b = ReachEnv().reset(seed=1000)
    _, c = env.reset(seed=1001)
    np.testing.assert_array_equal(a["q_start"], b["q_start"])
    np.testing.assert_array_equal(a["q_goal"], b["q_goal"])
    assert not np.array_equal(a["q_goal"], c["q_goal"])


def test_rrt_can_get_the_same_task(env):
    _, info = env.reset(seed=1000)
    q_start, q_goal = sample_task(KinematicSim(str(arm_env.EASY)), np.random.default_rng(1000))
    np.testing.assert_array_equal(info["q_start"], q_start)
    np.testing.assert_array_equal(info["q_goal"], q_goal)


def test_sampled_poses_are_free(env):
    for seed in range(20):
        _, info = env.reset(seed=seed)
        for q in (info["q_start"], info["q_goal"]):
            assert arm_env.is_free(env.backend, q)


def test_success(env):
    _, info = env.reset(options=near_home(env, [0.2, 0.2, 0.2]))
    assert info["outcome"] is None
    total, terminated, truncated, info = run(env, [1, 1, 1])
    assert info["outcome"] == "success" and info["is_success"] and terminated and not truncated
    assert info["steps"] == 4                       # 0.16 rad done, 0.04 left
    assert info["joint_path_length_rad"] == pytest.approx(0.16 * np.sqrt(3))
    assert total == pytest.approx(0.16 * np.sqrt(3) - 4 * arm_env.STEP_COST + arm_env.SUCCESS_REWARD)
    assert 0 < info["final_tcp_error_m"] < 0.5


def test_timeout(env):
    env.reset(options=near_home(env, [0.2, 0.2, 0.2]))
    total, terminated, truncated, info = run(env, [0, 0, 0])
    assert info["outcome"] == "timeout" and truncated and not terminated
    assert info["steps"] == arm_env.MAX_STEPS
    assert total == pytest.approx(-arm_env.MAX_STEPS * arm_env.STEP_COST)


def test_collision(env):
    env.reset(options=near_home(env, [0.5, 0.5, 0.5]))
    total, terminated, truncated, info = run(env, [-1, 0, 0])    # swing down onto the right side
    assert info["outcome"] == "collision" and terminated and not truncated
    assert total < -arm_env.COLLISION_COST / 2


def test_goal_is_seen_clearly(env):
    obs, _ = env.reset(options=near_home(env, [0.05, -0.25, 0.8]))
    np.testing.assert_allclose(obs[3:6], [0.1, -0.5, 1.0], atol=1e-6)      # 0.8 rad is capped


def test_speed_is_limited(env):
    env.reset(options=near_home(env, [0.5, 0.5, 0.5]))
    obs, *_ = env.step([50.0, -50.0, 0.0])
    np.testing.assert_allclose(obs[6:9], [1, -1, 0], atol=1e-6)


def test_step_after_the_end_is_refused(env):
    env.reset(options=near_home(env, [0.2, 0.2, 0.2]))
    run(env, [1, 1, 1])
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0])


def test_bad_input_is_refused(env):
    with pytest.raises(ValueError):
        env.reset(options={"q_start": env.backend.home})
    with pytest.raises(ValueError):
        env.reset(options=near_home(env, [9.0, 0.0, 0.0]))
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step([np.nan, 0, 0])


@pytest.mark.parametrize("name", ["easy", "one_obstacle", "cluttered", "default", "narrow_passage", "cluttered_hard"])
def test_every_layout_gives_a_task(name):
    env = ReachEnv(arm_env.EASY.with_name(f"{name}.csv"))
    obs, _ = env.reset(seed=1000)
    assert obs.shape == (12,) and np.all(np.isfinite(obs))


# ------------------------------------------------------------ sensors and several layouts
def test_sensors_add_18_numbers_and_change_nothing_else():
    cluttered = arm_env.EASY.with_name("cluttered.csv")
    blind, seeing = ReachEnv(cluttered), ReachEnv(cluttered, sensors=True)
    check_env(seeing, skip_render_check=True)
    a, b = blind.reset(seed=5000), seeing.reset(seed=5000)
    np.testing.assert_array_equal(a[1]["q_goal"], b[1]["q_goal"])
    assert b[0].shape == (30,)
    np.testing.assert_array_equal(a[0], b[0][:12])
    np.testing.assert_array_equal(b[0][12:], seeing.backend.sense().ravel().astype(np.float32))
    a, b = blind.step([0.5, 0.5, 0.5]), seeing.step([0.5, 0.5, 0.5])
    np.testing.assert_array_equal(a[0], b[0][:12])
    assert a[1:4] == b[1:4]


def test_several_layouts_are_mixed_and_repeatable():
    files = [arm_env.EASY.with_name(f"{n}.csv") for n in ("easy", "one_obstacle", "cluttered")]
    def names():
        env = ReachEnv(files)
        out = [env.reset(seed=s)[1]["layout"] for s in range(30)]
        assert arm_env.is_free(env.backend, env.q_goal)
        return out
    a = names()
    assert a == names() and set(a) == {"easy", "one_obstacle", "cluttered"}
    with pytest.raises(ValueError):
        ReachEnv(files).reset(options={"q_start": [0, 0, 0], "q_goal": [0, 0, 0]})


def test_backend_without_sensors_is_refused():
    class Plain:
        def reset(self, **_):
            pass
    with pytest.raises(ValueError, match="sensors"):
        ReachEnv(backend=Plain(), sensors=True)

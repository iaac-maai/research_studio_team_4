"""Try ReachEnv with two simple rules. No training and no files written.

    python -m roboarm_mujoco.rl.try_env

"straight" turns every joint directly towards the goal; "random" moves randomly.
A trained policy should beat "random", and "straight" shows how many tasks need
no planning at all. Seeds 5000-5099 are used, not the evaluation seeds.
"""
import time
from collections import Counter

import numpy as np

from roboarm_mujoco.rl.arm_env import MAX_STEP, ReachEnv

SEEDS = range(5000, 5100)


def main():
    env = ReachEnv()
    for rule in ("straight", "random"):
        outcomes, steps, t0 = Counter(), 0, time.perf_counter()
        for seed in SEEDS:
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            done, q, info = False, env.q_start, None
            while not done:
                if rule == "random":
                    action = rng.uniform(-1, 1, 3)
                else:
                    left = env.q_goal - q
                    action = left / max(MAX_STEP, np.max(np.abs(left)))
                _, _, terminated, truncated, info = env.step(action)
                q = env.backend.get_state()["q"]
                done = terminated or truncated
            outcomes[info["outcome"]] += 1
            steps += info["steps"]
        speed = steps / (time.perf_counter() - t0)
        print(f"{rule:8s} {dict(outcomes)}  {speed:.0f} steps/s")


if __name__ == "__main__":
    main()

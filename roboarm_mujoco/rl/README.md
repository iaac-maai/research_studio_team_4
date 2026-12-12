# rl: reinforcement learning vs RRT-Connect

Owner: Karthik (RL person). This folder holds the RL experiments for the
planar arm. Other folders in `roboarm_mujoco/` belong to other team members.

Status: **no Gymnasium environment, training or results yet.** So far this
folder has the experiment protocol (draft) and the contract test.

## Files

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The experiment protocol: tasks, outcomes, seeds, layouts, metrics. **Draft**; section 7 lists open decisions. |
| [test_contract.py](test_contract.py) | Checks that every robot backend offers the agreed interface (methods, state keys, shapes, types, repeatability, all layouts). |

## Running

From the **repository root**:

```bash
python -m pytest -q roboarm_mujoco/rl/test_contract.py
```

On 2026-11-30 (Windows 11 laptop, Python 3.12.16, MuJoCo 3.17.0) this gave
16 passed for the MuJoCo `RobotSim` and 15 skipped. All skips are for the
kinematic adapter, which is not built yet. Who builds it is still to be
decided by the team.

`test_contract.py` also checks `reset(layout_csv=..., seed=...)`. The RL
environment needs both arguments. Making them part of the contract is a
**proposal to confirm with the team**.

## Extra packages

Besides `roboarm_mujoco/requirements.txt` (mujoco, numpy, pytest), the
RL code will need:

| Package | Used for | Version installed on the development laptop |
|---|---|---|
| gymnasium | the RL environment interface | 1.4.0 |
| stable-baselines3 | PPO (and SAC if chosen) | 2.9.2 |
| torch | neural networks used by stable-baselines3 | 2.15.0+cpu |

```bash
pip install gymnasium stable-baselines3 torch
```

The contract test itself needs none of these, only the packages in
`roboarm_mujoco/requirements.txt`. The versions above are what is
installed now. They will be pinned in the results files once training
starts, as `PROTOCOL.md` section 6 requires.

## Rules followed here

- Layouts are read only with `roboarm_mujoco.environments.layout.load_layout`.
- roboarm modules are imported through `roboarm_mujoco/paths.py`, never copied.
- The robot is used only through the agreed interface (`RobotSim` in `robot_api.py`).
- Results go to `rl/results/` with a timestamp in the file name, and existing files are never overwritten.

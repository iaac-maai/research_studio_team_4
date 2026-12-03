# Environments (layout CSVs)

Owner: environments person. This folder holds the 2D workspaces ("layouts")
that the MuJoCo robot (`roboarm_mujoco/`) and the RL code (`roboarm_mujoco/rl/`)
load, plus the one shared CSV reader.

Run everything from the **repository root**:

```bash
python -m roboarm_mujoco.environments.validate        # check every CSV here (exit code 1 on any problem)
python -m roboarm_mujoco.environments.draw_layouts    # write previews/*.png
python -m pytest -q roboarm_mujoco/environments       # automatic tests of the CSVs and the validator
```

![All layouts](previews/all_layouts.png)

---

## 1. Files

| File | What it is |
|---|---|
| [layout.py](layout.py) | `load_layout(path)`: the **only** CSV reader. Returns a list of dicts with keys `name, type, shape` (str) and `x, y, width, height` (float, metres). Robot and RL code must use it. |
| [validate.py](validate.py) | Checks every CSV against the rules in section 3. |
| [draw_layouts.py](draw_layouts.py) | Draws each CSV to `previews/<name>.png` and all of them to `previews/all_layouts.png`. |
| [test_layouts.py](test_layouts.py) | pytest: every CSV passes the validator, `default.csv` still matches `config.py`, and the validator catches each kind of mistake. |
| `*.csv` | The layouts (section 4). |
| `previews/` | Generated pictures; re-run `draw_layouts` after changing a CSV. |

```python
from roboarm_mujoco.environments.layout import load_layout
rows = load_layout("roboarm_mujoco/environments/easy.csv")
# [{'name': 'Table A', 'type': 'table', 'shape': 'box', 'x': -2.9, 'y': 0.45, 'width': 1.1, 'height': 0.9}, ...]
```

---

## 2. CSV format (agreed by the team)

Change it only after posting in the group chat.

```
name,type,shape,x,y,width,height
Table A,table,box,-2.90,0.45,1.10,0.90
Object,box,box,-2.90,1.05,0.30,0.30
```

- **Units:** metres.
- **Frame:** origin on the floor below the robot, x right, y up. In MuJoCo the arm moves in the x-z plane: **CSV y = MuJoCo z**.
- **x, y** are the **centre** of the shape (not a corner, unlike `roboarm/config.py`).
- **type:** `obstacle`, `table` or `box`.
  - Tables are named `Table A` (pick) and `Table B` (place), shape `box`, standing on the floor.
  - Exactly one `box` row, named `Object`. Put it **resting on Table A**: `y = table top + height / 2`.
- **shape:** `box` (rectangle) or `circle` (`width = height = diameter`; in MuJoCo a cylinder lying along y).
- Not in the CSV: the floor (always there in MuJoCo), the robot and its pedestal, and roboarm's side walls and ceiling (MuJoCo has none).

---

## 3. What `validate.py` checks

| # | Check | Detail |
|---|---|---|
| 1 | Format | exact columns, numbers readable, valid `type`/`shape`, sizes ≥ 0.01 m, circle `width = height`, unique names, no value above 20 (probably cm or mm, not m) |
| 2 | Required rows | exactly one `Object` (type box), one `Table A`, one `Table B` (type table, shape box, bottom at y = 0) |
| 3 | No overlaps | between any two rows, and with the robot pedestal. **Touching is allowed** (the box resting on its table) |
| 4 | Box on Table A | box bottom 0–5 cm above the table top, box fully over the table |
| 5 | Inside the workspace | x from −4.68 to 4.68 (inside roboarm's side walls), y from 0 to 6.0 (floor to ceiling) |
| 6 | Reach | the grasp pose and the approach pose (0.35 m higher) over Table A and Table B are within the arm's reach, gripper pointing down |
| 7 | Home pose | the arm at `HOME_CONFIG_DEG` with the gripper open (where `RobotSim` starts) touches no row. Uses roboarm's own `PlanarArm` and `CollisionChecker`; a circle is approximated by a 24-sided polygon drawn around it (slightly conservative) |

Robot sizes (base, link lengths, gripper, home pose, ceiling height) are read from `roboarm/config.py`, so the checks follow changes there.

**Limits of the validator.** Check 6 ignores obstacles and joint limits: passing it is **necessary, not sufficient**. Only a planner run shows that a layout can be solved (section 5).

---

## 4. Layouts

All layouts keep Table A, Table B and the box in the **same place** as `default`, so the pick and place poses stay reachable and only the obstacles change.

Difficulty below is measured by how many samples the built-in RRT-Connect planner needed (section 5). It may be different for RL.

| Layout | Obstacles | Purpose | Difficulty (RRT-Connect) |
|---|---|---|---|
| `easy.csv` | none | Baseline. Proposed **RL training layout** (`rl/PROTOCOL.md`, still to confirm). | very easy: direct path, 0 samples |
| `one_obstacle.csv` | one ball (0.9 m, centre at y = 3.10 m) on the left, where the arm swings over to Table A | Smallest step up: one obstacle forces a detour. | easy |
| `cluttered.csv` | 8 small pieces (boxes and circles) spread over the workspace | Many obstacles but wide gaps between them; tests many contacts rather than one tight squeeze. | easy–medium (**easier than `default` for RRT-Connect**) |
| `default.csv` | the current scene of `roboarm/config.py` | Same scene as the 2D simulator and as `scene.default_layout()`. | medium |
| `narrow_passage.csv` | a wall on each side with a window: 0.9 m gap on the left (y 2.05–2.95), 1.3 m on the right (y 1.70–3.00) | Narrow passages are the classic hard case for sampling planners. | hard |
| `cluttered_hard.csv` | 11 pieces, bigger and denser than `cluttered`, filling the upper region the arm crosses between A and B; the pick and place poses are kept free | Many obstacles that really constrain the swing from one side to the other. | hard (similar to `narrow_passage`, harder than `default`) |

Proposed held-out test layouts for RL: `one_obstacle`, `cluttered`, `default`, `narrow_passage`, `cluttered_hard` (to confirm with the RL person).

While designing `cluttered_hard`, a denser version (one more ball at (1.05, 4.20)) made RRT-Connect fail in 2 of 3 seeds within 15000 samples. That is too hard for a "solvable" layout, so it was not kept.

### How `default.csv` was converted from `roboarm/config.py`

- `config.py` gives rectangles as corners `(x0, y0, x1, y1)`. The CSV uses centre `((x0+x1)/2, (y0+y1)/2)` and size `(x1−x0, y1−y0)`.
- Tables go from the floor (y = 0) up to the station's `top`.
- **Centre stalactite:** a trapezoid in `config.py`, but the CSV has only rectangles and circles. It became a rectangle with the **same height and the same area** (average width 1.0 m, centre (0, 5.225)), matching `scene.default_layout()` in the robot code. It is narrower at the top and wider at the bottom than the original trapezoid.
- **Box:** resting on Table A (`y = 0.90 + 0.15 = 1.05`), as in `scene.default_layout()`. roboarm leaves a 2 cm gap (`OBJECT_REST_GAP`); in MuJoCo the box would fall that 2 cm at the start.
- Checked: loading `default.csv` with the robot code's reader gives exactly the same rows as `scene.default_layout()` (on the robot-mujoco branch, 2026-11-29).

---

## 5. Solvability check (quick check, not an experiment)

On 2026-11-29 each layout was planned once per seed with the robot person's `TaskPlanner` (full pick-and-place plan, **planning only, no physics execution**) on a temporary copy of the `robot-mujoco` branch.

Configuration: built-in RRT-Connect, `MAX_ITERATIONS = 15000`, `RRT_STEP_SIZE = 0.30 rad`, `SHORTCUT_ITERATIONS = 400`, seeds 0, 1, 2, macOS, Python 3.12, MuJoCo 3.9.0. Results were printed, not saved to a file.

| Layout | Plan found (seeds 0/1/2) | Samples | Planning time (s) | Joint path (rad) |
|---|---|---|---|---|
| easy | 3/3 | 0 / 0 / 0 | 0.34 / 0.35 / 0.34 | 10.94 / 10.94 / 10.94 |
| one_obstacle | 3/3 | 695 / 1418 / 706 | 1.53 / 1.88 / 1.48 | 15.31 / 15.32 / 16.13 |
| cluttered | 3/3 | 1019 / 1379 / 1472 | 1.79 / 1.94 / 2.04 | 16.99 / 14.99 / 15.52 |
| default | 3/3 | 4590 / 6921 / 5480 | 2.26 / 3.12 / 2.68 | 24.04 / 25.98 / 24.50 |
| narrow_passage | 3/3 | 5036 / 7933 / 6026 | 3.27 / 3.29 / 3.21 | 21.33 / 22.91 / 23.48 |
| cluttered_hard | 3/3 | 7527 / 4679 / 6234 | 2.57 / 2.91 / 3.56 | 25.38 / 23.11 / 22.34 |

`one_obstacle` row re-measured on 2026-12-02 after moving the ball from y = 2.90 to 3.10 m: at 2.90 m the 2D simulator in `roboarm/` (capsules and margins differ from MuJoCo's) found no grasp pose at Table A for any seed; at 3.10 m it plans 10/10 (seeds 1-10) and MuJoCo 3/3.

Only 3 seeds: this shows that each layout **can** be solved and gives a rough order of difficulty. It is not a benchmark. The physical execution (grasp holding, box slip) was not tested.

---

## 6. Adding a new layout

1. Copy `easy.csv` and add `obstacle` rows (keep the tables and the box unless you mean to move them).
2. `python -m roboarm_mujoco.environments.validate your_file.csv` (this also checks the home pose).
3. `python -m roboarm_mujoco.environments.draw_layouts your_file.csv` and look at `previews/your_file.png`. The orange arm is the **home pose**.
4. Try a plan with the robot code (`python -m roboarm_mujoco.main --layout roboarm_mujoco/environments/your_file.csv`) before using the layout in experiments.
5. Add a row to the table in section 4 and run `python -m pytest -q roboarm_mujoco/environments`.

---

## 7. Dependencies

- `layout.py`: Python standard library only.
- `validate.py`: numpy, plus `roboarm/config.py`, `robot.py`, `collision.py` and `geometry.py` (imported, not copied).
- `test_layouts.py`: pytest.
- `draw_layouts.py`: **matplotlib** (not in `roboarm_mujoco/requirements.txt`; install with `pip install matplotlib`).

## 8. Open points

- Training and held-out layouts for RL are a proposal until confirmed in `rl/PROTOCOL.md`.
- The home-pose check uses roboarm's capsule model, not MuJoCo's geometry. The two agree on every case tried, but they are different models.

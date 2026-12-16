# roboarm: 2D robotic arm motion planning (RRT-Connect pick and place)

An interactive simulator in which a fixed three-joint arm picks up a box at **A**, carries it through a narrow passage between obstacles and places it at **B**. It uses classical motion planning with no machine learning. We built it to learn how classical planners work before we compare them with reinforcement learning.

![Planned pick-and-place motion with the two RRT-Connect search trees](docs/plan_with_rrt_trees.png)

*After pressing Plan. Thin blue and orange lines show the two search trees that RRT-Connect grew, drawn at the gripper position of each tree node. The grey line is the raw path the planner found. The magenta and green lines are the smoothed path of the tool (without and with the box). The faint orange "skeletons" are snapshots of the whole arm along the motion.*

---

## 1. Quick start

```bash
cd roboarm
pip install -r requirements.txt     # numpy, pygame, scipy, pytest
python main.py                      # opens the simulator
python -m pytest -q                 # 43 tests, about 20 s
```

In the window, press **Plan path** (P), then **Start** (Space). After the box reaches B, press **Plan** again and the arm carries it back.

| Control | What it does |
|---|---|
| **Plan path** `P` | Plans the full pick-and-place from the arm's current pose. Planning runs in the background; `Esc` cancels it. If planning fails (e.g. links too short), the arm still *tries*: it moves straight toward the object with no obstacle avoidance, stops at the first collision (red impact mark, "Oops! Crashed into ...") or as close as it can reach ("Oops! Can't reach ..."), then returns to where it started. Turn off with `SHOW_FAILED_ATTEMPT` in config.py. |
| **Start / Pause** `Space` | Plays or pauses the planned motion. |
| **Reset** `R` | Arm back home, box back on table A. |
| **Regenerate** `N` | Random obstacle layout. Each candidate is checked by actually planning it, so you only ever get a solvable layout. |
| **Default layout** `D` | Restores the original obstacles. |
| **Trajectory** `T` / **RRT tree** `Y` / **Ghost arms** `O` | Show or hide the tool path, the search trees and the arm snapshots. |
| **Collisions** `C` | Draws the collision shapes, the closest obstacle and its distance, and names of colliding parts. |
| **C-space** `K` | Small plot of the configuration space (see section 4). `V` switches which pair of joints it shows (q1-q2, q1-q3, q2-q3). |
| **IK compare** `I` | How the several IK postures at a station are used. Off (default): RRT-Connect gets all of them as goals and keeps whichever it reaches first. On: each posture is planned separately, scored (joint-space length, times a penalty if the motion passes near a singularity) and the cheapest is kept; a table shows every posture, including ones rejected before planning. Slower: one planning query per posture. |
| **Singularity** `L` | Ring around the elbow: green = well conditioned, orange = getting close, red = near singular (elbow almost straight or folded). The value (`|sin q2|` for three joints) is also shown in the bottom read-out. |
| **Smoothing** `S` | Turns path shortcutting on or off for the next plan. Compare the raw and smoothed path lengths. |
| **Store goal** `G` / **Plan to goal** `J` | Stage C mode: store the current pose, move the arm, then plan a motion back to the stored pose. |
| Mouse drag | Drag any blue obstacle. The plan becomes invalid; press Plan to replan, even mid-task while the arm holds the box. |
| `1`–`9`, `↑` `↓` | Select a joint. `←` `→` rotate it (hold Shift for faster). The arm turns red where it collides. |
| Sliders | Animation speed, length of each link, maximum planning iterations. |
| **Person** `W` | Adds or removes a moving person who walks between the robot and station B (see section 11, *A moving person*). The person turns red on contact; the read-out counts the contact time, and how much of it happened while the arm was moving. |
| **React** `M` | How the arm reacts to the person: `none` (ignore), `stop` (wait while the person is close) or `replan` (check the path every 0.5 s and replan around the person). The dashed outline shows the separation the arm tries to keep. |
| `+` `-`, `H` | Animation speed, help overlay. |

Useful command-line options:

```bash
python main.py --seed 3                    # repeatable random choices
python main.py --planner ompl              # use the OMPL library instead (pip install ompl)
python main.py --plan --run --time 12 --show cspace,collision --screenshot shot.png   # render a PNG without a window
python benchmark.py --runs 20              # statistics over many plans, no graphics
python main.py --human random --policy replan   # start with a moving person and choose the reaction
python human_demo.py --policy replan       # record the person + arm as results/human_demo.gif (needs Pillow)
python human_benchmark.py --runs 10        # compare none / stop / replan on the same plans and person motions
python human_benchmark.py --margin-mode speed   # same, with a separation that grows with the person's speed
python human_benchmark.py --margin-mode directional   # same, separation swept ahead of the walking person
python prediction_eval.py --pattern walk   # how well each model predicts the person's motion
python main.py --human random --mover cart --policy replan   # a person AND a moving cart (key X toggles the cart)
python human_benchmark.py --person none --mover cart --mover-pattern random   # only the cart
python results_stats.py "results/human_benchmark_yields_patience3_*.csv" --paired   # 95 % intervals, paired tests
```

Every adjustable number (sizes, joint limits, obstacle layout, planner settings, colours) is in [config.py](config.py).

---

## 2. What each file does

| File | Role |
|---|---|
| [main.py](main.py) | Entry point. Opens the window, reads the mouse and keyboard, builds the buttons and sliders, runs the frame loop. |
| [config.py](config.py) | All parameters in one place: robot geometry, joint limits, obstacles, planner settings, animation speed, colours. |
| [robot.py](robot.py) | The arm itself. **Forward kinematics** (joint angles → positions), joint limits, gripper geometry, **inverse kinematics** (position → joint angles), straight-line tool motions. Works for any number of joints. |
| [environment.py](environment.py) | The workspace: floor, ceiling, walls, tables A and B, the pedestal, the movable obstacles and the box. Handles dragging and random regeneration. |
| [human.py](human.py) | A **moving person**: body shape (capsule) and simulated walking trajectories over time (regular or irregular, seeded). |
| [human_aware.py](human_aware.py) | How the arm **reacts** to the person while executing a plan: ignore, stop when close, or replan around them. |
| [human_benchmark.py](human_benchmark.py) | Compares those reactions over many seeds (success, time, minimum distance, contacts, stops, replans). |
| [human_demo.py](human_demo.py) | Records the moving person and the arm as an animated GIF (or PNG frames) without a window. |
| [prediction.py](prediction.py) | **Predicting movement with formulas.** A simulated sensor (10 readings/s, 3 cm noise, past only) and models that guess where something will be next, each with a safety zone: snapshot, constant velocity, slowing, Kalman filter, reachable set. Plain-language guide: [docs/prediction.md](docs/prediction.md). |
| [prediction_eval.py](prediction_eval.py) | Scores each prediction model against the true future (error, coverage of the safety zone, zone width) over many seeds. Writes a CSV to `results/`. |
| [moving_goal.py](moving_goal.py) | A **moving target**: the drop point slides like a tray on a conveyor while the arm carries the box to it. Compares planners, and (`--aims now,predicted`) aiming at where the tray is now vs. where it is predicted to be. |
| [catch_demo.py](catch_demo.py) | GIF of the moving-target task, "aim now" and "aim predicted" side by side; `--export-json` saves the data to draw elsewhere. |
| [learned_prediction.py](learned_prediction.py) | **A small trained AI** (ridge regression, NumPy only) that learns from examples to predict left/right motion 0.5–2 s ahead, and compares itself with the formulas on unseen seeds. Saves the learned weights as JSON. |
| [learned_demo.py](learned_demo.py) | Loads that trained model, prints its predictions next to what really happened, and draws a GIF. |
| [topview_prediction.py](topview_prediction.py) | **The AI demo seen from above**: a construction worker walks (straight or turning) and the trained model predicts their next 2 s. Trains, tests on 200 unseen walks, and draws single GIFs and 16:9 slide grids. Separate from the arm simulation. Guide for non-coders: [docs/ai_prediction.md](docs/ai_prediction.md). |
| [geometry.py](geometry.py) | Basic 2D maths: distance between segments, point-in-polygon test, rectangles. Vectorised with NumPy so thousands of checks run at once. |
| [collision.py](collision.py) | `CollisionChecker`. Is a pose collision-free? Is a whole motion between two poses collision-free? How far is the robot from the nearest obstacle? |
| [planner.py](planner.py) | **RRT-Connect** and path **shortcutting**. Knows nothing about robots: it only asks the collision checker "is this pose valid?" and "is this motion valid?". |
| [pick_place.py](pick_place.py) | Turns "move the box from A to B" into a sequence of motions: reach above A, descend, grasp, lift, carry, descend, release, lift, return home. |
| [simulation.py](simulation.py) | The live state: current pose, attached box, current plan, the animation, background planning, and invalidating a plan when something changes. |
| [render.py](render.py) | All drawing: robot, obstacles, paths, trees, ghost arms, collision view, C-space plot, panel. |
| [ui.py](ui.py) | Minimal button and slider widgets. |
| [metrics.py](metrics.py) | Path lengths and clearances. Appends every plan to `results/metrics_log.csv`. |
| [benchmark.py](benchmark.py) | Runs the task many times without graphics and prints statistics. This is the tool for comparing planners, or later an RL policy. |
| [ompl_backend.py](ompl_backend.py) | Optional adapter that runs the same planning problems with the OMPL library. |
| [geodesic.py](geodesic.py) | Grid **shortest-path planner** in joint space: Crane's heat method or Dijkstra, same interface as RRT-Connect. |
| [tests/](tests/) | Automated checks, one file per development stage (kinematics, collision, planner, pick-and-place, simulation, OMPL). |

The flow of one "Plan path" click:

```
main.py ─► simulation.request_plan()            (background thread, on copies of robot + scene)
              └─► pick_place.TaskPlanner
                    ├─ robot.ik_solutions()      where must the joints be to grasp at A / place at B?
                    ├─ robot.cartesian_line()    straight vertical approach and retreat
                    ├─ planner.RRTConnect.plan() free-space motions (uses collision.CollisionChecker)
                    ├─ planner.shortcut_path()   smoothing
                    └─ metrics.trajectory_metrics()
         ◄── TaskPlan (list of Moves + gripper actions) ──► simulation.update() animates it
```

---

## 3. Forward kinematics: from joint angles to positions

A configuration of the robot is just its list of joint angles, **q = (q1, q2, q3)**. In this simulator:

- **q1** is the angle of link 1, measured from the horizontal;
- **q2** and **q3** are *relative*: how much each link turns relative to the previous one, like an elbow and a wrist.

Forward kinematics (FK) answers: *given the angles, where is every part of the arm?* You walk along the chain and add one link at a time:

```
θ1 = q1                 θ2 = q1 + q2               θ3 = q1 + q2 + q3       (absolute link angles)
elbow  = base  + L1·(cos θ1, sin θ1)
wrist  = elbow + L2·(cos θ2, sin θ2)
flange = wrist + L3·(cos θ3, sin θ3)
```

The gripper is fixed to the flange, so the **tool centre point** (TCP, the point between the fingers) lies a further 0.26 m along the same direction, and the gripper's angle is θ3. FK always has exactly one answer and is cheap to compute. See `PlanarArm.forward_kinematics` in [robot.py](robot.py).

## 4. Inverse kinematics: from a desired gripper pose to joint angles

Inverse kinematics (IK) is the reverse question: *I want the gripper at point A, pointing straight down; which joint angles achieve that?* This is harder:

- **Several answers** may exist, for example "elbow up" and "elbow down", which reach the same point with very different arm shapes.
- **No answer** may exist if the point is out of reach or needs angles beyond the joint limits.
- Some answers are **unusable** because that arm shape hits an obstacle.

The solver (`PlanarArm.solve_ik`) is iterative (*damped least squares*). It starts from a guess and repeatedly asks "if I nudge each joint slightly, how does the gripper move?" (the Jacobian matrix), then nudges the joints to reduce the error. Starting from about 40 random guesses (`ik_solutions`) finds the different solution families. The task planner keeps only solutions that are collision-free *and* allow a straight vertical approach to the box.

We simplified the task with a **fixed grasp orientation**: the gripper always points straight down at A and B (`GRASP_ANGLE_DEG`). Three joints for three requirements (x, y, angle) means a finite number of solutions.

## 5. Configuration space (C-space)

Imagine a 3D "room" whose three axes are the angles q1, q2 and q3. Every point in that room is **one complete pose of the robot**. This room is the *configuration space*.

- A pose where the arm touches an obstacle is a forbidden point. All forbidden points together form the **C-obstacles**. These are shapes in angle space, and they look nothing like the physical obstacles: one rectangular beam becomes a large, curved, twisted region.
- A **motion** of the robot is a **line** through C-space. A collision-free motion is a line that never enters a C-obstacle.

So "move the arm around obstacles" becomes "find a line through a 3D room with weird walls". That is the trick behind all classical planners. The planner moves a single point, so it never has to think about the arm's shape.

![Carrying the box: collision view and C-space plot](docs/carrying_with_cspace.png)

The **C-space** plot (top right, key `K`) is a 2D slice of that room: horizontal = q1, vertical = q2, with q3 fixed at its current value. Dark areas are C-obstacles, the orange dot is the current pose, the coloured curves are the planned motions. With the default layout only about **15 % of C-space is free**, and the free part near A connects to the free part near B only through thin corridors. That is the "narrow passage" in robotics terms.

## 6. How RRT-Connect finds a path

RRT means *Rapidly-exploring Random Tree*. RRT-Connect (Kuffner & LaValle, 2000) grows **two** trees of poses in C-space, one from the start and one from the goal, and tries to join them:

1. **Sample** a random pose `q_rand` anywhere within the joint limits.
2. **Extend** tree A: find its node closest to `q_rand` and take one small step (0.3 rad) towards it. If that short motion is collision-free, add the new pose to the tree.
3. **Connect** tree B: from its node closest to that new pose, keep stepping towards it until it either **reaches** it or hits an obstacle.
4. If it reached it, the two trees touch. Follow the parent links back to both roots and you have the path.
5. Otherwise **swap** the roles of the trees and repeat.

Random sampling makes the trees spread quickly into unexplored space. The greedy "connect" step makes them meet quickly once a straight line between them is free. The method is **probabilistically complete**: if a path exists, the chance of finding it approaches 100 % as iterations increase. It does **not** find the shortest path.

Two practical additions:

- **Several goals.** IK usually gives more than one valid grasp pose. All of them become roots of the goal tree, and the planner uses whichever it reaches first.
- **Shortcutting** (`shortcut_path`). The raw RRT path zig-zags. We repeatedly pick two random points on the path and, if the straight motion between them is collision-free, skip everything in between. In the default task this cuts the joint-space length by roughly 30 % (e.g. 30.9 → 22.2 rad).

The pick-and-place task runs **three** RRT-Connect queries (to A, A→B, back home). Between them are straight vertical approach and retreat motions computed with IK, as a real robot would do to avoid knocking the box sideways.

## 7. How collisions are detected

- **Robot model.** Each link, the palm and the two fingers are **capsules**: a line segment with a thickness, like a sausage. The carried box is its four edges.
- **Obstacles** are **convex polygons** (rectangles and the trapezoid). A capsule hits a polygon if the distance between the capsule's centre line and the polygon is less than its radius plus a **safety margin**. The distance is zero when the line crosses an edge or has an end inside the polygon; otherwise it is the smallest distance to any edge.
- **Self-collision.** Parts that are not directly connected must not touch either, e.g. link 1 versus the gripper. The last link, the gripper and a held box are one rigid piece, so they are not tested against each other.
- **Every link is checked**, not just the gripper. The tests put a small block on each link in turn to prove it.
- **Motions, not just poses.** A motion between two poses is checked at many intermediate poses, spaced so that **no point of the robot moves more than 3 cm** between two checks (`COLLISION_STEP`). This is a standard approximation: an obstacle thinner than about 3 cm could, in principle, slip between two checks. All obstacles here are much thicker.
- **Two margins.** Free-space motions (transit, carry) must keep **5 cm** away from everything (`PLANNING_MARGIN`). The deliberate approach to the table uses **1 cm** (`SAFETY_MARGIN`), because the fingers have to go close to the box and the table.
- **Speed.** A cheap bounding-box test first discards part–obstacle pairs that are far apart (the "broad phase" used in game physics). Exact distances are computed only for nearby pairs. One pose takes about 8 µs, and a full plan does about 100,000 pose checks.

## 8. Why the gripper's shortest path is often impossible for the whole robot

The straight line from A to B *for the gripper* (or any short curve) says nothing about the rest of the arm. In this scene:

- The gripper path may be free, while the **elbow or forearm** passes through a beam or pillar. The arm's *shape* along the way matters, not only where its tip goes.
- A tool path that looks short can require a **large joint motion**. Near the edge of reach a tiny tool movement may need a big swing of the shoulder (q1). The planner measures cost in joint space, the space the motors actually move in.
- To get the arm out of the narrow window above A, it often has to **fold first and unfold later**. In the screenshots the tool path (magenta and green) rises and loops while the ghost arms show the links squeezing through the gaps.
- Even the simplest joint-space path, a straight line in C-space from the grasp pose at A to the place pose at B, collides here. The test `test_direct_motion_is_blocked` checks this. That is why a planner is needed at all.

Compare the panel's **"Joint-space length"** (rad) with **"Tool (TCP) path"** (m), and toggle **Ghost arms** to see whole-arm motion against tool motion.

## 9. Metrics

Shown in the panel after every plan and appended to `results/metrics_log.csv`:

| Metric | Meaning |
|---|---|
| Result | Success or failure (with a plain-language reason in the status bar). |
| Planning time | Wall-clock time for the whole task (IK + RRT + smoothing). The RRT share is in brackets. |
| Samples / tree nodes | Random samples drawn and poses stored in the trees: how much searching was needed. |
| Collision checks | Number of poses tested. The most implementation-independent measure of planning effort. |
| Joint-space length | Sum of joint rotations along the final path (rad). "raw" is before smoothing. |
| Tool (TCP) path | Distance travelled by the point between the fingers (m). |
| Clearance free / min | Closest approach to any obstacle during free-space motions, and over the whole task (the latter includes lifting the box off the table, 2 cm). |

Baseline on the default layout (`python benchmark.py --runs 20`, MacBook, built-in planner): **20/20 successes**, planning time **2.2 ± 0.25 s**, joint-space length **26.1 ± 1.8 rad**, tool path **22.7 ± 1.5 m**, free-space clearance **≥ 0.05 m**. On *unverified* random layouts (`--random-layouts`) about half are solvable. Many jittered layouts genuinely block the passage, which is why the app's Regenerate button only accepts layouts it has verified by planning.

---

## 10. What this simulation does NOT represent

- **No physics.** It is purely kinematic: no mass, gravity, inertia, motor torque, friction or contact forces. The arm moves at a constant joint-space speed and could never fall or sag.
- **No timing or dynamics limits.** A real controller respects velocity, acceleration and jerk limits and turns the path into a smooth *trajectory over time* (time-parameterisation). Here the path is followed at constant speed, with corners.
- **Perfect grasp.** The box attaches rigidly the moment the fingers close; it cannot slip or be pushed. Real grasping is a research field of its own.
- **Perfect knowledge.** The robot knows every obstacle exactly. There are no sensors, cameras, noise or calibration errors, and no moving obstacles. (A simulated moving person can be added, see section 11; the robot then sees the person's exact position, with no sensor noise.)
- **2D only.** Real arms have 6–7 joints in 3D, so the C-space has 6–7 dimensions. The ideas are identical; the numbers are larger and the visualisation is impossible.
- **Simplified geometry.** Capsules and convex polygons instead of meshes. Motions are checked at 3 cm resolution, not continuously.
- **No safety system.** Real robots near people have speed and separation monitoring, force limits and emergency stops.
- **Orientation of the carried box is free** during transport (it may tilt). Keeping it upright, as with liquids, would need a *constrained* planner.

---

## 11. Next steps

### OMPL (and later MoveIt 2)

The planner is already swappable. Both planners follow the same interface: `plan(start, goals, problem)`, where `problem` offers only `is_valid(q)` and `edge_valid(qa, qb)`. [ompl_backend.py](ompl_backend.py) wraps **OMPL**, the planning library behind MoveIt 2, which now installs with pip and **without ROS**:

```bash
pip install ompl                          # wheels for macOS arm64 / Linux, Python 3.10+
python main.py --planner ompl             # OMPL's RRTConnect on exactly the same problem
python main.py --planner ompl --ompl-algorithm PRM        # or RRT, KPIECE1, BITstar, RRTstar ...
python benchmark.py --planner ompl --ompl-algorithm BITstar --runs 20
```

The adapter registers our collision checker as OMPL's validity checker and motion validator, so comparisons are fair: same robot, same scene, same margins. Optimising planners such as RRT\* or BIT\* trade planning time for shorter paths, which is easy to see in the benchmark CSV. (On exit, the OMPL 2.0 wheel may print harmless "nanobind: leaked …" messages.)

MoveIt 2 adds what this project leaves out: 3D meshes, a real robot description (URDF), time-parameterised trajectories and execution on hardware. The concepts in this README transfer directly.

### Shortest paths on a grid: the heat method (Crane) and Dijkstra

[geodesic.py](geodesic.py) is a third planner with the same interface (`--planner geodesic_heat` or `geodesic_dijkstra` in `benchmark.py`). It covers the joint space with a grid (cell `GEODESIC_CELL_RAD` = 0.08 rad, 40 × 66 × 66 cells for this arm). It asks the same collision checker which cells are free, builds a "distance to the goal" map over the free cells and walks downhill on it from the start.

- **Heat method** (Crane, Weischedel & Wardetzky 2013). Let heat spread from the goal for a short time, keep only the direction it came from, then find the distance whose gradient matches that direction. This takes two sparse linear solves.
- **Dijkstra.** The exact shortest path on the grid graph (26 neighbours per cell). It is the reference, and it answers "why heat and not Dijkstra?".

**Making the comparison fair.** Both planners use the same robot, scene, safety margins, IK goals and shortcutting (`TaskPlanner`) as RRT-Connect, and the same continuous edge check on the final path. A shortest path runs along the edge of the safety margin. Two neighbouring free cells can therefore each be just outside it while the straight step between them dips inside; we saw a finger go 3 cm into a beam. Grid cells therefore need extra clearance: the planner tries +0.02, +0.05 and +0.10 m (`GEODESIC_EXTRA_MARGINS`) and keeps the first that gives a valid path. Every attempt counts in the planning time. This makes geodesic paths slightly longer, so the comparison is conservative. On simple cases with a known answer, the heat distance is within 4 % (2D) and 6 % (3D) of the true distance on average, and Dijkstra within 5 % and 8 % (tests/test_geodesic.py).

**Results.** These are the pick-and-place task metrics (all free-space motions, after shortcutting), computed with `benchmark.py --seed 0`, so the scenes are identical across planners. Run on a MacBook on 2026-12-03, with the three planners in parallel (wall times are inflated alike). Success is k/n with a 95 % Wilson interval; lengths are means over successful runs.

| scene | planner | success | joint path (rad) | tool path (m) | free-space clearance (m) | planning time (s) |
|---|---|---|---|---|---|---|
| default, 10 runs | RRT-Connect | 10/10 | 26.4 | 22.7 | 0.050 | 3.5 |
| default, 10 runs | heat | 10/10 | 21.8 | 20.3 | 0.050 | 11.3 (grid 9.2, map 0.9) |
| default, 10 runs | Dijkstra | 10/10 | 20.8 | 20.8 | 0.050 | 11.8 (grid 10.5, map 0.07) |
| 30 random layouts | RRT-Connect | 16/30 (36–70 %) | 22.1 | 23.2 | 0.040 | 3.3 |
| 30 random layouts | heat | 13/30 (27–61 %) | 19.5 | 22.5 | 0.041 | 10.7 (grid 8.3, map 1.4) |
| 30 random layouts | Dijkstra | 10/30 (19–51 %) | 18.5 | 22.8 | 0.042 | 11.5 (grid 10.3, map 0.08) |

- **Shorter joint paths.** On the scenes that both solved, the heat path / RRT path ratio is 0.83 on the default scene (shorter in 10/10, 95 % bootstrap CI 0.79–0.87). On the random layouts it is 0.91 (shorter in 11/13, CI 0.86–0.95). Dijkstra gives 0.79 and 0.88. The tool (gripper) path gains less: 2–10 %.
- **Less robust.** 14 of the 30 random layouts have no collision-free grasp or place pose, so no planner can solve them. Of the rest, RRT-Connect solved 3 that heat did not and 6 that Dijkstra did not, and the geodesic planners solved none that RRT missed. On the grid, narrow passages close up ("start not connected", 4 cases), and some steps still cut the margin even with +0.10 m.
- **Where the time goes.** About 80 % of it is mapping free space (one collision check per cell, about 1.8 s per grid, rebuilt for every motion and every extra-margin attempt). The distance map itself takes about 0.2 s per query with heat and about 0.015 s with Dijkstra.
- **Heat versus Dijkstra.** In this setting Dijkstra is both faster and slightly shorter than our heat implementation. The heat method's strengths are not used yet: reusing a factorised matrix for many goals (a moving target), and smooth distance on curved surfaces.
- **Limits.** The grid has (range / cell)^n cells. That is fine for this 3-joint arm and impossible at a useful resolution for the 6 joints of a UR10e. A coarser 0.1 rad grid fails on the default scene.

So the grid planners are best used as a **near-optimal reference** for RRT path quality on this arm, not as a replacement. Next to test: a moving goal (only the distance map changes, not the grid) and a smaller cell near obstacles. CSVs: `results/benchmark_{rrt_connect,geodesic_heat,geodesic_dijkstra}_{default10,random30}_20261203_102549.csv`.

### A moving person (human-aware motion planning)

Every obstacle above is static, so RRT-Connect plans once and the arm follows the path. A worker on site moves, and not always predictably: a path that was safe a second ago may not be now. [human.py](human.py) adds that person as a **moving obstacle**. The plan is still made for the static scene; [human_aware.py](human_aware.py) decides how the arm reacts to the person while it follows that plan (see *Reacting to the person* below).

- **Body:** in this side view, a vertical capsule standing on the floor (1.80 m tall, 0.50 m wide, `HUMAN_*` in config.py). For the collision checker it is a convex polygon whose corners lie on the capsule, so `collision.py` is unchanged. The person is assumed to be in the arm's plane; overlapping the drawing of a table or pillar just means "standing beside it".
- **Motion:** a `Trajectory` is a list of timed waypoints `(t, x)`, walked in straight lines at constant speed and repeated in a loop. Two generators: `back_and_forth` (regular patrol with pauses) and `random_walk` (random targets, random speeds 0.3–1.4 m/s, random stops; repeatable with a seed).
- **Time:** `Environment.time` (s) and `Environment.humans`. `collision_polygons()` includes each person *as they are at `env.time`*, so a `CollisionChecker` built at time t sees a **snapshot**. `Human.position / velocity / speed / polygon / occupied_interval(t0, t1)` give what later steps need (prediction, speed-dependent margins).
- **In the app:** the person keeps walking even while the arm is idle or paused. The initial plan is made on `env.without_humans()`, and the read-out shows the time and the accumulated **contact time**. `human_demo.py` records this as a GIF.
- **Where the person walks:** `HUMAN_REGION = (0.75, 2.3)`, between the robot's pedestal and table B. In this side view the arm reaches over that corridor at about 2 m height to place the box on B, so the person is often right under the arm.

#### Reacting to the person (`human_aware.py`)

Three policies, chosen with `M` in the app, `--policy` on the command line or `HUMAN_POLICY` in config.py:

| Policy | What the arm does |
|---|---|
| `none` | Follows the plan and ignores the person. |
| `stop` | Baseline. Stops when the gap to the person is below `STOP_DISTANCE`, resumes when it is above `RESUME_DISTANCE` (0.2 m more, so it does not flicker on and off at the threshold). |
| `replan` | Every `REPLAN_PERIOD` (0.5 s), and at the start of each motion, checks whether the **rest of the current motion** keeps `HUMAN_MARGIN` from the person *where the person is now*. If not, and the motion is a free-space one (transit or carry), RRT-Connect plans again from the current pose to the end of that motion with the person, inflated by `HUMAN_MARGIN`, as an obstacle. If there is no such path (the person stands where the arm has to go, or the motion is a straight vertical approach that cannot detour) the arm waits and tries again at the next check. |

**Separation that grows with the person's speed.** `HUMAN_MARGIN`, `STOP_DISTANCE` and `RESUME_DISTANCE` are base values. With `HUMAN_MARGIN_MODE = "fixed"` (default) they are used as they are. With `"speed"` (`--margin-mode speed` in `human_benchmark.py` and `human_demo.py`), each becomes `base + person speed × HUMAN_REACTION_TIME` (0.5 s, the check period), capped at `HUMAN_MARGIN_MAX` (1.0 m): the distance the person can walk before the robot looks again. This is a simplified form of ISO/TS 15066 speed and separation monitoring; the robot's own stopping distance is not included. Example: standing 0.2 m, walking at 1 m/s 0.7 m, at 1.4 m/s 0.9 m. The margin is the same in every direction (`human_aware.safety_margin`). The dashed outline in the app shows it.

**Directional separation.** With `"directional"` (`--margin-mode directional`), the person keeps the base separation all around, and in addition the body is **swept ahead**, in the direction they walk, by `velocity × HUMAN_REACTION_TIME`: the area the body covers if it keeps walking for 0.5 s (a "swept volume"). Nothing extra is added behind the person. Same cap (`HUMAN_MARGIN_MAX`). It uses only the person's **current velocity**, what a sensor would measure, never the future trajectory the simulator knows. It assumes the person does not turn back within 0.5 s. `human_aware.forward_extension` gives the sweep, `Human.polygon_swept` / `Human.clearance_swept` the shape and the exact distance to it.

Simplifications to keep in mind: the replanner sees a **snapshot** of the person, with no prediction of where they are going; simulated time stops while RRT-Connect runs (its real computing time is measured and reported, not charged to the robot); and the simulated person does **not** avoid the robot, so they can walk into an arm that is waiting. For that reason contact is split into contact **while the arm moves** (what speed and separation monitoring in ISO/TS 15066 forbids) and contact with a **stopped** arm.

`python human_benchmark.py` runs every policy on the same static plan (planner seed k) and the same person motion (random walk, seed k), k = 1…10, simulation step 1/30 s, animation speed 1×, timeout 90 s. Results with the default separation of 0.2 m, and with 0.3 m (`--distance 0.3`), on the cloud machine used for development:

Separation 0.2 m (default):

| policy | success | task time (s, successful runs) | min gap (m) | runs with contact while moving | contact while moving (s) | contact, arm stopped (s) | stops | waiting (s) | replans ok / tried | replan compute (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 10/10 | 30.7 ± 1.7 | -0.28 | 10/10 | 2.47 | 0.06 | 0.0 | 0.0 | 0 / 0 | 0.00 |
| stop | 4/10 | 49.2 ± 7.6 | -0.30 | 0/10 | 0.00 | 14.04 | 4.5 | 46.1 | 0 / 0 | 0.00 |
| replan | 10/10 | 57.2 ± 9.7 | -0.20 | 2/10 | 0.02 | 1.82 | 8.2 | 25.9 | 24 / 468 | 10.92 |

Separation 0.3 m:

| policy | success | task time (s, successful runs) | min gap (m) | runs with contact while moving | contact while moving (s) | contact, arm stopped (s) | stops | waiting (s) | replans ok / tried | replan compute (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 10/10 | 30.7 ± 1.7 | -0.28 | 10/10 | 2.47 | 0.06 | 0.0 | 0.0 | 0 / 0 | 0.00 |
| stop | 0/10 | - | -0.31 | 0/10 | 0.00 | 18.66 | 5.2 | 65.0 | 0 / 0 | 0.00 |
| replan | 7/10 | 64.9 ± 14.9 | -0.21 | 2/10 | 0.01 | 2.88 | 10.2 | 42.9 | 27 / 764 | 15.48 |

Min gap is the mean over runs of each run's smallest distance (negative = overlap, mostly the person walking into a waiting arm). Waiting = time the arm held its pose. Replan compute = real computing time of the replanning queries per run (not included in task time). CSVs: `results/human_benchmark_d0.20.csv`, `results/human_benchmark_d0.30.csv`.

What these first numbers say:

- **Ignoring the person** is fastest, but the arm touched the person while moving in all 10 runs.
- **Stopping** never touched the person while moving, but often never finished: when the arm waits above table B, the person keeps walking under it, so the gap rarely becomes large enough to resume. With 0.3 m it never resumed in time. Systems that simply stop near people become slow.
- **Replanning** finished most runs and kept contact while moving close to zero, at the cost of extra time (mostly waiting: in this layout there is rarely a detour around a person standing under the arm, so most "replans" end in "wait"). A few short contacts while moving remain because the person moves between two checks (at 1.4 m/s a person walks 0.7 m in 0.5 s, more than the 0.2 m margin).

**Reproduced and compared with the speed-dependent separation** (2026-11-30, MacBook, Python 3.12, same command, seeds 1–10, base separation 0.2 m). With `--margin-mode fixed` the 30 rows are identical to `results/human_benchmark_d0.20.csv` in every column except `replan_compute_s` (real computing time: 3.31 s per run on this machine, 10.92 s on the cloud machine). With `--margin-mode speed`:

| policy | margin | success | task time (s, successful runs) | min gap (m) | runs with contact while moving | contact while moving (s) | contact, arm stopped (s) | stops | waiting (s) | replans ok / tried | replan compute (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | – | 10/10 | 30.7 ± 1.7 | -0.28 | 10/10 | 2.47 | 0.06 | 0.0 | 0.0 | 0 / 0 | 0.00 |
| stop | fixed | 4/10 | 49.2 ± 7.6 | -0.30 | 0/10 | 0.00 | 14.04 | 4.5 | 46.1 | 0 / 0 | 0.00 |
| stop | speed | 2/10 | 74.2 ± 1.7 | -0.31 | 0/10 | 0.00 | 17.78 | 8.7 | 61.3 | 0 / 0 | 0.00 |
| replan | fixed | 10/10 | 57.2 ± 9.7 | -0.20 | 2/10 | 0.02 | 1.82 | 8.2 | 25.9 | 24 / 468 | 3.31 |
| replan | speed | 5/10 | 71.6 ± 3.8 | -0.15 | 0/10 | 0.00 | 2.88 | 10.5 | 53.0 | 28 / 928 | 6.75 |

CSVs: `results/human_benchmark_d0.20_fixed_20261130_115825.csv`, `results/human_benchmark_d0.20_speed_20261130_115904.csv`. The benchmark now writes a new time-stamped file on every run, so earlier results are never overwritten.

What this says (10 runs, one layout, one walking region: an indication, not a conclusion):

- The speed-dependent separation removed contact while the arm moves for **replan** (2/10 → 0/10), which confirms the cause above.
- It cost a lot: **replan** finished 5/10 instead of 10/10 and took longer. A walking person is inflated by up to 0.9 m in every direction, and in this layout there is rarely a detour, so the arm mostly waits (28 of 928 replanning attempts found a path). The 2 removed contacts lasted 0.02 s on average.
- Contact with a **stopped** arm remains (negative min gap): the simulated person does not avoid the robot. No margin can fix that.

**Directional separation** (same command and seeds, `--margin-mode directional`, 2026-11-30, MacBook). The fixed and speed runs were repeated after adding this mode and gave identical rows (except real compute time). CSV: `results/human_benchmark_d0.20_directional_20261130_120901.csv`.

| policy | margin | success | task time (s, successful runs) | min gap (m) | runs with contact while moving | contact while moving (s) | contact, arm stopped (s) | stops | waiting (s) | replans ok / tried | replan compute (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stop | directional | 1/10 | 52.0 | -0.32 | 0/10 | 0.00 | 18.67 | 7.3 | 60.5 | 0 / 0 | 0.00 |
| replan | fixed | 10/10 | 57.2 ± 9.7 | -0.20 | 2/10 | 0.02 | 1.82 | 8.2 | 25.9 | 24 / 468 | 3.31 |
| replan | speed | 5/10 | 71.6 ± 3.8 | -0.15 | 0/10 | 0.00 | 2.88 | 10.5 | 53.0 | 28 / 928 | 6.75 |
| replan | directional | 7/10 | 64.5 ± 6.1 | -0.22 | 0/10 | 0.00 | 3.09 | 11.9 | 41.3 | 21 / 742 | 5.00 |

- For **replan**, the directional separation kept contact while moving at 0/10 (like speed) and finished more tasks than speed (7/10 vs 5/10), faster and with less waiting. It still finished fewer than the fixed margin (10/10), which touched the person in 2/10.
- The feared failure case (the person turning back within 0.5 s, protected only by the base 0.2 m) caused **no** contact while moving in these 10 runs. That does not show it cannot happen.
- For **stop**, directional was worse than speed (1/10 vs 2/10). A likely reason, not verified: under the arm the person walks back and forth, so the swept shape keeps pointing at the arm and the gap rarely grows enough to resume.
- Same limits as above: 10 runs, one layout, one walking region, a person who does not avoid the robot.

#### Predicting the person (`prediction.py`)

Plain-language overview of all the prediction work, including the `rolling` object, the `slowing` model and catching a moving tray: [docs/prediction.md](docs/prediction.md).

Simple guide to the trained AI prediction model (top view of a walking worker), for non-coders: [docs/ai_prediction.md](docs/ai_prediction.md).

A real robot only knows what its sensor has seen, so prediction uses **only past, noisy observations**: a simulated sensor at 10 Hz with 3 cm noise (assumptions, `PREDICTION_*` in config.py). A test checks it never asks for the future. Four models give a mean position and an uncertainty for each future instant:

| model | assumption |
|---|---|
| `snapshot` | the person stays where last seen (what the reactions assumed so far) |
| `constant_velocity` | straight line fitted to the last 0.5 s |
| `kalman` | constant-velocity Kalman filter (filters noise, propagates its own uncertainty) |
| `reachable` | anywhere reachable at top speed (1.4 m/s): no guess about direction, safe if the person never walks faster |

`python prediction_eval.py [--pattern random|walk]` compares predictions with the true future. **Coverage** is how often the person stays inside the predicted zone (mean ± 2 sigma); a safety zone needs about 95 %. The acceleration that sets how fast the Kalman uncertainty grows (`PREDICTION_MAX_ACCEL`) was **calibrated on seeds 1–10** as the smallest value with ≥ 95 % coverage at 0.5 s for both persons (2 m/s²), then **checked on seeds 11–20**:

| 0.5 s ahead, seeds 11–20 | random person: coverage · zone width | regular (`walk`) person: coverage · zone width |
|---|---|---|
| snapshot | 36 % · 0.62 m | 32 % · 0.62 m |
| Kalman (2 m/s²) | 92 % · 1.63 m | 100 % · 1.63 m |
| reachable | 100 % · 2.02 m | 100 % · 2.02 m |

Prediction narrows the zone for a regular walker without losing coverage. For the erratic random walker it falls short of 95 % on unseen seeds. Beyond about 1 s, the Kalman zones grow wider than the reachable ones (results at 1 and 2 s in `results/prediction_eval_*.csv`).

**Using it on the robot** (`HUMAN_MARGIN_MODE = "predicted"`, `--margin-mode predicted --prediction-model kalman|reachable`): the area kept clear is the body swept over the whole predicted range for the next `HUMAN_REACTION_TIME` (0.5 s), plus the base separation. Default scene, seeds 1–10, base 0.2 m, MacBook, 2026-12-02:

| person | separation | replan finished | contact while moving | waiting (s) |
|---|---|---|---|---|
| random | directional (2026-11-30) | 7/10 | 0/10 | 41.3 |
| random | predicted, Kalman | **0/10** | 0/10 | 76.1 |
| random | predicted, reachable | **0/10** | 0/10 | 78.0 |
| walk | directional | 7/10 | 0/10 | 54.4 |
| walk | predicted, Kalman | **0/10** | 0/10 | 76.5 |
| walk | predicted, reachable | **0/10** | 0/10 | 77.2 |

With an honest uncertainty the zone is about 2 m wide, and the person's corridor (`HUMAN_REGION`, 1.55 m) lies under the arm's way to station B, so the zone always blocks the task. It is safe (no contact while moving, positive minimum gap) but the arm only waits. Prediction pays off only if the zone is narrower than the space the arm needs. Options to test next: shorter check periods (a shorter horizon gives a smaller zone), a person whose corridor does not cover the station, or planning around the predicted zone over time instead of blocking it as a whole. CSVs: `results/human_benchmark[_walk]_d0.20_predicted-*_20261202_*.csv`, `results/human_benchmark_walk_d0.20_directional_20261202_145327.csv`.

#### A person who yields, with patience

A person who walks into the arm is not realistic, and neither is one who waits for it forever. With `--person yields` the person stops 0.3 m before the arm (`HUMAN_YIELD_DISTANCE`). With `--patience S` (`HUMAN_PATIENCE`) they also give up after waiting S seconds in a row: they walk back along their own route for `HUMAN_BACK_OFF` (2 s) and then try again. The default keeps the earlier behaviour (no patience). Default scene, seeds 1–10, base 0.2 m, patience 3 s (an assumption), MacBook, 2026-12-02:

| separation | person | stop finished | replan finished | contact while moving | contact, arm stopped | both waiting (s) |
|---|---|---|---|---|---|---|
| fixed | walks into the arm (published) | 4/10 | 10/10 | replan 2/10 | 14.0 s (stop) | – |
| fixed | yields, waits forever | 1/10 | 0/10 | 0/10 | 0 s | 72.4 (stop) · 66.0 (replan) |
| fixed | **yields, patience 3 s** | 3/10 | **8/10** | **0/10** | **0 s** | 37.5 (stop) · **9.8** (replan) |
| directional | yields, patience 3 s | 2/10 | 5/10 | 0/10 | 0 s | 40.7 · 12.8 |

With a person who keeps their distance and gives up when blocked, **replanning finishes most tasks with no contact at all**: none while the arm moves, none with the arm stopped, and the minimum gap stays positive. The person backs off 3–4 times per run with replan, and 9–11 times with stop. Stopping still blocks: when the person comes back, the arm stops again. The extra margin of the directional mode is not needed here, because the person already keeps away. Patience time and back-off distance are assumptions about workers; they have not been measured. CSVs: `results/human_benchmark_yields_patience3_d0.20_*_20261202_*.csv`.

#### Statistics, more seeds, faster checks and compute time (2026-12-02)

`results_stats.py` reads benchmark CSVs (never changes them) and gives, per configuration, the success and contact rates with **95 % Wilson intervals**, the task time with a 95 % bootstrap interval, and **exact McNemar tests** between strategies on the seeds they share. With 10 seeds the patience result above (replan 8/10 vs stop 3/10) gives p = 0.06: not yet significant. Re-run with **50 seeds** (default scene, base 0.2 m, check every 0.5 s, MacBook, 2026-12-02):

| person | reaction / margin | success (95 % CI) | runs with contact while moving | task time (s) |
|---|---|---|---|---|
| yields, patience 3 s | **replan / fixed** | **44/50 (76–94 %)** | **0/50** | 53.4 |
| yields, patience 3 s | stop / fixed | 26/50 (39–65 %) | 0/50 | 37.2 |
| yields, patience 3 s | replan / directional | 30/50 (46–72 %) | 0/50 | 65.1 |
| walks into the arm | replan / fixed | 49/50 (90–100 %) | **14/50** (17–42 %) | 56.2 |
| walks into the arm | **replan / directional** | **38/50 (63–86 %)** | **0/50** | 65.1 |
| walks into the arm | replan / speed | 21/50 (29–56 %) | 0/50 | 72.7 |
| walks into the arm | stop / fixed | 33/50 (52–78 %) | 0/50 | 46.6 |

Replan vs stop with the patient person: 19 seeds only replan finishes, 1 only stop, **p < 0.001**. The 10-seed numbers were off (stop 3/10 vs 26/50; replan/fixed contact 2/10 vs 14/50): 10 seeds are not enough. A re-run of the patience/fixed configuration gave identical rows (the benchmark is deterministic). **Six layouts** (20 seeds, patience 3 s, fixed margin): replan beats stop in all six with zero contact (easy 13 vs 10, one_obstacle 20 vs 9, cluttered 18 vs 6, default 17 vs 12, narrow_passage 20 vs 7, cluttered_hard 13 vs 3; p ≤ 0.002 in four, not significant in easy and default).

`--check-period S` sets how often the robot looks at the person (`REPLAN_PERIOD`) and, with it, the reaction time of the speed / directional / predicted margins. At **0.2 s** (10 seeds, person walks into the arm): predicted-kalman goes from 0/10 to 5/10 (random person) but stays 0/10 (regular walker, not yet understood), predicted-reachable stays 0/10, and the **directional margin reaches 9/10 (random) and 10/10 (walk) with no contact**. Looking more often helps more than predicting, in this scene.

`--compute-charge measured` (`REPLAN_TIME_CHARGE`) makes the arm hold still for the real computing time of each replanning query while the person moves on; the new path is checked again before use. Default 0 = not charged (all earlier results). Measured (50 seeds, MacBook, two benchmarks in parallel): about 15 ms per query; patient person 45/50, 0 contact, 57.5 s; person walking into the arm 48/50, 10/50 with contact. Charging the compute time does not change the conclusions here.

#### Moving obstacles that are not people, and efficiency (2026-12-02)

`human.default_mover` builds a moving obstacle from `config.MOVERS`: a **cart** (1.1 m high, 0.7 m wide, 0.3–0.9 m/s, ASSUMED) pushed along the floor between the robot and table A, while the person stays near B. It uses the person's body and trajectory model, so the reactions and margins apply unchanged, but it never yields and contact with it is reported apart (`mover_*` columns: contact while the arm moves = a collision). In the app: `--mover cart` or key X. A crane load crossing in mid-air was tried and dropped: in this 2D scene it blocks the grasp poses at A and B, not the way between them.

The benchmark also records how far the arm really moves (`arm_travel_rad`, `tcp_travel_m`) and `detour_ratio` = arm travel / static plan length (1 = the plan as made).

50 seeds (1–50; seeds 21–50 added in a second run, identical settings), cart moving at random (seed = run + 1000), base 0.2 m, check every 0.5 s, 90 s timeout, MacBook, 2026-12-02. Success and hits as k/n; in brackets the 95 % Wilson interval for success:

| scene | reaction / margin | success | person contact while moving | cart hit while moving | task time (s) | detour ratio |
|---|---|---|---|---|---|---|
| cart only | none | 50/50 | – | **12/50** | 31.6 | 1.00 |
| cart only | stop / fixed | 50/50 | – | 0/50 | 34.5 | 1.00 |
| cart only | replan / fixed | 50/50 | – | 0/50 | 35.2 | 1.01 |
| cart only | replan / directional | 50/50 | – | 0/50 | 38.3 | 1.01 |
| cart + patient person | none | 50/50 | 34/50 | 12/50 | 31.6 | 1.00 |
| cart + patient person | stop / fixed | 23/50 (33–60 %) | 0/50 | 0/50 | 40.0 | 1.00 |
| cart + patient person | **replan / fixed** | **41/50 (69–90 %)** | 0/50 | **2/50** | 59.1 | 1.03 |
| cart + patient person | replan / directional | 24/50 (35–61 %) | 0/50 | 0/50 | 71.9 | 1.08 |

The cart alone is easy (it only crosses the way to A; stopping or replanning both avoid it at about +3 to +7 s). With the person as well, replanning finishes clearly more tasks than stopping (41 vs 23; on the same seeds 21 finished only with replan, 3 only with stop, exact McNemar p < 0.001; with the first 20 seeds it was 16 vs 10, p = 0.11). But the fixed margin let the moving arm touch the cart in 2/50 runs: the cart never yields and can roll into the arm between two checks. The directional margin avoided every hit at the cost of fewer finished tasks (24/50). **Efficiency**: with the patient person alone (50 seeds), replanned paths are only 2 % longer than the plan (detour 1.02, tool path 22.7 m in both); the extra task time (53 s vs about 31 s when nothing is in the way) is waiting, not detours. CSVs: `results/human_benchmark_*cart*_20261202_19*.csv` (seeds 1–20) and `..._20261202_21*.csv` (seeds 21–50), `results/human_benchmark_yields_patience3_d0.20_fixed_20261202_190816.csv`.

Planned next steps, each building on this module: more seeds and walking regions to test these differences, a small backward allowance for people who turn around, richer metrics and scenarios, then the same scenario for an RL policy.

### Comparing with reinforcement learning

The project is set up so an RL agent can be judged with the **same yardstick**:

1. **Reuse the world, not the planner.** A Gymnasium environment can wrap `PlanarArm`, `Environment` and `CollisionChecker` directly. Observation: joint angles (+ box/target positions, + distances to obstacles). Action: small joint-angle changes. Reward: progress towards the goal, a penalty per step, and a large penalty for collision (`CollisionChecker.is_valid`, or `clearance` for a softer signal).
2. **Measure with `metrics.trajectory_metrics`.** Joint-space length, tool path length and clearance computed the same way as for RRT-Connect, plus success rate over many random layouts (`benchmark.py --random-layouts` gives the classical baseline).
3. **Expect different strengths.** The planner needs no training and is always collision-free when it succeeds, but it plans from scratch every time (about 2 s) and its paths are not smooth. A trained policy reacts in milliseconds and can generalise across layouts, but needs long training and offers no guarantee of avoiding collisions. Planning effort (samples, collision checks) against training effort (environment steps) is a meaningful comparison for the studio.
4. **Hybrid ideas** worth exploring: RL that chooses *where* RRT samples, RL that refines an RRT path, or RRT as a teacher for imitation learning.

---

## 12. Troubleshooting

- **"No path found in N samples".** Raise *Max planning iterations*, or drag an obstacle to widen the passage.
- **"…out of reach".** The link lengths are too short for A or B; lengthen them with the sliders.
- **"No collision-free grasp pose at A (…)".** Something blocks the vertical approach above the box; the message names the parts.
- **"The arm's current pose is in collision".** You dragged an obstacle onto the arm (it is drawn red). Move it away, or press Reset.
- **The window is too large or small.** Change `WINDOW_WIDTH`, `WINDOW_HEIGHT` and `VIEW_X_RANGE` in [config.py](config.py).
- **More joints.** Add entries to `LINK_LENGTHS`, `LINK_RADII`, `JOINT_LIMITS_DEG` and `HOME_CONFIG_DEG` in config.py. Kinematics, IK, collisions and the planner all work for any number of joints. Re-check that the home pose is collision-free (the arm is drawn red if not).

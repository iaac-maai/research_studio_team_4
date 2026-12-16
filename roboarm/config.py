"""
config.py - every adjustable parameter of the simulator, in one place.

Units: lengths in metres, angles in degrees here (converted to radians in code),
time in seconds. The world frame has its origin on the floor below the robot,
x pointing right and y pointing UP (the screen conversion is done in render.py).
"""

# --------------------------------------------------------------------------- #
# Window and view
# --------------------------------------------------------------------------- #
WINDOW_WIDTH = 1300
WINDOW_HEIGHT = 780
PANEL_WIDTH = 340            # control panel on the right
TOP_BAR_HEIGHT = 40          # read-out strip above the world view
FPS = 60
VIEW_X_RANGE = (-4.8, 4.8)   # metres visible horizontally (sets the zoom)
VIEW_Y_BOTTOM = -0.45        # world y shown at the bottom edge of the view

# --------------------------------------------------------------------------- #
# Robot (a planar serial arm; add entries to the three lists for more joints)
# --------------------------------------------------------------------------- #
ROBOT_BASE = (0.0, 0.45)                 # shoulder joint position
LINK_LENGTHS = [2.1, 1.8, 0.9]           # one entry per link
LINK_RADII = [0.12, 0.10, 0.075]         # links are "capsules" (thick segments)
WRIST_OFFSET = 0.0                       # sideways step at the end of the last link (0 = straight; UR10e: see profiles.py)
PEDESTAL_HALF_WIDTH = 0.38               # robot mount: x from -w to +w, floor to ROBOT_BASE[1] - 0.05
# Joint 1 is measured from the +x axis; every other joint relative to the previous link.
JOINT_LIMITS_DEG = [(0.0, 180.0), (-150.0, 150.0), (-150.0, 150.0)]
HOME_CONFIG_DEG = [95.0, -55.0, -125.0]  # "parked" pose; must be collision-free
LINK_LENGTH_SLIDER_RANGE = (0.6, 2.6)
# If HOME_CONFIG_DEG collides (e.g. after changing link lengths), the nearest
# collision-free pose is searched in growing joint-space rings around it.
HOME_SEARCH_RINGS = 12       # ring radii from 0.15 rad up to pi
HOME_SEARCH_SAMPLES = 300    # random poses tried per ring

# Gripper (attached to the end of the last link = the "flange")
TCP_OFFSET = 0.26        # flange -> tool centre point (where the object is held)
FINGER_LENGTH = 0.36
FINGER_RADIUS = 0.03
PALM_RADIUS = 0.04
FINGER_OPEN = 0.25       # distance from gripper axis to each finger when open
FINGER_CLEARANCE = 0.005 # gap between finger and object when closed

# --------------------------------------------------------------------------- #
# Object and the two stations (A = pick, B = place; the task can run both ways)
# --------------------------------------------------------------------------- #
OBJECT_SIZE = (0.30, 0.30)   # width, height of the box
OBJECT_REST_GAP = 0.02       # tiny gap between object and table (avoids "touching = collision")
STATIONS = {
    "A": {"x": -2.9, "table": (-3.45, -2.35), "top": 0.90},
    "B": {"x": 3.0, "table": (2.45, 3.55), "top": 1.10},
}
GRASP_ANGLE_DEG = -90.0      # gripper points straight down when picking / placing
APPROACH_HEIGHT = 0.35       # vertical approach / retreat distance above the object
CARTESIAN_STEP = 0.02        # resolution of the straight-line approach (m)

# --------------------------------------------------------------------------- #
# Environment (default layout). Coordinates in metres.
# kind: "hanging" (from the ceiling) / "rising" (from the floor) / "free"
# Every obstacle listed here can be dragged with the mouse.
# --------------------------------------------------------------------------- #
CEILING_Y = 6.0
OBSTACLES = [
    {"name": "Left pillar", "kind": "rising", "rect": (-1.95, 0.0, -1.55, 1.75)},
    {"name": "Left beam", "kind": "hanging", "rect": (-2.35, 2.95, -1.35, CEILING_Y)},
    {"name": "Right pillar", "kind": "rising", "rect": (1.45, 0.0, 1.85, 1.65)},
    {"name": "Right beam", "kind": "hanging", "rect": (1.55, 3.10, 2.45, CEILING_Y)},
    {"name": "Centre stalactite", "kind": "hanging",
     "poly": [(-0.75, CEILING_Y), (-0.25, 4.45), (0.25, 4.45), (0.75, CEILING_Y)]},
]
# Random "Regenerate obstacles" jitter (metres)
REGENERATE_JITTER_X = 0.45
REGENERATE_JITTER_Y = 0.45
REGENERATE_ATTEMPTS = 12

# --------------------------------------------------------------------------- #
# Moving person (human.py). A dynamic obstacle that walks along the floor.
# The task plan is computed for the static scene (ignoring the person); while
# the arm executes it, HUMAN_POLICY below decides how it reacts (human_aware.py).
# --------------------------------------------------------------------------- #
HUMAN_ENABLED = False          # start with the person in the scene (key W toggles)
HUMAN_PATTERN = "random"       # "walk" (regular back and forth) or "random" (irregular)
HUMAN_SEED = 7                 # seed of the "random" pattern (repeatable motion)
HUMAN_REGION = (0.75, 2.3)     # x range (m) the person walks in: between the robot base and table B
HUMAN_HEIGHT = 1.80            # m (body drawn as a capsule standing on the floor)
HUMAN_FLOOR_Y = 0.0            # m: bottom of the body (0 = standing on the floor; a table top for a hand)
HUMAN_RADIUS = 0.25            # m (half the body width in this side view)
HUMAN_WALK_SPEED = 0.8         # m/s for the "walk" pattern
HUMAN_PAUSE = 1.5              # s stop at each end of the "walk" pattern
HUMAN_SPEED_RANGE = (0.3, 1.4) # m/s for each leg of the "random" pattern (1.4 ~ brisk walk)
HUMAN_PAUSE_RANGE = (0.5, 3.0) # s for the random stops of the "random" pattern
HUMAN_RANDOM_LEGS = 8          # legs before the "random" pattern repeats
ROLL_DECEL_RANGE = (0.3, 0.6)  # m/s^2: how fast the "rolling" pattern slows down after each push (ASSUMED).
                               # Push speed = sqrt(2 a d) <= ~1.36 m/s over the 1.55 m HUMAN_REGION,
                               # below PREDICTION_MAX_SPEED, so the "reachable" model still applies
HUMAN_BEHAVIOUR = "oblivious"  # "oblivious": walks into the arm if it is in the way (as before)
                               # "yields": stops instead of stepping closer than HUMAN_YIELD_DISTANCE
                               # to the robot, then carries on (a real worker would not walk into it)
HUMAN_YIELD_DISTANCE = 0.3     # m between the person's body and the robot at which a "yields" person waits
HUMAN_PATIENCE = None          # s a "yields" person waits before backing off (None = waits forever, as before)
HUMAN_BACK_OFF = 2.0           # s the person then walks back along their own route before trying again

# Moving obstacles that are NOT people (human.default_mover). Same model as the person (a
# capsule on a timed x(t) trajectory), so the same replanning and margins apply, but they
# never yield, and contact with them is reported separately (a collision, not a person contact).
#   cart  a trolley pushed along the floor between the robot and table A
# region: x range (m); floor_y: bottom of the body (m); height / radius as for the person;
# speed_range: m/s per leg ("random") and walk_speed for the regular "walk" pattern. ASSUMED values.
# (A crane load crossing in mid-air was tried and dropped: in this 2D scene link 1 stands
# above the base and the grasp poses at A and B fill the mid-air band, so a load there
# blocks the task itself rather than the path between A and B.)
MOVERS = {
    "cart": {"name": "Cart", "height": 1.10, "radius": 0.35, "floor_y": 0.0, "region": (-2.2, -0.6),
             "walk_speed": 0.6, "speed_range": (0.3, 0.9)},
}
MOVER_KIND = "cart"            # used by the X key / --mover
MOVER_PATTERN = "walk"         # "walk" (regular crane / trolley run) or "random"
MOVER_SEED_OFFSET = 1000       # the mover's random seed is HUMAN_SEED + this (independent of the person)

# How the robot reacts to the person while executing a plan (human_aware.py):
#   "none"   ignore the person (contacts can happen)
#   "stop"   baseline: stop when the person is closer than STOP_DISTANCE,
#            resume when the gap is larger than RESUME_DISTANCE
#   "replan" every REPLAN_PERIOD s check the rest of the current motion against
#            the person (inflated by HUMAN_MARGIN); if unsafe, RRT-Connect again
#   "replan_heat"       the same, new path from the heat-method geodesic (geodesic_replan.py)
#   "replan_repulsive"  the same, in the repulsive metric 1 + REPULSIVE_BETA / gap^2
HUMAN_POLICY = "replan"
REPULSIVE_COMFORT = 0.0       # m: replan_repulsive also replans a SAFE motion that passes closer than this (0 = off)
COMFORT_MOVE = 0.1             # m the person must move before such a comfort replan is tried again
WAIT_RETREAT = False           # replan_heat / replan_repulsive: when the person blocks the END of the motion,
                               # move to the nearest pose >= WAIT_GAP from them and wait there (False = wait in place)
WAIT_GAP = 0.5                 # m between the arm and the person at the waiting pose
REPULSIVE_BETA = 0.08          # m^2: cost 2 at 28 cm from the person, 9 at 10 cm (repulsion.py; hand-picked)
HUMAN_MARGIN = 0.2             # m kept from the person by "replan" (the base margin m0, see HUMAN_MARGIN_MODE)
STOP_DISTANCE = 0.2            # m: "stop" halts below this gap (base value, see HUMAN_MARGIN_MODE)
RESUME_DISTANCE = 0.4          # m: "stop" resumes above this gap (base value, see HUMAN_MARGIN_MODE)
REPLAN_PERIOD = 0.5            # s between safety checks of the current motion
REPLAN_MAX_ITERATIONS = 4000   # RRT-Connect samples per replanning query (kept small: it must be fast)
# Simulated time stops while RRT-Connect replans. REPLAN_TIME_CHARGE makes the robot pay for it:
#   0           not charged (default; the setting of all results before December 2026)
#   a number    the arm holds still this many simulated seconds after every replanning query
#   "measured"  the arm holds still for the real computing time of each query
#               (depends on the computer, so runs are no longer exactly reproducible)
# The person keeps moving meanwhile, and the new path is checked again before it is used.
REPLAN_TIME_CHARGE = 0.0

# How the separation above depends on how fast the person walks (human_aware.safety_margin):
#   "fixed"  the separation is the base value, whatever the person's speed
#   "speed"  separation = base + person speed x HUMAN_REACTION_TIME, capped at
#            HUMAN_MARGIN_MAX: the distance the person can walk before the robot
#            reacts (simplified ISO/TS 15066 speed and separation monitoring;
#            the robot's own stopping distance is not included)
#   "directional"  base all around, plus the body swept speed x HUMAN_REACTION_TIME
#            AHEAD of the person (in the direction they walk; nothing extra
#            behind). Uses the current velocity only; assumes the person does
#            not turn back within HUMAN_REACTION_TIME. Same cap.
#   "predicted"  base all around the body swept over every position the person
#            may reach within HUMAN_REACTION_TIME according to prediction.py
#            (PREDICTION_MODEL), from past noisy observations only.
# Applied the same way to HUMAN_MARGIN ("replan") and STOP/RESUME_DISTANCE ("stop").
HUMAN_MARGIN_MODE = "fixed"
HUMAN_REACTION_TIME = 0.5      # s: the robot looks at the person every REPLAN_PERIOD = 0.5 s
HUMAN_MARGIN_MAX = 1.0         # m: upper limit of the speed-dependent separation

# Prediction of the person's motion (prediction.py). ASSUMPTIONS until checked with a real sensor.
PREDICTION_SENSOR_RATE = 10.0    # Hz: how often the (simulated) sensor reports the person's position
PREDICTION_SENSOR_NOISE = 0.03   # m: standard deviation of each reported position
PREDICTION_WINDOW = 0.5          # s of past observations for the constant-velocity fit
PREDICTION_LEARNED_WINDOW = 1.0  # s of past observations the learned model (learned_prediction.py) looks at
PREDICTION_ACCEL_WINDOW = 1.0   # s of past observations for the "slowing" model's curve fit
PREDICTION_KALMAN_HISTORY = 3.0  # s of past observations the Kalman filter runs over
PREDICTION_MAX_ACCEL = 2.0       # m/s^2: how fast the person may change speed (uncertainty growth).
                                 # Calibrated: smallest value with >= 95 % coverage at 0.5 s on seeds 1-10
                                 # (random and walk persons); on held-out seeds 11-20: walk 100 %, random 92 %
PREDICTION_MODEL = "kalman"      # model used by HUMAN_MARGIN_MODE = "predicted" (prediction.MODELS)
PREDICTION_SIGMAS = 2.0          # occupancy = mean +- this many sigmas (about 95 % if errors were Gaussian)
PREDICTION_MAX_SPEED = 1.4       # m/s: fastest the person can walk ("reachable" model); = the simulator's top speed

# --------------------------------------------------------------------------- #
# Motion planning
# --------------------------------------------------------------------------- #
PLANNER_BACKEND = "rrt_connect"   # "rrt_connect" (built-in), "ompl" (optional), "geodesic_heat" or "geodesic_dijkstra"
OMPL_ALGORITHM = "RRTConnect"     # any OMPL geometric planner: RRTConnect, RRT, PRM, KPIECE1, BITstar...
OMPL_TIME_LIMIT = 10.0            # seconds per query (OMPL stops on time, not iterations)
# Geodesic planner (geodesic.py): shortest path on a joint-space grid, by the heat method or Dijkstra.
GEODESIC_METHOD = "heat"          # "heat" (Crane et al. 2013) or "dijkstra" (exact on the grid)
GEODESIC_CELL_RAD = 0.08          # grid cell (rad) on every joint axis: 40 x 66 x 66 cells for this arm
GEODESIC_EXTRA_MARGINS = (0.02, 0.05, 0.10)  # m of clearance grid cells need ABOVE the checker's margin,
                                             # tried in turn until the path is valid (see geodesic.py)
# Moving goal (moving_goal.py): the drop point slides along table B like a tray on a conveyor.
MOVING_GOAL_BELT = (2.55, 3.05)   # m: x range of the tray's centre (the arm, holding the box, reaches x <= ~3.05)
MOVING_GOAL_PERIOD = 0.5          # s between checks / replans (also when the current path ends)
MOVING_GOAL_TOLERANCE = 0.05      # m: tool this close to the target = caught
MOVING_GOAL_DT = 0.02             # s: simulation step
MOVING_GOAL_TIMEOUT = 30.0        # simulated s before a run counts as failed
GEODESIC_CACHE_SIZE = 4          # scenes (free cells + factorised heat matrices) one planner remembers;
                                  # 0 = map the free cells again for every query
RRT_STEP_SIZE = 0.30              # max joint-space distance of one tree extension (rad)
MAX_ITERATIONS = 15000            # samples per RRT-Connect query
ITERATION_SLIDER_RANGE = (200, 20000)
COLLISION_STEP = 0.03             # max Cartesian displacement between edge checks (m)
SAFETY_MARGIN = 0.01              # minimum clearance near the tables (approach / grasp) (m)
PLANNING_MARGIN = 0.05            # clearance required for free-space moves (transit / carry) (m)
SHORTCUT_ITERATIONS = 400         # path smoothing attempts (0 = keep raw RRT path)
IK_RESTARTS = 40                  # random seeds for the inverse-kinematics solver
RETURN_HOME = True                # plan a last move back to the home pose
RANDOM_SEED = None                # set an int for repeatable plans
# How to use the several IK solutions (arm postures) found at a station:
#   "first"   - give them all to RRT-Connect as goals; it uses whichever it reaches first
#   "compare" - plan to each posture separately, score each motion, keep the best
#               (slower: one RRT-Connect query per posture; shown in the IK table)
IK_SELECTION = "first"
SINGULARITY_THRESHOLD = 0.15      # singularity measure below this = "near singular" (|sin q2| for 3 joints)
SINGULARITY_PENALTY = True
# When planning fails, show a naive attempt anyway: the arm moves straight toward
# the target (no obstacle avoidance), stops at the first collision or as close
# as it can reach ("Oops!"), pauses, then drives back to where it started.
SHOW_FAILED_ATTEMPT = True
ATTEMPT_PAUSE = 1.6               # seconds the arm stays at the "Oops!" pose
ATTEMPT_SPEED_FACTOR = 0.8        # attempt speed relative to normal motion        # in "compare" mode, penalise postures whose motion passes near a singularity

# --------------------------------------------------------------------------- #
# Animation
# --------------------------------------------------------------------------- #
JOINT_SPEED = 0.9            # rad/s along the joint-space path (x the speed slider)
APPROACH_SPEED_FACTOR = 0.4  # approach / retreat moves are slower
GRIPPER_SPEED = 0.35         # m/s finger travel
SPEED_SLIDER_RANGE = (0.1, 4.0)
JOG_SPEED_DEG = 60.0         # manual jogging speed (deg/s, x3 with Shift)
GHOSTS_PER_MOVE = 7          # snapshots of the whole arm drawn along each free-space move

# --------------------------------------------------------------------------- #
# Colours (R, G, B)
# --------------------------------------------------------------------------- #
COLORS = {
    "background": (246, 242, 233),
    "grid": (230, 224, 210),
    "floor": (200, 188, 165),
    "floor_line": (150, 136, 112),
    "obstacle": (96, 112, 140),
    "obstacle_edge": (52, 62, 84),
    "obstacle_hover": (126, 146, 182),
    "boundary": (176, 166, 148),
    "table": (176, 132, 92),
    "table_edge": (110, 78, 50),
    "pedestal": (88, 88, 96),
    "link": (245, 152, 50),
    "link_edge": (120, 66, 18),
    "link_colliding": (226, 60, 60),
    "joint": (60, 60, 72),
    "joint_center": (240, 240, 240),
    "gripper": (80, 84, 98),
    "object": (80, 180, 110),
    "object_edge": (30, 100, 55),
    "station_a": (60, 140, 230),
    "station_b": (220, 80, 140),
    "path_tcp": (200, 40, 160),
    "ghost": (245, 152, 50),
    "tree_start": (70, 120, 220),
    "tree_goal": (230, 140, 40),
    "raw_path": (150, 150, 150),
    "clearance": (20, 170, 90),
    "collision": (226, 50, 50),
    "custom_goal": (140, 90, 200),
    "human": (232, 196, 60),
    "human_edge": (120, 92, 20),
    "human_contact": (226, 50, 50),
    "mover": (150, 170, 190),
    "mover_edge": (60, 80, 100),
    "panel": (36, 40, 52),
    "panel_text": (225, 228, 235),
    "panel_dim": (140, 146, 160),
    "button": (60, 66, 84),
    "button_hover": (78, 86, 108),
    "button_on": (56, 128, 196),
    "accent": (245, 152, 50),
    "ok": (90, 200, 120),
    "warn": (240, 190, 70),
    "error": (240, 90, 90),
    "text": (40, 40, 48),
}

# --------------------------------------------------------------------------- #
# Profile: another robot / scene, chosen with the ROBOARM_PROFILE environment
# variable before the simulator starts (see profiles.py). Default: unchanged.
# --------------------------------------------------------------------------- #
import os as _os  # noqa: E402

import profiles as _profiles  # noqa: E402

PROFILE = "default"
_profiles.apply(globals(), _os.environ.get("ROBOARM_PROFILE", "default"))

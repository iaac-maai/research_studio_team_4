"""
validate.py - checks that environment CSV files follow the team's rules.

Run from the repository root:

    python -m roboarm_mujoco.environments.validate              # every CSV in this folder
    python -m roboarm_mujoco.environments.validate a.csv b.csv  # only these files

Exit code 0 = every file passed, 1 = at least one problem.

Checks (all lengths in metres):
  1. format   - exact columns, numbers readable (layout.load_layout),
                valid type / shape, positive sizes, circle width = height,
                unique names, plausible metre values
  2. rows     - exactly one "Object" (type box), one "Table A" and one
                "Table B" (type table, shape box, standing on the floor)
  3. overlaps - no two rows overlap (touching is allowed, e.g. the box
                resting on its table); nothing overlaps the robot pedestal
  4. box      - the box rests on Table A (bottom 0-5 cm above the top,
                fully over the table)
  5. bounds   - everything inside the roboarm workspace: between the side
                walls and between the floor and the ceiling
  6. reach    - the grasp poses above Table A and Table B (gripper pointing
                down, as in roboarm) are within the arm's reach.
                NECESSARY, NOT SUFFICIENT: it ignores obstacles and joint
                limits. Only a planner run can show that a path exists.
  7. home     - the arm at its home pose (HOME_CONFIG_DEG, gripper open),
                where the robot starts, touches no layout row. Uses
                roboarm's own arm model and collision checker (capsules);
                circles are approximated by a polygon drawn around them.

Robot dimensions come from roboarm/config.py, so the checks follow any
change to the robot there.
"""

import math
import sys
from pathlib import Path

try:
    from roboarm_mujoco import paths  # noqa: F401  (puts roboarm/ on sys.path)
except ImportError:
    # TODO: remove this fallback once roboarm_mujoco/paths.py (robot person)
    # is merged into main. Same effect as paths.py: make roboarm/ importable.
    _roboarm = str(Path(__file__).resolve().parents[2] / "roboarm")
    if _roboarm not in sys.path:
        sys.path.insert(0, _roboarm)
import config as rcfg  # noqa: E402  (roboarm/config.py)
import numpy as np  # noqa: E402
from collision import CollisionChecker  # noqa: E402  (roboarm/collision.py)
from geometry import rect_points  # noqa: E402  (roboarm/geometry.py)
from robot import PlanarArm  # noqa: E402  (roboarm/robot.py)

try:
    from roboarm_mujoco.environments.layout import load_layout
except ImportError:  # run as a plain script: python validate.py
    from layout import load_layout

HERE = Path(__file__).resolve().parent

VALID_TYPES = ("obstacle", "table", "box")
VALID_SHAPES = ("box", "circle")
TABLE_NAMES = ("Table A", "Table B")
OBJECT_NAME = "Object"

EPS = 1e-6                 # numerical tolerance (m)
MAX_PLAUSIBLE = 20.0       # a value above this is probably cm or mm, not m
MIN_SIZE = 0.01            # smallest sensible shape (m)
BOX_REST_TOLERANCE = 0.05  # box bottom may float at most this far above Table A (m)

# Workspace, from roboarm: side walls are 0.12 m thick inside VIEW_X_RANGE
# (see Environment.default in roboarm/environment.py); floor at y = 0.
WALL_THICKNESS = 0.12
X_MIN = rcfg.VIEW_X_RANGE[0] + WALL_THICKNESS
X_MAX = rcfg.VIEW_X_RANGE[1] - WALL_THICKNESS
Y_MIN = 0.0
Y_MAX = rcfg.CEILING_Y

# Robot pedestal (same rectangle as roboarm/environment.py), as x0, y0, x1, y1
PEDESTAL = (-0.38, 0.0, 0.38, rcfg.ROBOT_BASE[1] - 0.05)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def bounds(r):
    """x0, y0, x1, y1 of a row (the bounding box for a circle)."""
    hw, hh = r["width"] / 2, r["height"] / 2
    return r["x"] - hw, r["y"] - hh, r["x"] + hw, r["y"] + hh


def _rect_rect(a, b):
    """True if two rectangles (x0, y0, x1, y1) overlap by more than EPS."""
    return (min(a[2], b[2]) - max(a[0], b[0]) > EPS and
            min(a[3], b[3]) - max(a[1], b[1]) > EPS)


def _circle_rect(cx, cy, radius, rect):
    nx = min(max(cx, rect[0]), rect[2])
    ny = min(max(cy, rect[1]), rect[3])
    return math.hypot(cx - nx, cy - ny) < radius - EPS


def overlaps(a, b):
    """True if rows a and b overlap (touching does not count)."""
    if a["shape"] == "circle" and b["shape"] == "circle":
        d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
        return d < (a["width"] + b["width"]) / 2 - EPS
    if a["shape"] == "circle":
        return _circle_rect(a["x"], a["y"], a["width"] / 2, bounds(b))
    if b["shape"] == "circle":
        return _circle_rect(b["x"], b["y"], b["width"] / 2, bounds(a))
    return _rect_rect(bounds(a), bounds(b))


def overlaps_rect(r, rect):
    if r["shape"] == "circle":
        return _circle_rect(r["x"], r["y"], r["width"] / 2, rect)
    return _rect_rect(bounds(r), rect)


# --------------------------------------------------------------------------- #
# Reach
# --------------------------------------------------------------------------- #
def grasp_reachable(tcp_x, tcp_y):
    """Can the arm put its tool centre point at (tcp_x, tcp_y) pointing down?

    With the gripper pointing straight down, the last joint sits
    TCP_OFFSET + last link length above the tool centre point. The first
    links must reach that joint: their distance from the shoulder must lie
    between |L1 - L2 - ...| and L1 + L2 + ... (3-link arm: |L1 - L2|, L1 + L2).
    Returns (ok, distance, min_reach, max_reach).
    """
    *first, last = rcfg.LINK_LENGTHS
    wrist = (tcp_x, tcp_y + rcfg.TCP_OFFSET + last)
    d = math.hypot(wrist[0] - rcfg.ROBOT_BASE[0], wrist[1] - rcfg.ROBOT_BASE[1])
    max_reach = sum(first)
    min_reach = max(0.0, 2 * max(first) - sum(first))
    return min_reach - EPS <= d <= max_reach + EPS, d, min_reach, max_reach


# --------------------------------------------------------------------------- #
# Home pose (uses roboarm's arm model and collision checker)
# --------------------------------------------------------------------------- #
CIRCLE_SIDES = 24  # polygon used for a circle in the home-pose check


def row_polygon(r):
    """A row as a convex polygon (counter-clockwise), as roboarm's checker needs.

    A circle becomes a regular polygon drawn AROUND it (vertices slightly
    outside the circle), so the check never misses a real contact.
    """
    if r["shape"] == "circle":
        radius = r["width"] / 2 / math.cos(math.pi / CIRCLE_SIDES)
        a = np.linspace(0, 2 * math.pi, CIRCLE_SIDES, endpoint=False)
        return np.column_stack([r["x"] + radius * np.cos(a), r["y"] + radius * np.sin(a)])
    return rect_points(*bounds(r))


class _LayoutScene:
    """The one method roboarm's CollisionChecker needs from an environment."""

    def __init__(self, rows):
        self.rows = rows

    def collision_polygons(self, include_object=True):
        polys = [(r["name"], row_polygon(r)) for r in self.rows]
        # Named "Pedestal" so the checker skips link 1, which is bolted onto it
        polys.append(("Pedestal", rect_points(*PEDESTAL)))
        return polys


def home_pose_problems(rows):
    """Robot parts that touch a layout row at the home pose (empty list = OK)."""
    checker = CollisionChecker(PlanarArm(), _LayoutScene(rows), gripper_closed=False, margin=0.0)
    report = checker.report(np.radians(rcfg.HOME_CONFIG_DEG))
    return [p for p in report["pairs"] if p != "joint limit exceeded"]


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #
def check_rows(rows):
    """Return a list of problems (strings); an empty list means the layout passes."""
    problems = []

    # 1. format ------------------------------------------------------------
    names = [r["name"] for r in rows]
    for n in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"name '{n}' is used more than once")
    for r in rows:
        tag = f"'{r['name']}'"
        if not r["name"]:
            problems.append("a row has an empty name")
        if r["type"] not in VALID_TYPES:
            problems.append(f"{tag}: type must be one of {VALID_TYPES}, got '{r['type']}'")
        if r["shape"] not in VALID_SHAPES:
            problems.append(f"{tag}: shape must be one of {VALID_SHAPES}, got '{r['shape']}'")
        if r["width"] < MIN_SIZE or r["height"] < MIN_SIZE:
            problems.append(f"{tag}: width and height must be at least {MIN_SIZE} m")
        if r["shape"] == "circle" and abs(r["width"] - r["height"]) > EPS:
            problems.append(f"{tag}: a circle needs width = height (the diameter)")
        if any(abs(r[k]) > MAX_PLAUSIBLE for k in ("x", "y", "width", "height")):
            problems.append(f"{tag}: value above {MAX_PLAUSIBLE} - are the units metres?")

    # 2. required rows -----------------------------------------------------
    boxes = [r for r in rows if r["type"] == "box"]
    if len(boxes) != 1 or boxes[0]["name"] != OBJECT_NAME:
        problems.append(f"need exactly one row of type 'box' named '{OBJECT_NAME}', "
                        f"found {[b['name'] for b in boxes]}")
    tables = {}
    for r in rows:
        if r["type"] == "table":
            if r["name"] not in TABLE_NAMES:
                problems.append(f"'{r['name']}': tables must be named {TABLE_NAMES}")
            else:
                tables[r["name"]] = r
    for t in TABLE_NAMES:
        if t not in tables:
            problems.append(f"'{t}' (type table) is missing")
    for t in tables.values():
        if t["shape"] != "box":
            problems.append(f"'{t['name']}': a table must have shape 'box'")
        if abs(bounds(t)[1]) > EPS:
            problems.append(f"'{t['name']}': a table must stand on the floor (bottom at y = 0)")
    for r in rows:
        if r["name"] in TABLE_NAMES + (OBJECT_NAME,):
            expected = "box" if r["name"] == OBJECT_NAME else "table"
            if r["type"] != expected:
                problems.append(f"'{r['name']}' must have type '{expected}'")

    if problems:   # later checks assume a well-formed layout
        return problems

    # 3. overlaps ----------------------------------------------------------
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if overlaps(a, b):
                problems.append(f"'{a['name']}' overlaps '{b['name']}'")
        if overlaps_rect(a, PEDESTAL):
            problems.append(f"'{a['name']}' overlaps the robot pedestal")

    # 4. box on Table A ----------------------------------------------------
    obj, table_a = boxes[0], tables["Table A"]
    ox0, oy0, ox1, _ = bounds(obj)
    tx0, _, tx1, top_a = bounds(table_a)
    gap = oy0 - top_a
    if not (-EPS <= gap <= BOX_REST_TOLERANCE + EPS):
        problems.append(f"'{OBJECT_NAME}' must rest on 'Table A': its bottom is {gap:+.3f} m from the "
                        f"table top (allowed 0 to {BOX_REST_TOLERANCE})")
    if ox0 < tx0 - EPS or ox1 > tx1 + EPS:
        problems.append(f"'{OBJECT_NAME}' sticks out over the edge of 'Table A'")

    # 5. workspace ---------------------------------------------------------
    for r in rows:
        x0, y0, x1, y1 = bounds(r)
        if x0 < X_MIN - EPS or x1 > X_MAX + EPS or y0 < Y_MIN - EPS or y1 > Y_MAX + EPS:
            problems.append(f"'{r['name']}' is outside the workspace "
                            f"(x {X_MIN:.2f}..{X_MAX:.2f}, y {Y_MIN:.2f}..{Y_MAX:.2f})")

    # 6. reach (pick on A, place on B; approach pose above each) -------------
    half_h = obj["height"] / 2
    targets = {"Table A": (obj["x"], obj["y"]),
               "Table B": (tables["Table B"]["x"], bounds(tables["Table B"])[3] + half_h)}
    for name, (x, y) in targets.items():
        for label, dy in (("grasp", 0.0), ("approach", rcfg.APPROACH_HEIGHT)):
            ok, d, lo, hi = grasp_reachable(x, y + dy)
            if not ok:
                problems.append(f"{label} pose over '{name}' is out of reach: wrist distance {d:.2f} m, "
                                f"arm covers {lo:.2f}..{hi:.2f} m")

    # 7. home pose ---------------------------------------------------------
    for hit in home_pose_problems(rows):
        problems.append(f"at the home pose (where the robot starts): {hit}")
    return problems


def check_file(path):
    """Problems found in one CSV file (empty list = OK)."""
    try:
        rows = load_layout(path)
    except (ValueError, OSError) as exc:
        return [str(exc)]
    return check_rows(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in argv] or sorted(HERE.glob("*.csv"))
    if not files:
        print("no CSV files found")
        return 1
    failed = 0
    for f in files:
        problems = check_file(f)
        if problems:
            failed += 1
            print(f"FAIL  {f.name}")
            for p in problems:
                print(f"      - {p}")
        else:
            print(f"OK    {f.name}")
    print(f"\n{len(files) - failed}/{len(files)} layouts passed")
    print("Note: 'reach' ignores obstacles and joint limits; it does not prove a path exists.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

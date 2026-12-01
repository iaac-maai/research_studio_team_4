"""
environment.py - the workspace: obstacles, tables (stations A and B) and the
object to be transported.

All obstacles are CONVEX polygons (rectangles, trapezoids, ...). A concave
shape can be built from several convex pieces. The floor, ceiling, side walls,
tables and the robot's pedestal are fixed; the obstacles listed in
config.OBSTACLES can be dragged with the mouse or regenerated randomly.
"""
import copy
from dataclasses import dataclass, field

import numpy as np

import config as cfg
from geometry import circle_points, ensure_ccw, point_in_convex_polygon, rect_points


@dataclass
class Obstacle:
    name: str
    points: np.ndarray            # (K, 2) counter-clockwise
    kind: str = "free"            # hanging / rising / free / table / boundary / pedestal
    movable: bool = True
    home_points: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.points = ensure_ccw(self.points)
        if self.home_points is None:
            self.home_points = self.points.copy()

    def contains(self, p):
        return point_in_convex_polygon(p, self.points)

    def translate(self, delta):
        self.points = self.points + np.asarray(delta, float)

    def bbox(self):
        return self.points.min(axis=0), self.points.max(axis=0)


@dataclass
class Station:
    name: str
    x: float
    table: tuple   # (x0, x1)
    top: float

    def object_rest_center(self, object_size):
        return np.array([self.x, self.top + cfg.OBJECT_REST_GAP + object_size[1] / 2])


class Environment:
    def __init__(self, obstacles, stations, object_size=cfg.OBJECT_SIZE):
        self.obstacles = obstacles
        self.stations = stations
        self.object_size = tuple(object_size)
        self.object_center = None
        self.object_angle = 0.0
        self.object_station = None   # "A", "B" or None while carried
        self.version = 0             # increases on every change (invalidates plans)
        # Moving obstacles (human.Human). Their shape depends on the time, so
        # collision_polygons() uses them at `self.time` (seconds). Empty by default:
        # without people the environment is exactly the static one.
        self.humans = []
        self.time = 0.0
        self.place_object_at("A")

    # ------------------------------------------------------------- creation
    @staticmethod
    def _fixed_obstacles():
        """Floor, ceiling, side walls and the robot's pedestal (in every layout)."""
        x0, x1 = cfg.VIEW_X_RANGE
        return [
            Obstacle("Floor", rect_points(x0 - 2, -2.0, x1 + 2, 0.0), "boundary", False),
            Obstacle("Ceiling", rect_points(x0 - 2, cfg.CEILING_Y, x1 + 2, cfg.CEILING_Y + 3), "boundary", False),
            Obstacle("Left wall", rect_points(x0 - 2, -2.0, x0 + 0.12, cfg.CEILING_Y + 3), "boundary", False),
            Obstacle("Right wall", rect_points(x1 - 0.12, -2.0, x1 + 2, cfg.CEILING_Y + 3), "boundary", False),
            # The robot's mount. Link 1 is bolted onto it, so the collision
            # checker ignores the pedestal for link 1 only (see collision.py).
            Obstacle("Pedestal", rect_points(-cfg.PEDESTAL_HALF_WIDTH, 0.0, cfg.PEDESTAL_HALF_WIDTH,
                                             cfg.ROBOT_BASE[1] - 0.05), "pedestal", False),
        ]

    @classmethod
    def default(cls):
        obstacles = cls._fixed_obstacles()
        stations = {}
        for name, s in cfg.STATIONS.items():
            stations[name] = Station(name, s["x"], tuple(s["table"]), s["top"])
            obstacles.append(Obstacle(f"Table {name}", rect_points(s["table"][0], 0.0, s["table"][1], s["top"]),
                                      "table", False))
        for spec in cfg.OBSTACLES:
            pts = rect_points(*spec["rect"]) if "rect" in spec else np.array(spec["poly"], float)
            obstacles.append(Obstacle(spec["name"], pts, spec.get("kind", "free"), True))
        return cls(obstacles, stations)

    @classmethod
    def from_layout(cls, rows):
        """Environment from a team layout: the rows returned by
        roboarm_mujoco.environments.layout.load_layout(path) (dicts with name,
        type, shape, x, y, width, height; metres, x / y = centre).

        * "Table A" / "Table B" -> stations A / B (pick at the box's x on A,
          place at the centre of B), tables from the floor to their top.
        * "obstacle" rows -> obstacles; a circle becomes a 24-sided polygon
          drawn around it (slightly larger, never smaller).
        * the "box" row gives the object size. As in default(), the object
          starts OBJECT_REST_GAP (2 cm) above Table A, not touching it.
        Floor, ceiling, side walls and pedestal are added as in default().
        """
        rows = list(rows)
        tables = {r["name"]: r for r in rows if r["type"] == "table"}
        boxes = [r for r in rows if r["type"] == "box"]
        if set(tables) != {"Table A", "Table B"} or len(boxes) != 1:
            raise ValueError("a layout needs 'Table A', 'Table B' and exactly one box row")
        box = boxes[0]
        if abs(box["width"] - cfg.OBJECT_SIZE[0]) > 1e-9:
            # robot.py sizes the closed gripper from config.OBJECT_SIZE
            raise ValueError(f"box width {box['width']} m differs from config.OBJECT_SIZE {cfg.OBJECT_SIZE[0]} m")

        def bounds(r):
            return r["x"] - r["width"] / 2, r["y"] - r["height"] / 2, r["x"] + r["width"] / 2, r["y"] + r["height"] / 2

        obstacles, stations = cls._fixed_obstacles(), {}
        for name, x in (("A", box["x"]), ("B", tables["Table B"]["x"])):
            x0, _, x1, top = bounds(tables[f"Table {name}"])
            stations[name] = Station(name, float(x), (x0, x1), top)
            obstacles.append(Obstacle(f"Table {name}", rect_points(x0, 0.0, x1, top), "table", False))
        for r in rows:
            if r["type"] != "obstacle":
                continue
            if r["shape"] == "circle":
                pts = circle_points(r["x"], r["y"], r["width"] / 2)
            else:
                pts = rect_points(*bounds(r))
            obstacles.append(Obstacle(r["name"], pts, "free", True))
        return cls(obstacles, stations, object_size=(box["width"], box["height"]))

    def copy(self):
        return copy.deepcopy(self)

    # -------------------------------------------------------------- object
    def place_object_at(self, station_name):
        st = self.stations[station_name]
        self.object_center = st.object_rest_center(self.object_size)
        self.object_angle = 0.0
        self.object_station = station_name
        self.version += 1

    def set_object_pose(self, center, angle, station=None):
        self.object_center = np.asarray(center, float)
        self.object_angle = float(angle)
        self.object_station = station
        self.version += 1

    def object_half_size(self):
        return (self.object_size[0] / 2, self.object_size[1] / 2)

    def object_corners(self):
        from robot import PlanarArm
        return PlanarArm.box_corners(self.object_center, self.object_angle, self.object_half_size())

    # ------------------------------------------------------- collision data
    def collision_polygons(self, include_object=True, include_humans=True):
        """List of (name, CCW polygon) used by the collision checker.

        People are included as they are at `self.time`: a snapshot. A
        CollisionChecker built from it does not follow the person afterwards.
        """
        polys = [(o.name, o.points) for o in self.obstacles]
        if include_object and self.object_station is not None:
            polys.append(("object", self.object_corners()))
        if include_humans:
            polys.extend((h.name, h.polygon(self.time)) for h in self.humans)
        return polys

    def without_humans(self):
        """Copy of the environment with only the static obstacles."""
        humans, self.humans = self.humans, []
        try:
            return self.copy()
        finally:
            self.humans = humans

    # ---------------------------------------------------------- interaction
    def movable_obstacle_at(self, p):
        for i in reversed(range(len(self.obstacles))):
            o = self.obstacles[i]
            if o.movable and o.contains(p):
                return i
        return None

    def move_obstacle(self, index, delta):
        o = self.obstacles[index]
        lo, hi = o.bbox()
        x0, x1 = cfg.VIEW_X_RANGE
        d = np.asarray(delta, float).copy()
        # keep at least part of the obstacle inside the view
        d[0] = np.clip(d[0], x0 + 0.2 - hi[0], x1 - 0.2 - lo[0])
        d[1] = np.clip(d[1], -lo[1] - 1.5 if o.kind == "rising" else -lo[1],
                       cfg.CEILING_Y - lo[1] - 0.2)
        o.translate(d)
        self.version += 1

    def protected_zones(self):
        """Rectangles that random obstacles must stay out of (stations, pedestal)."""
        zones = [rect_points(-0.7, 0.0, 0.7, 1.2)]
        for st in self.stations.values():
            zones.append(rect_points(st.table[0] - 0.05, 0.0, st.table[1] + 0.05,
                                     st.top + self.object_size[1] + cfg.APPROACH_HEIGHT + 0.5))
        return zones

    def randomize(self, rng):
        """Jitter every movable obstacle around its default position."""
        zones = self.protected_zones()
        for o in self.obstacles:
            if not o.movable:
                continue
            for _ in range(50):
                d = np.array([rng.uniform(-1, 1) * cfg.REGENERATE_JITTER_X,
                              rng.uniform(-1, 1) * cfg.REGENERATE_JITTER_Y])
                pts = o.home_points + d
                lo, hi = pts.min(0), pts.max(0)
                if not any(lo[0] < z[:, 0].max() and hi[0] > z[:, 0].min() and
                           lo[1] < z[:, 1].max() and hi[1] > z[:, 1].min() for z in zones):
                    o.points = pts
                    break
        self.version += 1

    def restore_default_obstacles(self):
        for o in self.obstacles:
            o.points = o.home_points.copy()
        self.version += 1

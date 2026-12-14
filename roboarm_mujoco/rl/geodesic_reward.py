"""Geodesic distance to the goal, for ReachEnv(reward="geodesic").

The straight-line reward pays the policy for getting closer to the goal in a
straight line in joint space, even straight into an obstacle. This one measures
"closer" along the shortest COLLISION-FREE route instead, so going around an
obstacle pays and running into it does not.

The distance comes from roboarm/geodesic.py (Emma): the joint space is covered
by a grid, roboarm's collision checker marks the free cells, and the heat
method (Crane, Weischedel & Wardetzky 2013) gives the distance from the goal to
every free cell. Nothing of that code is copied; it is imported.

Cost (measured 2026-12-09 on the RL layouts, PROTOCOL.md): once per layout,
mapping the free cells and factorising the two matrices (0.3 s to 94 s; the
open layouts are the slow ones); once per episode, one distance map for the new
goal (11 to 307 ms); every step, an interpolation (8 array reads).

Limits
* The grid (cell GEODESIC_CELL rad) misses gaps narrower than a cell: on the
  evaluation tasks 3 to 17 % of start/goal pairs have no finite geodesic
  distance on the harder layouts. ReachEnv then falls back to the straight-line
  reward for that episode and says so in info["reward_distance"].
* Cells within one cell of the goal use the straight-line distance to the exact
  goal, because the 0.05 rad goal tolerance is smaller than a cell.
* The policy gets the planner's map as a hint during training (not as an
  observation). Compare it with straight-reward PPO and RRT-Connect, not only
  with itself.
"""
import itertools

import numpy as np

from roboarm_mujoco import paths  # noqa: F401  (side effect: roboarm/ on sys.path)
import config as rcfg             # noqa: E402
import geodesic                   # noqa: E402

GEODESIC_CELL = rcfg.GEODESIC_CELL_RAD     # rad, the same grid as the geodesic planner (0.08)
GEODESIC_EXTRA = 0.01                      # m of clearance above the checker's margin (Emma: 0.005-0.02)

_CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))


class GeodesicField:
    """Geodesic distance (rad) from any joint pose to one goal, on one layout."""

    def __init__(self, checker, lower, upper, cell=None, extra=None):
        """checker: roboarm's collision checker of the layout (needs .margin and .valid_batch)."""
        self.cell = GEODESIC_CELL if cell is None else float(cell)
        self.extra = GEODESIC_EXTRA if extra is None else float(extra)
        self.grid = geodesic.Grid(lower, upper, self.cell)
        if len(self.grid.shape) != 3:
            raise ValueError("expected 3 joints")
        self.free = geodesic.grid_free(checker, self.grid, self.extra)
        self.solver = geodesic.HeatSolver(self.grid, self.free)
        self._last = np.array(self.grid.shape) - 2
        self.dist = None
        self.q_goal = None

    def _corners(self, q):
        """Flat indices of the 8 grid cells around q and their trilinear weights."""
        x = (np.asarray(q, float) - self.grid.lower) / self.grid.h
        i0 = np.clip(np.floor(x).astype(int), 0, self._last)
        f = np.clip(x - i0, 0.0, 1.0)
        idx = i0 + _CORNERS
        w = np.prod(np.where(_CORNERS == 1, f, 1.0 - f), axis=1)
        return np.ravel_multi_index(tuple(idx.T), self.grid.shape), w

    def set_goal(self, q_goal):
        """Compute the distance map to q_goal. The sources are the free cells around the
        goal; if none of them is free (the goal is very close to an obstacle), the free
        cell nearest to it. Returns False if the grid has no free cell at all."""
        self.q_goal = np.asarray(q_goal, float)
        flat, _ = self._corners(self.q_goal)
        sources = np.unique(flat[self.free[flat]])
        if len(sources) == 0:
            cells = np.flatnonzero(self.free)
            if len(cells) == 0:
                self.dist = np.full(self.grid.size, np.inf)
                return False
            gap = np.linalg.norm(self.grid.points(cells) - self.q_goal, axis=1)
            sources = cells[[np.argmin(gap)]]
        self.dist = self.solver.distance(sources)
        return True

    def __call__(self, q):
        """Distance from q to the goal (rad): straight line within one cell of the goal,
        else interpolated over the free cells around q. inf if none of them is free and
        connected to the goal."""
        q = np.asarray(q, float)
        if np.max(np.abs(q - self.q_goal)) <= self.grid.h:
            return float(np.linalg.norm(q - self.q_goal))
        flat, w = self._corners(q)
        d = self.dist[flat]
        ok = np.isfinite(d) & (w > 0)
        if not np.any(ok):
            return np.inf
        return float(np.dot(w[ok], d[ok]) / w[ok].sum())

"""
geodesic.py - shortest paths in joint (configuration) space on a grid, with
the heat method (Crane, Weischedel & Wardetzky, 2013) or with Dijkstra.

Idea in one paragraph
---------------------
Cover the joint space with a regular grid of cell size h (rad). Ask the same
collision checker the RRT uses which cells are free. Then compute, for every
free cell, the distance to the goal along free space (a "distance map"), and
walk downhill on it from the start. Two ways to get the map:

  heat      Crane's heat method: (1) let heat diffuse from the goal for a short
            time t = h^2, (2) keep only the DIRECTION the heat came from
            (X = -grad u / |grad u|), (3) find the function whose gradient best
            matches X (a Poisson equation). Two sparse linear solves.
  dijkstra  exact shortest path on the grid graph (26 neighbours per cell,
            edge length = joint-space distance). The reference the heat
            method is compared with.

Both see what the RRT sees: free cells come from the same collision checker
(same robot, obstacles, held object and safety margin), and the final path is
checked with PlanningProblem.edge_valid, the same continuous check the RRT
uses. A grid path that cuts a corner the grid missed is reported as a failure,
never hidden. A shortest path runs along the edge of the margin, so two
neighbouring free cells can each be just outside it while the straight step
between them dips inside. Grid cells therefore need extra clearance above the
margin: the planner tries each value of GEODESIC_EXTRA_MARGINS in turn and keeps
the first that gives a valid path (all attempts count in the planning time).
This makes geodesic paths slightly LONGER, so the comparison with the RRT is
conservative.

Limits (stated in the README):
  * the result is only as good as the grid (h = GEODESIC_CELL_RAD); grid paths
    zig-zag, so TaskPlanner shortcuts them exactly as it shortcuts RRT paths;
  * the grid has (range / h)^n cells: fine for this 3-joint arm, impossible
    for the 6 joints of a UR10e at a useful resolution;
  * a shortest path runs along the edge of the safety margin, by definition.

Needs scipy (sparse matrices, linear solvers and Dijkstra).
"""
import itertools
import time

import numpy as np

import config as cfg
from planner import MotionPlanner, PlannerResult

METHODS = ("heat", "dijkstra")


class Grid:
    """Regular grid over the joint limits, with cell size h (rad) on every axis."""

    def __init__(self, lower, upper, h):
        self.lower = np.asarray(lower, float)
        self.h = float(h)
        self.shape = tuple(int(np.floor((u - l) / self.h + 1e-9)) + 1 for l, u in zip(lower, upper))
        self.size = int(np.prod(self.shape))

    def points(self, flat=None):
        """Configurations of the cells (all, or the flat indices given)."""
        idx = np.arange(self.size) if flat is None else np.asarray(flat)
        return self.lower + self.h * np.stack(np.unravel_index(idx, self.shape), axis=-1)

    def neighbour_pairs(self, offsets, mask):
        """(i, j, length) for every pair of cells i, j = i + offset with both in `mask` (flat bool)."""
        grid_mask = mask.reshape(self.shape)
        out_i, out_j, out_len = [], [], []
        for off in offsets:
            src = tuple(slice(max(0, -o), s - max(0, o)) for o, s in zip(off, self.shape))
            dst = tuple(slice(max(0, o), s - max(0, -o)) for o, s in zip(off, self.shape))
            both = grid_mask[src] & grid_mask[dst]
            ids = np.arange(self.size).reshape(self.shape)
            i, j = ids[src][both], ids[dst][both]
            out_i.append(i)
            out_j.append(j)
            out_len.append(np.full(len(i), self.h * np.linalg.norm(off)))
        return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_len)


def _half_offsets(n, diagonal):
    """One offset of each +/- pair: the 3^n - 1 neighbours (diagonal) or the 2n face neighbours."""
    if not diagonal:
        return [tuple(int(k == a) for k in range(n)) for a in range(n)]
    offs = [o for o in itertools.product((-1, 0, 1), repeat=n) if any(o)]
    return [o for o in offs if next(x for x in o if x) > 0]


def grid_free(checker, grid, extra):
    """Free cells: within limits and more than the checker's margin + `extra` (m) away
    from everything. Uses the checker's fast test with its margin raised for the call.
    The final path is still checked with the checker's own margin."""
    margin = checker.margin
    checker.margin = margin + extra
    try:
        return checker.valid_batch(grid.points())
    finally:
        checker.margin = margin


# --------------------------------------------------------------------------- #
# Distance maps
# --------------------------------------------------------------------------- #
def heat_distance(grid, free, sources, t_factor=1.0):
    """Approximate geodesic distance from `sources` (flat cell indices) to every
    free cell connected to them, by the heat method. Returns an array of grid.size
    with +inf where a cell is blocked or not connected."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    h, n = grid.h, len(grid.shape)
    i, j, _ = grid.neighbour_pairs(_half_offsets(n, diagonal=False), free)
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(grid.size, grid.size)).tocsr()
    A = A + A.T
    _, label = connected_components(A, directed=False)
    keep = free & np.isin(label, label[sources])                 # the free region the goal is in
    cells = np.flatnonzero(keep)
    local = np.full(grid.size, -1)
    local[cells] = np.arange(len(cells))
    A = A[cells][:, cells]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (A - sp.diags(deg)) / h ** 2                             # graph Laplacian; obstacles = no flux (Neumann)
    m = len(cells)
    src = local[sources]

    # (1) heat flow for time t from the sources: (I - t L) u = delta
    t = t_factor * h ** 2
    delta = np.zeros(m)
    delta[src] = 1.0
    u = spsolve((sp.identity(m) - t * L).tocsc(), delta)

    # (2) normalised direction field X = -grad u / |grad u| (central differences where possible)
    grad = np.zeros((m, n))
    coords = np.stack(np.unravel_index(cells, grid.shape), axis=-1)
    for a in range(n):
        step = np.zeros(n, int)
        step[a] = 1
        up, down = coords + step, coords - step
        def neighbour(c):
            inside = np.all((c >= 0) & (c < np.array(grid.shape)), axis=1)
            flat = np.full(m, -1)
            flat[inside] = np.ravel_multi_index(tuple(c[inside].T), grid.shape)
            nb = np.full(m, -1)
            ok = flat >= 0
            nb[ok] = local[flat[ok]]
            return nb
        nu, nd = neighbour(up), neighbour(down)
        hu, hd = nu >= 0, nd >= 0
        both = hu & hd
        grad[both, a] = (u[nu[both]] - u[nd[both]]) / (2 * h)
        only_u, only_d = hu & ~hd, hd & ~hu
        grad[only_u, a] = (u[nu[only_u]] - u[only_u]) / h
        grad[only_d, a] = (u[only_d] - u[nd[only_d]]) / h
    norm = np.linalg.norm(grad, axis=1)
    X = np.zeros_like(grad)
    ok = norm > 0
    X[ok] = -grad[ok] / norm[ok, None]

    # (3) divergence of X (flux through the faces shared by two free cells), then L phi = div X
    div = np.zeros(m)
    li, lj, _ = grid.neighbour_pairs(_half_offsets(n, diagonal=False), keep)
    li, lj = local[li], local[lj]
    axis = np.argmax(np.abs(coords[lj] - coords[li]), axis=1)
    flux = 0.5 * (X[li, axis] + X[lj, axis]) / h                # X . n on the face from i to j
    np.add.at(div, li, flux)
    np.add.at(div, lj, -flux)
    # phi = 0 at the sources (Dirichlet), solve -L phi = -div on the rest
    rest = np.setdiff1d(np.arange(m), src)
    phi = np.zeros(m)
    phi[rest] = spsolve((-L[rest][:, rest]).tocsc(), -div[rest])
    out = np.full(grid.size, np.inf)
    out[cells] = phi
    return out


def dijkstra_distance(grid, free, sources):
    """Exact shortest-path distance on the grid graph (26 neighbours per cell in 3D).
    Returns an array of grid.size (+inf where unreachable)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    i, j, w = grid.neighbour_pairs(_half_offsets(len(grid.shape), diagonal=True), free)
    G = sp.coo_matrix((w, (i, j)), shape=(grid.size, grid.size)).tocsr()
    return dijkstra(G, directed=False, indices=np.asarray(sources), min_only=True)


def descend(grid, free, dist, start_cell, goal_cells, max_steps=None):
    """Cells from start_cell to a goal cell, each step to the free neighbour (26-connected)
    with the smallest distance, only while the distance decreases. None if it gets stuck."""
    n = len(grid.shape)
    offsets = np.array([o for o in itertools.product((-1, 0, 1), repeat=n) if any(o)])
    shape = np.array(grid.shape)
    goals = set(int(g) for g in goal_cells)
    path = [int(start_cell)]
    max_steps = max_steps or grid.size
    while path[-1] not in goals and len(path) < max_steps:
        c = np.array(np.unravel_index(path[-1], grid.shape))
        nb = c + offsets
        inside = np.all((nb >= 0) & (nb < shape), axis=1)
        flat = np.ravel_multi_index(tuple(nb[inside].T), grid.shape)
        flat = flat[free[flat]]
        if len(flat) == 0:
            return None
        best = flat[np.argmin(dist[flat])]
        if not dist[best] < dist[path[-1]]:
            return None
        path.append(int(best))
    return path if path[-1] in goals else None


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class GeodesicPlanner(MotionPlanner):
    """Same interface as RRTConnect: plan(start, goals, problem) -> PlannerResult.
    `iterations` = grid cells checked, `nodes` = free cells."""

    def __init__(self, method=None, cell=None, extras=None):
        self.method = method or cfg.GEODESIC_METHOD
        self.extras = tuple(float(e) for e in (cfg.GEODESIC_EXTRA_MARGINS if extras is None else extras))
        if self.method not in METHODS:
            raise ValueError(f"unknown geodesic method {self.method!r}; use one of {METHODS}")
        self.cell = float(cell or cfg.GEODESIC_CELL_RAD)
        self.name = f"Geodesic ({self.method}, {self.cell:g} rad grid)"
        # summed over every query of this planner: time to map free cells vs to build the distance map
        self.stats = {"grid_time_s": 0.0, "map_time_s": 0.0, "grid_builds": 0}

    def _attach(self, q, grid, free, reach, problem, k=200):
        """The nearest free grid cell in `reach` that the straight edge from q can reach."""
        cand = np.flatnonzero(free & reach)
        if len(cand) == 0:
            return None
        d = np.linalg.norm(grid.points(cand) - q, axis=1)
        for idx in cand[np.argsort(d)[:k]]:
            if problem.edge_valid(q, grid.points(idx)):
                return int(idx)
        return None

    def plan(self, start, goals, problem, max_iterations=None, rng=None):
        t0 = time.perf_counter()
        start = np.asarray(start, float)
        fail = lambda msg, it=0, nodes=0: PlannerResult(False, [], msg, it, nodes, time.perf_counter() - t0)
        if not problem.is_valid(start):
            return fail("Start configuration is in collision.")
        goals = [np.asarray(g, float) for g in goals]
        goal_ids = [k for k, g in enumerate(goals) if problem.is_valid(g)]
        if not goal_ids:
            return fail("Every goal configuration is in collision.")

        grid = Grid(problem.lower, problem.upper, self.cell)
        checked = 0
        for extra in self.extras:
            res = self._plan_on_grid(start, goals, goal_ids, problem, grid, extra)
            checked += grid.size
            if res.success or problem.cancelled():
                break
        res.iterations, res.time = checked, time.perf_counter() - t0
        return res

    def _plan_on_grid(self, start, goals, goal_ids, problem, grid, extra):
        fail = lambda msg, nodes=0: PlannerResult(False, [], msg, grid.size, nodes)
        t0 = time.perf_counter()
        free = grid_free(problem.checker, grid, extra)
        self.stats["grid_time_s"] += time.perf_counter() - t0
        self.stats["grid_builds"] += 1
        n_free = int(free.sum())
        if problem.cancelled():
            return fail("Planning cancelled.", n_free)
        everywhere = np.ones(grid.size, bool)
        where = f"(cell {self.cell:g} rad, +{extra:g} m)"

        # goal cells: each valid goal posture attached to a nearby free cell
        goal_cell = {}
        for k in goal_ids:
            c = self._attach(goals[k], grid, free, everywhere, problem)
            if c is not None:
                goal_cell.setdefault(c, k)
        if not goal_cell:
            return fail(f"No free grid cell next to any goal {where}.", n_free)
        sources = np.array(sorted(goal_cell))

        t0 = time.perf_counter()
        if self.method == "heat":
            dist = heat_distance(grid, free, sources)
        else:
            dist = dijkstra_distance(grid, free, sources)
        self.stats["map_time_s"] += time.perf_counter() - t0
        if problem.cancelled():
            return fail("Planning cancelled.", n_free)

        start_cell = self._attach(start, grid, free, np.isfinite(dist), problem)
        if start_cell is None:
            return fail(f"The start is not connected to any goal on the grid {where}.", n_free)
        cells = descend(grid, free, dist, start_cell, sources)
        if cells is None:
            return fail(f"Descent on the {self.method} distance map got stuck {where}.", n_free)
        k = goal_cell[cells[-1]]
        path = [start] + list(grid.points(cells)) + [goals[k].copy()]
        for a, b in zip(path[:-1], path[1:]):
            if not problem.edge_valid(a, b):
                return fail(f"The grid path crosses the safety margin between two free cells {where}.", n_free)
        return PlannerResult(True, path, f"{self.name} found a path {where}.", grid.size, n_free, 0.0, k)

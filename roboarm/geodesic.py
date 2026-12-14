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
import copy
import itertools
from collections import OrderedDict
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


def scene_key(checker, grid, extra):
    """Fingerprint of everything that decides which grid cells are free: the robot's
    geometry and limits, the obstacles, the held object, the gripper opening, the
    margins and the grid. Two queries with the same key see exactly the same free
    cells. None if the checker does not expose these values (then nothing is cached)."""
    import hashlib
    try:
        robot = checker.robot
        held = checker.held
        parts = [robot.base, robot.lengths, robot.radii, robot.lower, robot.upper,
                 [robot.wrist_offset, robot.tcp_offset, robot.finger_length, robot.finger_radius,
                  robot.palm_radius, checker.finger_offset, checker.margin, float(extra), grid.h],
                 grid.lower, grid.shape, checker.edge_a, checker.edge_b, checker.ignore, checker.pairs]
        if held is not None:
            parts += [held.half_size, held.rel_pos, [held.rel_angle]]
    except AttributeError:
        return None
    digest = hashlib.sha1()
    for p in parts:
        a = np.ascontiguousarray(np.asarray(p, float))
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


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
class HeatSolver:
    """The heat method with its two matrices factorised ONCE for a fixed set of free cells.

    Both linear systems of the heat method depend only on which cells are free,
    not on where the goal is (Crane et al. 2013, section 3.2: "prefactorization"):

      (1) heat flow       (I - t L) u = delta_goal
      (3) Poisson         L phi = div X

    So the expensive part (an LU factorisation of each matrix) is done here, in the
    constructor, and every call to distance(goal) only does cheap forward and back
    substitutions. A goal that moves while the obstacles stay put costs little; an
    obstacle that moves changes the free cells, so a new HeatSolver is needed.

    Poisson is solved with "no flux" (Neumann) conditions everywhere, so its matrix
    does not depend on the goal either: phi is then only known up to a constant per
    connected free region, so one cell per region is pinned to 0 (an "anchor") and,
    after solving, phi is shifted so the closest goal cell of each region reads 0.
    """

    def __init__(self, grid, free, t_factor=1.0, cost=None):
        """cost: optional array of grid.size, >= 1 on free cells: how much a unit step
        through each cell costs (the "repulsive" metric, see repulsion.py). None (or all
        ones) gives the ordinary geodesic distance, exactly as before."""
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse.linalg import splu

        t0 = time.perf_counter()
        self.grid, self.free = grid, np.asarray(free, bool)
        h, n = grid.h, len(grid.shape)
        self.cells = np.flatnonzero(self.free)
        m = self.m = len(self.cells)
        self.local = np.full(grid.size, -1)
        self.local[self.cells] = np.arange(m)

        # face neighbours between free cells (local indices) and the axis they differ in
        i, j, _ = grid.neighbour_pairs(_half_offsets(n, diagonal=False), self.free)
        li, lj = self.local[i], self.local[j]
        coords = np.stack(np.unravel_index(self.cells, grid.shape), axis=-1)
        self.face_i, self.face_j = li, lj
        self.face_axis = np.argmax(np.abs(coords[lj] - coords[li]), axis=1)

        A = sp.coo_matrix((np.ones(len(li)), (li, lj)), shape=(m, m)).tocsr()
        A = A + A.T                                              # adjacency of free cells
        deg = np.asarray(A.sum(axis=1)).ravel()
        L = ((A - sp.diags(deg)) / h ** 2).tocsc()               # graph Laplacian; obstacles = no flux
        self.n_regions, self.region = connected_components(A, directed=False)

        # Repulsive metric (optional): a step through an expensive cell is "longer". Heat
        # then flows less easily through it (conductance 1 / c^2 on each face), and in
        # step (2) the unit direction is stretched to length c, so that |grad phi| ~ c:
        # phi is the distance in the metric c * (ordinary length). With c = 1 nothing changes.
        self._L = L
        self.c = self._check_cost(cost)
        self.stretch = self.c                                    # length of X in step (2)

        # neighbour of every cell one step up / down each axis (-1 = blocked or off the grid)
        shape = np.array(grid.shape)
        self.up = np.full((n, m), -1)
        self.down = np.full((n, m), -1)
        for a in range(n):
            for sign, out in ((1, self.up), (-1, self.down)):
                c = coords.copy()
                c[:, a] += sign
                inside = np.all((c >= 0) & (c < shape), axis=1)
                flat = np.ravel_multi_index(tuple(c[inside].T), grid.shape)
                out[a, inside] = self.local[flat]

        # (1) heat flow matrix, (3) Poisson matrix with one anchor cell per region removed
        self.t = t_factor * h ** 2
        self._heat = self._heat_factor(self.c)
        anchors = np.unique(self.region, return_index=True)[1]
        self.rest = np.setdiff1d(np.arange(m), anchors)
        self._poisson = splu((-L[self.rest][:, self.rest]).tocsc()) if len(self.rest) else None
        self.build_time = time.perf_counter() - t0
        self.queries = 0

    def _check_cost(self, cost):
        c = np.ones(self.m) if cost is None else np.asarray(cost, float)[self.cells]
        if np.any(~np.isfinite(c)) or np.any(c < 1.0 - 1e-12):
            raise ValueError("cost must be finite and >= 1 on every free cell")
        return c

    def _heat_factor(self, c):
        """LU factorisation of the heat-flow matrix (I - t L_c), where L_c is the Laplacian
        with conductance 1 / c^2 on each face (c = mean cost of its two cells)."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        m, h = self.m, self.grid.h
        L_heat = self._L
        if not np.all(c == 1.0):
            li, lj = self.face_i, self.face_j
            w = 1.0 / (0.5 * (c[li] + c[lj])) ** 2
            W = sp.coo_matrix((w, (li, lj)), shape=(m, m)).tocsr()
            W = W + W.T
            L_heat = ((W - sp.diags(np.asarray(W.sum(axis=1)).ravel())) / h ** 2).tocsc()
        return splu((sp.identity(m, format="csc") - self.t * L_heat).tocsc())

    def reweighted(self, cost, blocked=None):
        """A copy of this solver for a NEW metric on the SAME free cells (e.g. a person
        who moved): it shares the free cells, the neighbours and the Poisson
        factorisation, and only factorises the heat-flow matrix again.

        blocked: optional bool array of grid.size. Blocked cells stay in the matrices
        but act as an obstacle: give them a very large cost (heat hardly enters them)
        and X = 0 there in step (2), so they add no "distance" of their own. Paths
        must still avoid them (descend on free & ~blocked).
        """
        t0 = time.perf_counter()
        new = copy.copy(self)
        new.c = self._check_cost(cost)
        new.stretch = new.c.copy()
        if blocked is not None:
            b = np.asarray(blocked, bool)[self.cells]
            new.stretch[b] = 0.0
        new._heat = new._heat_factor(new.c)
        new.queries = 0
        new.build_time = time.perf_counter() - t0
        return new

    def distance(self, sources):
        """Geodesic distance from `sources` (flat cell indices of the grid) to every free
        cell. Returns an array of grid.size, +inf where a cell is blocked or not
        connected to any source. Only substitutions: the matrices are already factorised."""
        h, n, m = self.grid.h, len(self.grid.shape), self.m
        src = self.local[np.asarray(sources, int)]
        if np.any(src < 0):
            raise ValueError("every source must be a free cell")
        self.queries += 1

        # (1) let heat flow from the sources for a short time t
        delta = np.zeros(m)
        delta[src] = 1.0
        u = self._heat.solve(delta)

        # (2) keep only the direction: X = -grad u / |grad u| (central differences where possible)
        grad = np.zeros((m, n))
        for a in range(n):
            nu, nd = self.up[a], self.down[a]
            hu, hd = nu >= 0, nd >= 0
            both, only_u, only_d = hu & hd, hu & ~hd, hd & ~hu
            grad[both, a] = (u[nu[both]] - u[nd[both]]) / (2 * h)
            grad[only_u, a] = (u[nu[only_u]] - u[only_u]) / h
            grad[only_d, a] = (u[only_d] - u[nd[only_d]]) / h
        norm = np.linalg.norm(grad, axis=1)
        X = np.zeros_like(grad)
        ok = norm > 0
        X[ok] = -grad[ok] / norm[ok, None] * self.stretch[ok, None]

        # (3) divergence of X (flux through the faces shared by two free cells), then L phi = div X
        fi, fj, ax = self.face_i, self.face_j, self.face_axis
        flux = 0.5 * (X[fi, ax] + X[fj, ax]) / h                 # X . n on the face from i to j
        div = np.zeros(m)
        np.add.at(div, fi, flux)
        np.add.at(div, fj, -flux)
        phi = np.zeros(m)
        if self._poisson is not None:
            phi[self.rest] = self._poisson.solve(-div[self.rest])

        # shift each region so its closest source reads 0; regions without a source -> inf
        out_local = np.full(m, np.inf)
        for r in np.unique(self.region[src]):
            in_r = self.region == r
            out_local[in_r] = phi[in_r] - phi[src[self.region[src] == r]].min()
        out = np.full(self.grid.size, np.inf)
        out[self.cells] = out_local
        return out


def heat_distance(grid, free, sources, t_factor=1.0, cost=None):
    """Approximate geodesic distance from `sources` (flat cell indices) to every
    free cell connected to them, by the heat method. Returns an array of grid.size
    with +inf where a cell is blocked or not connected. One-off use: builds a
    HeatSolver (two factorisations) and asks it once."""
    return HeatSolver(grid, free, t_factor, cost).distance(sources)


def dijkstra_distance(grid, free, sources, cost=None):
    """Exact shortest-path distance on the grid graph (26 neighbours per cell in 3D).
    With `cost` (array of grid.size, >= 1 on free cells) each edge is weighted by the
    mean cost of its two cells: the exact answer for the repulsive metric on the grid.
    Returns an array of grid.size (+inf where unreachable)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    i, j, w = grid.neighbour_pairs(_half_offsets(len(grid.shape), diagonal=True), free)
    if cost is not None:
        cost = np.asarray(cost, float)
        w = w * 0.5 * (cost[i] + cost[j])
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

    def __init__(self, method=None, cell=None, extras=None, repulsion=None):
        """repulsion: optional object with .key (str) and __call__(grid, free) -> cost
        array (see repulsion.PersonRepulsion). Without it the planner is unchanged."""
        self.method = method or cfg.GEODESIC_METHOD
        self.repulsion = repulsion
        self.extras = tuple(float(e) for e in (cfg.GEODESIC_EXTRA_MARGINS if extras is None else extras))
        if self.method not in METHODS:
            raise ValueError(f"unknown geodesic method {self.method!r}; use one of {METHODS}")
        self.cell = float(cell or cfg.GEODESIC_CELL_RAD)
        self.name = f"Geodesic ({self.method}, {self.cell:g} rad grid)"
        # summed over every query of this planner: time to map free cells vs to build the distance map
        self.stats = {"grid_time_s": 0.0, "map_time_s": 0.0, "grid_builds": 0, "cache_hits": 0}
        # Scenes already mapped BY THIS PLANNER (scene_key -> free cells and, for heat, the
        # factorised HeatSolver), most recently used last. Kept per planner, not shared, so a
        # new planner (e.g. each benchmark run) always starts cold and is timed fairly.
        self.cache_size = int(cfg.GEODESIC_CACHE_SIZE)
        self._cache = OrderedDict()

    def _scene(self, checker, grid, extra):
        """Free cells (and a lazily built HeatSolver slot) for this scene, from the cache
        if the same scene was mapped before."""
        key = scene_key(checker, grid, extra) if self.cache_size > 0 else None
        if key is not None and self.repulsion is not None:
            key += "|" + self.repulsion.key
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            self.stats["cache_hits"] += 1
            return self._cache[key]
        t0 = time.perf_counter()
        entry = {"free": grid_free(checker, grid, extra), "solver": None, "cost": None}
        if self.repulsion is not None:
            entry["cost"] = self.repulsion(grid, entry["free"], checker)
        self.stats["grid_time_s"] += time.perf_counter() - t0
        self.stats["grid_builds"] += 1
        if key is not None:
            self._cache[key] = entry
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return entry

    def clear_cache(self):
        self._cache.clear()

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
        scene = self._scene(problem.checker, grid, extra)
        free = scene["free"]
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
            if scene["solver"] is None:                           # factorise once per scene
                scene["solver"] = HeatSolver(grid, free, cost=scene["cost"])
            dist = scene["solver"].distance(sources)
        else:
            dist = dijkstra_distance(grid, free, sources, cost=scene["cost"])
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

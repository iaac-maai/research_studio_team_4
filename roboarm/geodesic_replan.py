"""
geodesic_replan.py - replan around a MOVING person with the heat method,
plain ("heat") or with the repulsive cost of repulsion.py ("repulsive").

Why this is cheap enough to do while the arm moves
--------------------------------------------------
The heat method solves two sparse linear systems (geodesic.HeatSolver):

  (1) heat flow   (I - t L_c) u = delta_goal     L_c depends on the METRIC (the cost c)
  (3) Poisson     L phi = div X                  L depends only on WHICH CELLS ARE FREE

The tables do not move, so the free cells of the static scene - and with them
the Poisson matrix - are computed and factorised once (per gripper state and
extra clearance), then reused. When the person moves, only two things change:

  * the cost of every free cell: 1 + beta / gap^2 (repulsive) or 1 (heat), and
  * which cells are too close to the person (closer than the safety margin):
    those are "blocked". They stay in the matrices but get a very large cost
    (heat hardly flows into them) and no length of their own in step (2);
    the path may not enter them. This is an approximation of removing them:
    the distance VALUE behind a blocked zone is underestimated, but the path
    that descends the map goes around it and, in tests/test_geodesic_replan.py,
    is within 4 % of the exact grid shortest path (Dijkstra with the cells removed).
    Removing them exactly would mean factorising the Poisson matrix again too
    (about twice the time per query).

So a replanning query = arm-person gap for every free cell (one vectorised
distance computation), ONE new LU factorisation (the heat matrix), two
substitutions, a descent on the distance map, the same continuous edge check
the RRT uses, and shortcutting (cost-aware for the repulsive metric, so the
shortcut does not pull the path back towards the person).

The one-off static map (about 1 s per gripper state and extra clearance on a
MacBook at the 0.08 rad grid) is reported apart as `prep_s`: it does not depend
on the person, so it can be computed when the plan is made, before the arm
starts. Every per-query cost is measured and can be charged to the robot
(REPLAN_TIME_CHARGE = "measured").

Limits: same as geodesic.py (3-joint arm, grid resolution, one snapshot of the
person per query - no prediction). With a directional / predicted margin the
grid uses a conservative stand-in (gap to the body minus the sweep length);
the final path is always checked with the exact safety shapes.
"""
import time
from collections import OrderedDict

import numpy as np

import config as cfg
import geodesic as g
from collision import CollisionChecker
from planner import PlanningProblem, shortcut_path
from repulsion import PersonRepulsion, arm_person_gap, cost_aware_shortcut

KINDS = ("heat", "repulsive")


def _safety_parts(humans, t, margin):
    """For each moving body: (body to measure the gap to, conservative sweep length,
    required separation), as human_aware's safety shapes use them."""
    from human_aware import _swept_body, safety_margin
    out = []
    for h in humans:
        body, dx = _swept_body(h, t, margin)
        out.append((body, abs(float(dx)), safety_margin(h, t, margin)))
    return out


class _BodiesRepulsion(PersonRepulsion):
    """PersonRepulsion for several moving bodies at one instant: the gap is the
    smallest over all of them. Used by the cost-aware shortcut."""

    def __init__(self, parts, beta, t, eps=0.02, cap=50.0):
        self.parts, self.t = parts, float(t)
        self.beta, self.eps, self.cap = float(beta), float(eps), float(cap)

    def gap(self, Q, checker=None):
        robot, finger, held = checker.robot, checker.finger_offset, checker.held
        return np.min([arm_person_gap(robot, body, Q, finger, held, self.t) - dx
                       for body, dx, _ in self.parts], axis=0)


class GeodesicReplanner:
    """Replanning queries on the joint-space grid with a person who moves.

    kind "heat":      shortest path that avoids the person's safety zone
    kind "repulsive": same, in the metric 1 + beta / gap^2 (keeps away from the person)
    """

    def __init__(self, kind="repulsive", beta=None, cell=None, extras=None, block_cost=1e3,
                 cache_size=None):
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; use one of {KINDS}")
        self.kind = kind
        self.beta = float(cfg.REPULSIVE_BETA if beta is None else beta) if kind == "repulsive" else 0.0
        self.cell = float(cell or cfg.GEODESIC_CELL_RAD)
        self.extras = tuple(float(e) for e in (cfg.GEODESIC_EXTRA_MARGINS if extras is None else extras))
        self.block_cost = float(block_cost)
        self.cache_size = int(8 if cache_size is None else cache_size)   # 2 gripper states x 3 extra margins fit
        self._cache = OrderedDict()
        self.stats = {"prep_s": 0.0, "static_builds": 0, "queries": 0}

    # ------------------------------------------------------------ static part
    def _static(self, checker, grid, extra):
        """Free cells of the static scene, their poses and a HeatSolver (both matrices
        factorised for cost 1), from the cache when this scene was mapped before."""
        key = g.scene_key(checker, grid, extra)
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        t0 = time.perf_counter()
        free = g.grid_free(checker, grid, extra)
        cells = np.flatnonzero(free)
        entry = {"free": free, "cells": cells, "points": grid.points(cells),
                 "solver": g.HeatSolver(grid, free) if len(cells) else None}
        self.stats["prep_s"] += time.perf_counter() - t0
        self.stats["static_builds"] += 1
        if key is not None and self.cache_size > 0:
            self._cache[key] = entry
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return entry

    # ------------------------------------------------------------ query
    def plan(self, robot, env, q, goal, held, rng, margin=None, shortcut_iterations=None):
        """Path from q to goal avoiding the static obstacles and every moving body of
        env (at env.time) with its safety shape. Returns (path or None, message, prep_s):
        prep_s = seconds spent building static maps during this call (not part of
        the per-query cost; see the module docstring)."""
        from human_aware import _SafetyShape
        margin = cfg.HUMAN_MARGIN if margin is None else margin
        shortcut_iterations = cfg.SHORTCUT_ITERATIONS if shortcut_iterations is None else shortcut_iterations
        prep0 = self.stats["prep_s"]
        self.stats["queries"] += 1
        t = env.time
        closed = held is not None
        static_scene = env.without_humans()
        static = CollisionChecker(robot, static_scene, held, gripper_closed=closed, margin=cfg.PLANNING_MARGIN)
        scene = env.without_humans()
        scene.humans = [_SafetyShape(h, t, margin) for h in env.humans]
        scene.time = t
        free_chk = CollisionChecker(robot, scene, held, gripper_closed=closed, margin=cfg.PLANNING_MARGIN)
        tight = CollisionChecker(robot, scene, held, gripper_closed=closed, margin=cfg.SAFETY_MARGIN)
        q, goal = np.asarray(q, float), np.asarray(goal, float)
        done = lambda path, msg: (path, msg, self.stats["prep_s"] - prep0)
        if not tight.is_valid(q):
            return done(None, "a moving body (person or cart) is too close to the arm")
        if not tight.is_valid(goal):
            return done(None, "a moving body (person or cart) blocks the end of the motion")
        checker = free_chk if (free_chk.is_valid(q) and free_chk.is_valid(goal)) else tight
        problem = PlanningProblem(checker, robot.lower, robot.upper)
        grid = g.Grid(robot.lower, robot.upper, self.cell)
        parts = _safety_parts(env.humans, t, margin)
        message = "no grid attempt"
        for extra in self.extras:
            path, message = self._on_grid(static, problem, grid, extra, parts, t, q, goal, checker)
            if path is not None:
                break
        else:
            return done(None, message)
        if shortcut_iterations > 0:
            if self.beta > 0 and parts:
                rep = _BodiesRepulsion(parts, self.beta, t)
                path = cost_aware_shortcut(path, problem.edge_valid, rep, checker, shortcut_iterations, rng)
            else:
                path = shortcut_path(path, problem.edge_valid, shortcut_iterations, rng)
        return done(np.array(path), "ok")

    def retreat(self, robot, env, q, goal, held, rng, wait_gap=None, margin=None, tries=4):
        """Where to WAIT when the person blocks the end of the motion: the free grid pose
        nearest to q (in joint space) whose gap to every moving body is at least wait_gap,
        reached by a path that keeps the safety margin (this planner's metric), followed by
        a path from there to `goal` that avoids only the static obstacles (the person is
        checked again by the guard before the arm moves on).
        Returns (to_wait, tail, message, prep_s): to_wait and tail are None on failure."""
        wait_gap = cfg.WAIT_GAP if wait_gap is None else wait_gap
        margin = cfg.HUMAN_MARGIN if margin is None else margin
        prep0 = self.stats["prep_s"]
        out = lambda a, b, msg: (a, b, msg, self.stats["prep_s"] - prep0)
        closed = held is not None
        static = CollisionChecker(robot, env.without_humans(), held, gripper_closed=closed,
                                  margin=cfg.PLANNING_MARGIN)
        grid = g.Grid(robot.lower, robot.upper, self.cell)
        entry = self._static(static, grid, self.extras[0])
        if entry["solver"] is None:
            return out(None, None, "no free grid cell")
        parts = _safety_parts(env.humans, env.time, margin)
        if not parts:
            return out(None, None, "nobody to keep away from")
        P = entry["points"]
        gap = np.min([arm_person_gap(robot, body, P, static.finger_offset, held, env.time) - dx
                      for body, dx, _ in parts], axis=0)
        cand = np.flatnonzero(gap >= wait_gap)
        if len(cand) == 0:
            return out(None, None, f"no free pose {wait_gap:g} m from the person")
        order = cand[np.argsort(np.linalg.norm(P[cand] - np.asarray(q, float), axis=1))]
        static_only = env.without_humans()
        static_only.time = env.time
        for k in order[:tries]:
            q_wait = P[k]
            to_wait, msg, _ = self.plan(robot, env, q, q_wait, held, rng, margin)
            if to_wait is None:
                continue
            tail, msg, _ = self.plan(robot, static_only, q_wait, goal, held, rng, margin)
            if tail is not None:
                return out(to_wait, tail, "ok")
        return out(None, None, "no reachable waiting pose")

    def _on_grid(self, static, problem, grid, extra, parts, t, q, goal, checker):
        where = f"(cell {self.cell:g} rad, +{extra:g} m)"
        entry = self._static(static, grid, extra)
        if entry["solver"] is None:
            return None, f"no free grid cell {where}"
        cells, P = entry["cells"], entry["points"]
        # gap from every free cell to the nearest moving body, and the slack above its margin
        gaps = (np.array([arm_person_gap(checker.robot, body, P, checker.finger_offset, checker.held, t) - dx
                          for body, dx, _ in parts]) if parts else np.full((1, len(cells)), np.inf))
        need = np.array([req for _, _, req in parts])[:, None] if parts else np.zeros((1, 1))
        slack = (gaps - need).min(axis=0)
        gap = gaps.min(axis=0)
        blocked_local = slack < checker.margin + extra
        if self.beta > 0:
            c_local = np.minimum(1.0 + self.beta / np.maximum(gap, 0.02) ** 2, 50.0)
        else:
            c_local = np.ones(len(cells))
        c_local[blocked_local] = self.block_cost
        cost = np.ones(grid.size)
        cost[cells] = c_local
        blocked = np.zeros(grid.size, bool)
        blocked[cells[blocked_local]] = True
        ok = entry["free"] & ~blocked
        everywhere = np.ones(grid.size, bool)

        goal_cell = self._attach(goal, grid, ok, everywhere, problem)
        if goal_cell is None:
            return None, f"no free grid cell next to the goal {where}"
        solver = entry["solver"].reweighted(cost, blocked)
        dist = solver.distance([goal_cell])
        start_cell = self._attach(q, grid, ok, np.isfinite(dist), problem)
        if start_cell is None:
            return None, f"the start is not connected to the goal on the grid {where}"
        path_cells = g.descend(grid, ok, dist, start_cell, [goal_cell])
        if path_cells is None:
            # The blocked-cell approximation can leave a dip the descent cannot leave.
            # Fall back to the exact map: blocked cells removed, both matrices factorised
            # again (about twice the time; counted in the query time like everything else).
            self.stats["exact_fallbacks"] = self.stats.get("exact_fallbacks", 0) + 1
            dist = g.HeatSolver(grid, ok, cost=np.where(ok, cost, 1.0)).distance([goal_cell])
            if np.isfinite(dist[start_cell]):
                path_cells = g.descend(grid, ok, dist, start_cell, [goal_cell])
        if path_cells is None:
            return None, f"descent on the distance map got stuck {where}"
        path = [q] + list(grid.points(path_cells)) + [goal.copy()]
        for a, b in zip(path[:-1], path[1:]):
            if not problem.edge_valid(a, b):
                return None, f"the grid path crosses a safety margin {where}"
        return path, "ok"

    @staticmethod
    def _attach(q, grid, free, reach, problem, k=200):
        """Nearest cell of free & reach that the straight edge from q can reach."""
        cand = np.flatnonzero(free & reach)
        if len(cand) == 0:
            return None
        d = np.linalg.norm(grid.points(cand) - q, axis=1)
        for idx in cand[np.argsort(d)[:k]]:
            if problem.edge_valid(q, grid.points(idx)):
                return int(idx)
        return None

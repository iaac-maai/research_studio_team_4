"""
repulsion.py - a "repulsive" cost on the joint-space grid, inspired by
Repulsive Shells (Sassen, Schumacher, Rumpf & Crane, ACM TOG 2024).

Idea
----
In Repulsive Shells, collisions are not handled by braking: the metric itself
makes nearby states expensive ("infinitely tall mountains"), so the shortest
path bends away early. Here we do a much simpler version of that on our grid:

    cost(q) = 1 + beta / max(d(q), eps)^2      (capped at `cap`)

where d(q) is the gap (m) between the arm at pose q and the person's body.
The geodesic planner then minimises the integral of cost along the path
(geodesic.py: weighted heat method, or weighted Dijkstra as ground truth).
beta = 0 gives cost 1 everywhere: exactly the ordinary planner.

What it is NOT (limits): the person is static (one snapshot); the arm is our
planar 3-joint model; the metric lives on a grid of joint angles; the person
stays a hard obstacle too (with its safety margin) - the cost only shapes the
path in the free space around it. It is "inspired by" the paper, not its method.
"""
import hashlib

import numpy as np

from geometry import segment_segment_distance


def arm_person_gap(robot, human, Q, finger_offset, held=None, t=0.0):
    """(B,) gap in metres between every robot part (capsules) and the person's
    body (a capsule) for each configuration in Q. <= 0 means contact."""
    Q = np.atleast_2d(np.asarray(Q, float))
    sa, sb, radii = robot.collision_parts(Q, finger_offset, held)
    a, b = human.axis(t)
    d = segment_segment_distance(sa, sb, a, b)                     # (B, S)
    return (d - radii[None, :]).min(axis=1) - human.radius


class PersonRepulsion:
    """Cost field for GeodesicPlanner(repulsion=...). Call it with (grid, free)."""

    def __init__(self, robot, human, beta, finger_offset=None, held=None, t=0.0,
                 eps=0.02, cap=50.0, chunk=20000):
        self.robot, self.human, self.held, self.t = robot, human, held, float(t)
        self.beta, self.eps, self.cap, self.chunk = float(beta), float(eps), float(cap), int(chunk)
        if finger_offset is None:
            finger_offset = robot.finger_closed if held is not None else robot.finger_open
        self.finger_offset = float(finger_offset)
        a, b = human.axis(self.t)
        digest = hashlib.sha1(np.concatenate([a, b, [human.radius, self.beta, self.eps, self.cap,
                                                    self.finger_offset]]).tobytes())
        self.key = "repulsion:" + digest.hexdigest()
        self.last_time = 0.0

    def cost_of_gap(self, gap):
        gap = np.asarray(gap, float)
        if self.beta == 0.0:
            return np.ones_like(gap)
        return np.minimum(1.0 + self.beta / np.maximum(gap, self.eps) ** 2, self.cap)

    def _parts(self, checker=None):
        """(robot, finger_offset, held) to use: the checker's own when it is given (so the
        cost follows what the arm carries in each phase of a task), else this object's."""
        if checker is not None and hasattr(checker, "finger_offset"):
            return checker.robot, checker.finger_offset, checker.held
        return self.robot, self.finger_offset, self.held

    def gap(self, Q, checker=None):
        robot, finger, held = self._parts(checker)
        return arm_person_gap(robot, self.human, Q, finger, held, self.t)

    def __call__(self, grid, free, checker=None):
        import time
        t0 = time.perf_counter()
        cost = np.ones(grid.size)
        cells = np.flatnonzero(free)
        if self.beta != 0.0:
            for k in range(0, len(cells), self.chunk):
                part = cells[k:k + self.chunk]
                cost[part] = self.cost_of_gap(self.gap(grid.points(part), checker))
        self.last_time = time.perf_counter() - t0
        return cost

    def path_cost(self, path, checker=None, samples=10):
        """(integral of cost along the joint-space path, smallest gap) for a list of poses."""
        P = np.asarray(path, float)
        if len(P) < 2:
            g = self.gap(P, checker)
            return 0.0, float(g.min())
        dense = densify_path(P, samples)
        steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        gap = self.gap(dense, checker)
        c = self.cost_of_gap(gap)
        return float(np.sum(steps * 0.5 * (c[:-1] + c[1:]))), float(gap.min())


def densify_path(P, samples=10):
    """The poses of P with `samples` evenly spaced poses on every segment (end included)."""
    P = np.asarray(P, float)
    return np.concatenate([a + np.linspace(0, 1, samples, endpoint=False)[:, None] * (b - a)
                           for a, b in zip(P[:-1], P[1:])] + [P[-1:]])


def cost_aware_shortcut(path, edge_valid, repulsion, checker, iterations, rng):
    """Like planner.shortcut_path, but a shortcut is only taken if it is collision-free
    AND does not make the motion more "repulsive-expensive" than the part it replaces
    AND does not bring the arm closer to the person than that part did. An ordinary
    shortcut would straighten the path back towards the person."""
    path = [np.asarray(q, float) for q in path]
    for _ in range(iterations):
        if len(path) < 3:
            break
        seg = np.linalg.norm(np.diff(np.array(path), axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        if total < 1e-9:
            break
        s1, s2 = np.sort(rng.uniform(0.0, total, 2))
        i1 = int(np.searchsorted(cum, s1, side="right") - 1)
        i2 = int(np.searchsorted(cum, s2, side="right") - 1)
        i1, i2 = min(i1, len(path) - 2), min(i2, len(path) - 2)
        if i1 == i2:
            continue
        q1 = path[i1] + (path[i1 + 1] - path[i1]) * (s1 - cum[i1]) / max(seg[i1], 1e-12)
        q2 = path[i2] + (path[i2 + 1] - path[i2]) * (s2 - cum[i2]) / max(seg[i2], 1e-12)
        if not edge_valid(q1, q2):
            continue
        old_cost, old_gap = repulsion.path_cost([q1] + path[i1 + 1:i2 + 1] + [q2], checker)
        new_cost, new_gap = repulsion.path_cost([q1, q2], checker)
        if new_cost <= old_cost + 1e-12 and new_gap >= old_gap - 1e-9:
            path = path[:i1 + 1] + [q1, q2] + path[i2 + 1:]
    clean = [path[0]]
    for q in path[1:]:
        if np.linalg.norm(q - clean[-1]) > 1e-6:
            clean.append(q)
    return clean


def static_person(x, name="Person", **kw):
    """A person standing still at floor position x (m)."""
    from human import Human, Trajectory
    return Human(name, Trajectory([0.0, 1.0], [x, x]), **kw)

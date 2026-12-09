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

    def __call__(self, grid, free):
        import time
        t0 = time.perf_counter()
        cost = np.ones(grid.size)
        cells = np.flatnonzero(free)
        if self.beta != 0.0:
            for k in range(0, len(cells), self.chunk):
                part = cells[k:k + self.chunk]
                gap = arm_person_gap(self.robot, self.human, grid.points(part), self.finger_offset,
                                     self.held, self.t)
                cost[part] = self.cost_of_gap(gap)
        self.last_time = time.perf_counter() - t0
        return cost


def static_person(x, name="Person", **kw):
    """A person standing still at floor position x (m)."""
    from human import Human, Trajectory
    return Human(name, Trajectory([0.0, 1.0], [x, x]), **kw)

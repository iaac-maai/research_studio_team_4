"""
ur10e.py - the real UR10e (6 joints) next to the planar 3-joint model.

Forward kinematics uses the manufacturer's standard DH parameters
(profiles.UR10E_DH; source: Universal Robots, "DH Parameters for calculations
of kinematics and dynamics", table "UR10e/UR12e").

How the plane of the 2D model sits in the robot's base frame
------------------------------------------------------------
With the base joint at 0 and wrist 2 at +90 degrees, shoulder, elbow and
wrist 1 move the arm in the robot's x-z plane, at a constant sideways distance
-d4 (y = -0.17415 m). Seen from that side:

    2D x  = -(robot x)          2D y = robot z + mount height
    2D joint angles  q2d = -(UR shoulder, elbow, wrist 1)

The tests check this against the DH model (tests/test_ur10e_profile.py).
"""
import numpy as np

from profiles import UR10E_DH, UR10E_MOUNT_HEIGHT

A = np.array(UR10E_DH["a"], float)
D = np.array(UR10E_DH["d"], float)
ALPHA = np.array(UR10E_DH["alpha_halfpi"], float) * np.pi / 2

BASE_ANGLE = 0.0            # joint 1 (rad): fixed, puts the arm's plane in the robot's x-z plane
WRIST2_ANGLE = np.pi / 2    # joint 5 (rad): fixed, keeps the tool axis in that plane


def dh_frames(q):
    """4x4 transforms of frames 0..6 (base to flange) for UR joint angles q (6,), in metres."""
    q = np.asarray(q, float)
    if q.shape != (6,):
        raise ValueError("q must have 6 joint angles")
    T = np.eye(4)
    frames = [T.copy()]
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i])
        ca, sa = np.cos(ALPHA[i]), np.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct],
                          [st, ct * ca, -ct * sa, A[i] * st],
                          [0.0, sa, ca, D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
        frames.append(T.copy())
    return frames


def flange_pose(q):
    """4x4 transform of the tool flange in the robot's base frame."""
    return dh_frames(q)[-1]


def to_plane(point):
    """A point in the robot's base frame (x, y, z) -> (x, y) of the 2D model."""
    x, _, z = np.asarray(point, float)[:3]
    return np.array([-x, z + UR10E_MOUNT_HEIGHT])

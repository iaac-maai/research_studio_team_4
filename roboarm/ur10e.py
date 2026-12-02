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


# --------------------------------------------------------------------------- #
# Joint limits. Universal Robots' e-Series page (universal-robots.com/products/
# e-series/, read 2026-12-01) states "+-360 deg working range for all 6 joints"
# and "+-180 deg/s max joint speed" for most joints, as FAMILY statements: the
# current site no longer lists the UR10e by name. Treat them as upper bounds and
# check the lab robot's own safety configuration in PolyScope, which can be stricter.
# --------------------------------------------------------------------------- #
JOINT_LIMITS = np.radians([(-360.0, 360.0)] * 6)
JOINT_NAMES = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")

# Singularity warnings (found numerically in tests/test_ur10e_convert.py):
ELBOW_THRESHOLD = 0.15      # |sin(elbow)| below this: arm almost fully stretched or folded
SHOULDER_THRESHOLD = 0.10   # m: wrist-2 point this close to the base axis (in the arm's plane)
WRIST_THRESHOLD = 0.15      # |sin(wrist 2)| below this (not reached while wrist 2 stays at 90 deg)


def planar_to_ur(q2d, wrist3=0.0):
    """Planar angles (shoulder, elbow, wrist 1 of the 2D model; (3,) or (K, 3), rad)
    -> UR10e joint angles ((6,) or (K, 6), rad): base and wrist 2 fixed, wrist 3 = `wrist3`."""
    q2d = np.asarray(q2d, float)
    single = q2d.ndim == 1
    Q = np.atleast_2d(q2d)
    if Q.shape[1] != 3:
        raise ValueError("planar configurations need 3 joint angles")
    out = np.empty((Q.shape[0], 6))
    out[:, 0] = BASE_ANGLE
    out[:, 1:4] = -Q
    out[:, 4] = WRIST2_ANGLE
    out[:, 5] = wrist3
    return out[0] if single else out


def jacobian(q):
    """6 x 6 geometric Jacobian (linear velocity of the flange; angular velocity)."""
    frames = dh_frames(q)
    p = frames[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z, o = frames[i][:3, 2], frames[i][:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def singularity_measures(q):
    """How far one UR configuration is from each singularity (larger = safer)."""
    frames = dh_frames(q)
    # Shoulder: horizontal distance from the base axis to the wrist-2 point, minus the
    # constant sideways offset d4 (Pythagoras). 0 = the wrist is right above/below the base.
    r = np.hypot(*frames[5][:2, 3])
    shoulder = float(np.sqrt(max(r ** 2 - D[3] ** 2, 0.0)))
    return {"elbow": float(abs(np.sin(q[2]))),
            "shoulder": shoulder,
            "wrist": float(abs(np.sin(q[4]))),
            "sigma_min": float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])}


def singularity_warnings(path):
    """List of (waypoint index, singularity kind, measure) for waypoints of a UR
    joint path (K, 6) that come close to a singularity."""
    thresholds = {"elbow": ELBOW_THRESHOLD, "shoulder": SHOULDER_THRESHOLD, "wrist": WRIST_THRESHOLD}
    found = []
    for k, q in enumerate(np.atleast_2d(path)):
        m = singularity_measures(q)
        found += [(k, kind, m[kind]) for kind, limit in thresholds.items() if m[kind] < limit]
    return found


def check_limits(path):
    """Raise ValueError if any waypoint of a UR joint path (K, 6) is outside JOINT_LIMITS."""
    Q = np.atleast_2d(np.asarray(path, float))
    bad = (Q < JOINT_LIMITS[:, 0] - 1e-9) | (Q > JOINT_LIMITS[:, 1] + 1e-9)
    if bad.any():
        k, j = map(int, np.argwhere(bad)[0])
        raise ValueError(f"waypoint {k}: {JOINT_NAMES[j]} = {np.degrees(Q[k, j]):.1f} deg is outside "
                         f"{np.degrees(JOINT_LIMITS[j]).round(0).tolist()} deg")


def path_to_ur(path2d, wrist3=0.0, max_step=None):
    """Convert a planned 2D joint path (K, 3) into a UR10e joint path (K, 6).

    Checks the UR joint limits (raises ValueError) and returns (ur_path, warnings),
    where warnings is a list of plain-language strings for waypoints near a
    singularity. With `max_step` (rad) it also reports consecutive waypoints
    further apart than that on any joint. Off by default: the planner checks each
    segment as a straight line in joint space, which is exactly what moveJ
    executes between two waypoints, so long segments are expected and safe.
    """
    ur = planar_to_ur(np.atleast_2d(np.asarray(path2d, float)), wrist3)
    check_limits(ur)
    warnings = []
    for k, kind, value in singularity_warnings(ur):
        unit = "m" if kind == "shoulder" else ""
        warnings.append(f"waypoint {k}: near the {kind} singularity ({kind} measure {value:.3f}{unit})")
    # The elbow passing through 0 (or 180) deg BETWEEN two waypoints means the arm stretches
    # out straight and flips to the other elbow posture: a large sweeping motion. moveJ can
    # do it (no Cartesian control), but it is worth knowing before running on hardware.
    s_elbow = np.sin(ur[:, 2])
    for k in np.nonzero(s_elbow[:-1] * s_elbow[1:] < 0)[0]:
        warnings.append(f"waypoints {k}->{k + 1}: the elbow flips through the straight-arm singularity "
                        f"({np.degrees(ur[k, 2]):.0f} -> {np.degrees(ur[k + 1, 2]):.0f} deg)")
    if max_step is not None and len(ur) > 1:
        steps = np.abs(np.diff(ur, axis=0))
        for k, j in np.argwhere(steps > max_step):
            warnings.append(f"waypoints {k}->{k + 1}: {JOINT_NAMES[j]} jumps {np.degrees(steps[k, j]):.1f} deg")
    return ur, warnings


def estimated_duration(path, speed, acceleration):
    """Rough time (s) for one moveJ per waypoint: each move is limited by its
    largest joint change, with a trapezoidal speed profile."""
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        d = float(np.max(np.abs(b - a)))
        t_acc = speed / acceleration
        if d < speed * t_acc:                       # never reaches full speed
            total += 2 * np.sqrt(d / acceleration)
        else:
            total += d / speed + t_acc
    return total

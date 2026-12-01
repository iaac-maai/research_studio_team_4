"""Converting planar 3-joint paths into UR10e 6-joint paths (ur10e.py)."""
import numpy as np
import pytest

import ur10e

RNG = np.random.default_rng(0)


def test_fixed_joints_and_sign():
    q = ur10e.planar_to_ur([0.4, -1.2, 0.7], wrist3=0.25)
    np.testing.assert_allclose(q, [ur10e.BASE_ANGLE, -0.4, 1.2, -0.7, ur10e.WRIST2_ANGLE, 0.25])
    batch = ur10e.planar_to_ur(np.zeros((5, 3)))
    assert batch.shape == (5, 6)
    with pytest.raises(ValueError):
        ur10e.planar_to_ur([0.0, 0.0])


def test_tool_stays_in_the_plane_for_any_wrist3():
    """Wrist 3 only spins the tool about its own axis: flange position and tool axis do not move."""
    q2d = [1.2, -0.8, -1.0]
    poses = [ur10e.flange_pose(ur10e.planar_to_ur(q2d, w3)) for w3 in (0.0, 1.0, -2.5)]
    for T in poses[1:]:
        np.testing.assert_allclose(T[:3, 3], poses[0][:3, 3], atol=1e-12)
        np.testing.assert_allclose(T[:3, 2], poses[0][:3, 2], atol=1e-12)
    assert abs(poses[0][1, 2]) < 1e-12                     # tool axis has no sideways component


def test_limits_enforced():
    with pytest.raises(ValueError, match="shoulder"):
        ur10e.path_to_ur([[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]])           # 7 rad > 360 deg
    ur, _ = ur10e.path_to_ur([[0.0, 0.5, 0.0], [6.0, 0.5, 0.0]], max_step=10.0)
    assert ur.shape == (2, 6)


def test_jump_warning_only_when_asked():
    path = [[1.0, 1.0, -1.0], [1.5, 1.0, -1.0]]                             # shoulder moves 28.6 deg
    assert not any("jumps" in w for w in ur10e.path_to_ur(path)[1])
    assert any("shoulder jumps" in w for w in ur10e.path_to_ur(path, max_step=np.radians(10))[1])
    assert not any("jumps" in w for w in ur10e.path_to_ur(path, max_step=np.radians(40))[1])


def test_elbow_singularity_warned():
    _, warnings = ur10e.path_to_ur([[1.0, 0.02, -1.0]])                     # arm almost straight
    assert any("elbow singularity" in w for w in warnings)


def test_shoulder_singularity_warned():
    """Arm folded so the wrist-2 point sits right above the base axis."""
    # search shoulder and elbow angles that put the wrist-2 point on the base axis (wrist 1 = -90 deg),
    # keeping the elbow well bent so this is not the elbow case
    grid = [(s, e) for s in np.linspace(0.3, 2.8, 251) for e in np.linspace(0.6, 2.5, 191)]
    s, e = min(grid, key=lambda g: ur10e.singularity_measures(ur10e.planar_to_ur([g[0], g[1], -np.pi / 2]))["shoulder"])
    q = ur10e.planar_to_ur([s, e, -np.pi / 2])
    m = ur10e.singularity_measures(q)
    assert m["shoulder"] < 0.01 and m["elbow"] > 0.3
    assert m["sigma_min"] < 0.02                                         # the Jacobian agrees: nearly singular
    _, warnings = ur10e.path_to_ur([[s, e, -np.pi / 2]])
    assert any("shoulder singularity" in w for w in warnings)


def test_named_measures_explain_small_jacobian():
    """Where the 6x6 Jacobian is nearly singular, one of the named measures is small too:
    the warnings do not miss a singularity of this planar setup."""
    missed = 0
    for _ in range(2000):
        q = ur10e.planar_to_ur(RNG.uniform(-np.pi, np.pi, 3))
        m = ur10e.singularity_measures(q)
        if m["sigma_min"] < 0.01 and m["elbow"] >= ur10e.ELBOW_THRESHOLD and m["shoulder"] >= ur10e.SHOULDER_THRESHOLD:
            missed += 1
    assert missed == 0
    assert ur10e.singularity_measures(ur10e.planar_to_ur([0.5, 1.0, -0.5]))["wrist"] == pytest.approx(1.0)


def test_safe_pose_has_no_warnings():
    _, warnings = ur10e.path_to_ur([[1.6, -1.7, -1.4]])                   # the profile's home pose
    assert warnings == []


def test_elbow_flip_between_waypoints_warned():
    """Neither waypoint is near the singularity, but the elbow crosses 0 between them."""
    _, warnings = ur10e.path_to_ur([[1.0, 1.2, -1.0], [1.0, -1.2, -1.0]])
    assert any("elbow flips" in w for w in warnings)
    _, warnings = ur10e.path_to_ur([[1.0, 1.2, -1.0], [1.0, 0.8, -1.0]])
    assert not any("elbow flips" in w for w in warnings)


def test_estimated_duration_trapezoid():
    path = np.array([[0.0] * 6, [1.0] + [0.0] * 5])
    # 1 rad at 0.1 rad/s with 0.2 rad/s^2: 1/0.1 + 0.1/0.2 = 10.5 s
    assert ur10e.estimated_duration(path, 0.1, 0.2) == pytest.approx(10.5)
    short = np.array([[0.0] * 6, [0.01] + [0.0] * 5])          # never reaches full speed
    assert ur10e.estimated_duration(short, 0.1, 0.2) == pytest.approx(2 * np.sqrt(0.01 / 0.2))

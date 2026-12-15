"""Moving goal (moving_goal.py): a tray sliding along table B."""
import numpy as np
import pytest

pytest.importorskip("scipy")

import moving_goal as mg


def test_belt_goes_back_and_forth_within_its_range_at_the_given_speed():
    lo, hi, v = 2.55, 3.05, 0.2
    t = np.arange(0.0, 20.0, 0.01)
    x = np.array([mg.belt_x(ti, v, (lo, hi), 0.0) for ti in t])
    assert x.min() >= lo - 1e-9 and x.max() <= hi + 1e-9
    assert x[0] == pytest.approx(lo)
    speeds = np.abs(np.diff(x)) / 0.01
    assert np.median(speeds) == pytest.approx(v, rel=1e-6)          # constant speed (except at turns)
    assert mg.belt_x(2.5, v, (lo, hi), 0.0) == pytest.approx(hi)    # 0.5 m at 0.2 m/s: at the far end
    assert mg.belt_x(5.0, v, (lo, hi), 0.0) == pytest.approx(lo)    # and back
    assert mg.belt_x(0.0, v, (lo, hi), 0.5) == pytest.approx(hi)    # phase 0.5 starts at the far end
    assert mg.belt_x(7.0, 0.0, (lo, hi), 0.25) == pytest.approx(lo + 0.25 * (hi - lo))   # still belt


def test_geodesic_planner_catches_a_moving_tray_and_reuses_its_map():
    ep = mg.Episode("geodesic_dijkstra", seed=0, speed=0.1, timeout=30.0, charge_compute=False)
    start = ep.q.copy()
    assert ep.free.is_valid(start)                                    # starts holding the box above A
    r = ep.run()
    assert r["success"], r["message"]
    assert r["final_error_m"] <= mg.cfg.MOVING_GOAL_TOLERANCE
    assert 0 < r["time_to_catch_s"] < 30.0 and r["updates"] >= 2
    assert r["grid_builds"] <= 6 and r["cache_hits"] >= r["updates"] - 2    # mapped once or twice, then reused
    assert r["compute_charged"] is False


def test_every_planner_starts_from_the_same_pose_and_sees_the_same_belt():
    a = mg.Episode("rrt_connect", seed=3, speed=0.2)
    b = mg.Episode("geodesic_heat", seed=3, speed=0.2)
    assert np.allclose(a.q, b.q) and a.phase == b.phase
    assert np.allclose(a.target_tcp(1.7), b.target_tcp(1.7))


def test_aim_now_is_the_default_and_aims_at_the_tray_now():
    ep = mg.Episode("rrt_connect", seed=3, speed=0.2)
    assert ep.aim == "now" and ep.prediction_model == ""
    tcp, sols, lead = ep._aim_tcp(1.0)
    assert np.allclose(tcp, ep.target_tcp(1.0)) and lead == 0.0


def test_aim_predicted_leads_the_tray_in_its_direction_of_travel():
    ep = mg.Episode("rrt_connect", seed=3, speed=0.2, aim="predicted", prediction_model="constant_velocity")
    lo, hi = ep.x_range
    # find a moment when the tray is mid-belt and moving (not about to turn back)
    t = next(t for t in np.arange(1.0, 10.0, 0.1)
             if lo + 0.15 < mg.belt_x(t, ep.speed, ep.x_range, ep.phase) < hi - 0.15)
    direction = np.sign(mg.belt_x(t + 0.01, ep.speed, ep.x_range, ep.phase) - mg.belt_x(t, ep.speed, ep.x_range, ep.phase))
    tcp, sols, lead = ep._aim_tcp(t)
    assert sols and lead > 0.0
    ahead = (tcp - ep.target_tcp(t))[0] * direction
    assert ahead > 0.0                                         # aims where the tray is going, not where it is
    x_now = mg.belt_x(t, ep.speed, ep.x_range, ep.phase)
    expected = abs(np.clip(x_now + direction * ep.speed * lead, lo, hi) - x_now)   # speed x lead, kept on the belt
    assert ahead == pytest.approx(expected, abs=0.08)          # 3 cm sensor noise


def test_aim_predicted_never_reads_the_future():
    ep = mg.Episode("rrt_connect", seed=3, speed=0.2, aim="predicted")
    ep._aim_tcp(2.0)
    assert max(ep.sensor.times) <= 2.0 + 1e-9


def test_unknown_aim_is_refused():
    with pytest.raises(ValueError):
        mg.Episode("rrt_connect", seed=3, speed=0.2, aim="guess")

"""Team layout CSVs in the 2D simulator: Environment.from_layout and the benchmark's --layout."""
from pathlib import Path

import numpy as np
import pytest

import config as cfg
from environment import Environment
from geometry import circle_points
from human_benchmark import load_layout_env
from simulation import Simulation

LAYOUTS = Path(__file__).resolve().parents[2] / "roboarm_mujoco" / "environments"


def rows_of(name):
    """Layout rows read with the team's one CSV reader (through the benchmark helper's path setup)."""
    load_layout_env(LAYOUTS / f"{name}.csv")              # puts the repo root on sys.path
    from roboarm_mujoco.environments.layout import load_layout
    return load_layout(LAYOUTS / f"{name}.csv")


def by_name(env):
    return {o.name: o for o in env.obstacles}


def test_default_csv_matches_config_scene():
    """default.csv is config.py's scene; only the trapezoid became a rectangle (same area)."""
    a, b = Environment.default(), Environment.from_layout(rows_of("default"))
    oa, ob = by_name(a), by_name(b)
    assert set(oa) == set(ob)
    for name in oa:
        if name == "Centre stalactite":
            continue
        np.testing.assert_allclose(np.sort(oa[name].points, axis=0), np.sort(ob[name].points, axis=0), atol=1e-9,
                                   err_msg=name)
    for s in ("A", "B"):
        sa, sb = a.stations[s], b.stations[s]                     # equal up to rounding (centre +- width/2)
        assert (sa.name, sa.x, sa.top) == pytest.approx((sb.name, sb.x, sb.top))
        assert sa.table == pytest.approx(sb.table)
    np.testing.assert_allclose(a.object_center, b.object_center)       # 2 cm above Table A in both
    assert a.object_size == b.object_size


def test_circles_become_polygons_around_them():
    pts = circle_points(1.0, 2.0, 0.5)
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        e = q - p
        d = abs(e[0] * (p[1] - 2.0) - e[1] * (p[0] - 1.0)) / np.hypot(*e)   # centre to edge
        assert d >= 0.5 - 1e-9


@pytest.mark.parametrize("name", ["easy", "one_obstacle", "cluttered", "default", "narrow_passage", "cluttered_hard"])
def test_every_team_layout_loads(name):
    rows = rows_of(name)
    env = Environment.from_layout(rows)
    n_obstacles = sum(r["type"] == "obstacle" for r in rows)
    assert len(env.obstacles) == 5 + 2 + n_obstacles          # fixed (floor, ceiling, 2 walls, pedestal) + tables
    assert env.object_station == "A"


def test_bad_layouts_rejected():
    rows = [r for r in rows_of("easy") if r["name"] != "Table B"]
    with pytest.raises(ValueError, match="Table B"):
        Environment.from_layout(rows)
    rows = rows_of("easy")
    next(r for r in rows if r["type"] == "box")["width"] = 0.5
    with pytest.raises(ValueError, match="OBJECT_SIZE"):
        Environment.from_layout(rows)


def test_simulation_uses_a_copy_of_the_layout_and_plans():
    env = load_layout_env(LAYOUTS / "easy.csv")
    sim = Simulation(seed=0, env=env)
    assert sim.env is not env
    assert {o.name for o in sim.env.obstacles} == {o.name for o in env.obstacles}
    sim.request_plan()
    sim._worker.join()
    sim.update(0.0)
    assert sim.state == "ready", sim.status


def test_simulation_default_is_unchanged():
    assert [o.name for o in Simulation(seed=0).env.obstacles] == [o.name for o in Environment.default().obstacles]
    assert cfg.OBSTACLES                                     # the config scene is still the default

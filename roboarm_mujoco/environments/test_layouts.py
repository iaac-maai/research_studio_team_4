"""
test_layouts.py - automatic checks for the environment CSVs and the validator.

Run from the repository root:

    python -m pytest -q roboarm_mujoco/environments

What is tested:
  - every CSV in this folder passes validate.py
  - load_layout returns the agreed keys and types, and rejects broken files
  - default.csv still matches roboarm/config.py
  - the validator catches each kind of mistake (one broken layout per rule)
"""

import math
from pathlib import Path

import pytest

from roboarm_mujoco.environments import validate as V
from roboarm_mujoco.environments.layout import COLUMNS, load_layout

HERE = Path(__file__).resolve().parent
CSVS = sorted(HERE.glob("*.csv"))
rcfg = V.rcfg


# --------------------------------------------------------------------------- #
# The layouts in this folder
# --------------------------------------------------------------------------- #
def test_there_are_layouts():
    assert {"default", "easy"} <= {p.stem for p in CSVS}


@pytest.mark.parametrize("path", CSVS, ids=lambda p: p.stem)
def test_layout_is_valid(path):
    assert V.check_file(path) == []


@pytest.mark.parametrize("path", CSVS, ids=lambda p: p.stem)
def test_load_layout_keys_and_types(path):
    rows = load_layout(path)
    assert rows
    for r in rows:
        assert list(r) == COLUMNS
        assert all(isinstance(r[k], str) for k in ("name", "type", "shape"))
        assert all(isinstance(r[k], float) for k in ("x", "y", "width", "height"))


def test_default_matches_config():
    """default.csv = roboarm/config.py converted from corners to centre + size."""
    rows = {r["name"]: r for r in load_layout(HERE / "default.csv")}
    expected = {}
    for spec in rcfg.OBSTACLES:
        if "rect" in spec:
            expected[spec["name"]] = spec["rect"]
        else:  # trapezoid -> rectangle with the same height and area
            xs = [p[0] for p in spec["poly"]]
            ys = [p[1] for p in spec["poly"]]
            area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))
            half = area / (max(ys) - min(ys)) / 2
            cx = (max(xs) + min(xs)) / 2
            expected[spec["name"]] = (cx - half, min(ys), cx + half, max(ys))
    for name, st in rcfg.STATIONS.items():
        expected[f"Table {name}"] = (st["table"][0], 0.0, st["table"][1], st["top"])
    w, h = rcfg.OBJECT_SIZE
    a = rcfg.STATIONS["A"]
    expected["Object"] = (a["x"] - w / 2, a["top"], a["x"] + w / 2, a["top"] + h)   # resting on Table A

    assert set(rows) == set(expected)
    for name, corners in expected.items():
        assert V.bounds(rows[name]) == pytest.approx(corners, abs=1e-9), name


# --------------------------------------------------------------------------- #
# load_layout rejects unreadable files
# --------------------------------------------------------------------------- #
def test_load_layout_wrong_columns(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("name,type,shape,x,y,w,h\nObject,box,box,0,1,0.3,0.3\n")
    with pytest.raises(ValueError, match="columns"):
        load_layout(f)


def test_load_layout_not_a_number(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text(",".join(COLUMNS) + "\nObject,box,box,0,abc,0.3,0.3\n")
    with pytest.raises(ValueError, match="not a number"):
        load_layout(f)


# --------------------------------------------------------------------------- #
# The validator catches each kind of mistake
# --------------------------------------------------------------------------- #
def easy_rows():
    return load_layout(HERE / "easy.csv")


def with_row(name, type_, shape, x, y, w, h):
    return easy_rows() + [{"name": name, "type": type_, "shape": shape,
                           "x": float(x), "y": float(y), "width": float(w), "height": float(h)}]


def changed(name, **values):
    rows = easy_rows()
    next(r for r in rows if r["name"] == name).update(values)
    return rows


BROKEN = {
    "unknown type": (with_row("Rock", "rock", "box", 0, 3, 0.3, 0.3), "type must be"),
    "unknown shape": (with_row("Rock", "obstacle", "triangle", 0, 3, 0.3, 0.3), "shape must be"),
    "circle not round": (with_row("Ball", "obstacle", "circle", 0, 3, 0.3, 0.5), "circle needs"),
    "centimetres": (with_row("Pillar", "obstacle", "box", -150, 100, 40, 200), "units"),
    "duplicate name": (with_row("Table A", "obstacle", "box", 0, 5, 0.3, 0.3), "more than once"),
    "two boxes": (with_row("Object 2", "box", "box", 3.0, 1.25, 0.3, 0.3), "exactly one"),
    "table B missing": ([r for r in easy_rows() if r["name"] != "Table B"], "'Table B'"),
    "table off floor": (changed("Table B", y=0.65), "stand on the floor"),
    "overlap": (with_row("Pillar", "obstacle", "box", -2.4, 0.5, 0.4, 1.0), "'Table A' overlaps 'Pillar'"),
    "circle overlap": (with_row("Ball", "obstacle", "circle", -2.9, 1.3, 0.4, 0.4), "'Object' overlaps 'Ball'"),
    "pedestal": (with_row("Ball", "obstacle", "circle", 0.0, 0.3, 0.3, 0.3), "pedestal"),
    "box floating": (changed("Object", y=1.40), "rest on 'Table A'"),
    "box over edge": (changed("Object", x=-2.40), "edge"),
    "above ceiling": (with_row("Beam", "obstacle", "box", 0.0, 5.9, 0.4, 0.4), "outside the workspace"),
    "table out of reach": (changed("Table B", x=4.10), "out of reach"),
    "home pose hit": (with_row("Post", "obstacle", "circle", 1.6, 2.4, 0.45, 0.45), "home pose"),
}


@pytest.mark.parametrize("case", BROKEN, ids=str)
def test_validator_catches(case):
    rows, message = BROKEN[case]
    problems = V.check_rows(rows)
    assert any(message in p for p in problems), problems


def test_touching_is_not_overlap():
    """The box sits exactly on Table A; two circles that only touch are fine too."""
    rows = with_row("Ball 1", "obstacle", "circle", -1.2, 2.0, 0.4, 0.4)
    rows += [{"name": "Ball 2", "type": "obstacle", "shape": "circle", "x": -1.2, "y": 2.4,
              "width": 0.4, "height": 0.4}]
    assert V.check_rows(rows) == []


def test_circle_polygon_contains_circle():
    """The home-pose check draws its polygon AROUND a circle, never inside it."""
    r = {"shape": "circle", "x": 1.0, "y": 2.0, "width": 0.5, "height": 0.5}
    poly = V.row_polygon(r)
    for (ax, ay), (bx, by) in zip(poly, list(poly[1:]) + [poly[0]]):
        # distance from the centre to each edge >= radius
        ex, ey = bx - ax, by - ay
        d = abs(ex * (ay - r["y"]) - ey * (ax - r["x"])) / math.hypot(ex, ey)
        assert d >= 0.25 - 1e-9

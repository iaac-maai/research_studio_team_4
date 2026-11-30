"""
layout.py - the ONE reader for environment CSV files.

The robot code and the RL code must load layouts through load_layout();
nobody should write their own CSV parser.

CSV format (agreed by the team - post in the group chat before changing it):
    columns : name,type,shape,x,y,width,height
    units   : metres
    frame   : origin on the floor below the robot, x right, y up
              (in MuJoCo the arm moves in the x-z plane: CSV y = MuJoCo z)
    x, y    : CENTRE of the shape
    type    : obstacle / table / box
              tables are named "Table A" and "Table B";
              exactly one box row, named "Object"
    shape   : box / circle   (circle: width = height = diameter)

load_layout() only reads and type-converts the file. It raises ValueError
for problems that make the file unreadable (wrong columns, non-numeric
values). The full set of checks (overlaps, reachability, ...) lives in
validate.py.
"""

import csv
from pathlib import Path

COLUMNS = ["name", "type", "shape", "x", "y", "width", "height"]
NUMERIC_COLUMNS = ["x", "y", "width", "height"]


def load_layout(path):
    """Read a layout CSV and return a list of dicts.

    Each dict has the keys name, type, shape (str) and x, y, width,
    height (float, metres).
    """
    path = Path(path)
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        if header != COLUMNS:
            raise ValueError(f"{path.name}: columns must be {','.join(COLUMNS)}, got {','.join(header)}")
        for line_no, raw in enumerate(reader, start=2):
            row = {k.strip(): (v or "").strip() for k, v in raw.items()}
            if not any(row.values()):
                continue  # skip blank lines
            for key in NUMERIC_COLUMNS:
                try:
                    row[key] = float(row[key])
                except ValueError:
                    raise ValueError(f"{path.name} line {line_no}: '{key}' is not a number: {row[key]!r}")
            rows.append(row)
    return rows

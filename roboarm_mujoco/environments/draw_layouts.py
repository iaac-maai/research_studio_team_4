"""
draw_layouts.py - draws every environment CSV to a PNG so we can see it.

Run from the repository root:

    python -m roboarm_mujoco.environments.draw_layouts              # every CSV in this folder
    python -m roboarm_mujoco.environments.draw_layouts a.csv b.csv  # only these files

Writes roboarm_mujoco/environments/previews/<layout>.png (one per layout,
overwritten each run) and previews/all_layouts.png (all side by side).

Each picture shows, in metres:
  - the layout rows (obstacles, Table A, Table B, the box)
  - the floor, and roboarm's side walls and ceiling as dashed lines
    (MuJoCo has only the floor)
  - the robot pedestal and the arm in its home pose (roboarm/config.py),
    useful to spot an obstacle that hits the arm before it moves
  - a dotted circle with the arm's maximum reach

Needs matplotlib (listed in this folder's README).
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402

try:
    from roboarm_mujoco.environments import validate as V
    from roboarm_mujoco.environments.layout import load_layout
except ImportError:  # run as a plain script: python draw_layouts.py
    import validate as V
    from layout import load_layout

rcfg = V.rcfg  # roboarm/config.py, already imported by validate.py
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "previews"
# Easy -> hard (see README.md); other CSVs follow alphabetically
DIFFICULTY_ORDER = ["easy", "one_obstacle", "cluttered", "default", "narrow_passage", "cluttered_hard"]


def _order(path):
    stem = path.stem
    return (DIFFICULTY_ORDER.index(stem) if stem in DIFFICULTY_ORDER else len(DIFFICULTY_ORDER), stem)


def _rgb(name):
    """A colour from roboarm/config.py, so the pictures match the 2D simulator."""
    return tuple(c / 255 for c in rcfg.COLORS[name])


STYLE = {  # type -> (fill, edge)
    "obstacle": (_rgb("obstacle"), _rgb("obstacle_edge")),
    "table": (_rgb("table"), _rgb("table_edge")),
    "box": (_rgb("object"), _rgb("object_edge")),
}


def home_pose_points():
    """Shoulder, elbow, wrist, flange and tool centre point at HOME_CONFIG_DEG."""
    x, y = rcfg.ROBOT_BASE
    pts, angle = [(x, y)], 0.0
    for length, q in zip(rcfg.LINK_LENGTHS, rcfg.HOME_CONFIG_DEG):
        angle += math.radians(q)
        x, y = x + length * math.cos(angle), y + length * math.sin(angle)
        pts.append((x, y))
    tcp = (x + rcfg.TCP_OFFSET * math.cos(angle), y + rcfg.TCP_OFFSET * math.sin(angle))
    return pts, tcp


def draw(ax, rows, title):
    x0, x1 = rcfg.VIEW_X_RANGE
    # floor, walls, ceiling
    ax.add_patch(patches.Rectangle((x0, -0.3), x1 - x0, 0.3, color=_rgb("floor"), zorder=0))
    ax.axhline(0.0, color=_rgb("floor_line"), lw=1.2, zorder=1)
    for x in (V.X_MIN, V.X_MAX):
        ax.axvline(x, color=_rgb("boundary"), ls="--", lw=1, zorder=1)
    ax.axhline(V.Y_MAX, color=_rgb("boundary"), ls="--", lw=1, zorder=1)

    # reach circle (tool centre point fully stretched)
    reach = sum(rcfg.LINK_LENGTHS) + rcfg.TCP_OFFSET
    ax.add_patch(patches.Circle(rcfg.ROBOT_BASE, reach, fill=False, ls=":", lw=1,
                                ec=_rgb("panel_dim"), zorder=1))

    # layout rows
    for r in rows:
        fill, edge = STYLE.get(r["type"], ((0.8, 0.8, 0.8), (0.3, 0.3, 0.3)))
        if r["shape"] == "circle":
            shape = patches.Circle((r["x"], r["y"]), r["width"] / 2)
        else:
            bx0, by0, _, _ = V.bounds(r)
            shape = patches.Rectangle((bx0, by0), r["width"], r["height"])
        shape.set(facecolor=fill, edgecolor=edge, lw=1.2, zorder=3)
        ax.add_patch(shape)
        if r["type"] == "table":
            ax.text(r["x"], r["y"], r["name"].replace("Table ", ""), ha="center", va="center",
                    color="white", fontsize=11, weight="bold", zorder=4)

    # pedestal and the arm at home
    px0, py0, px1, py1 = V.PEDESTAL
    ax.add_patch(patches.Rectangle((px0, py0), px1 - px0, py1 - py0, color=_rgb("pedestal"), zorder=3))
    pts, tcp = home_pose_points()
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=_rgb("link"), lw=4, solid_capstyle="round", zorder=5, alpha=0.6,
            label="arm at home pose")
    ax.plot(xs, ys, "o", color=_rgb("joint"), ms=4, zorder=6, alpha=0.6)
    ax.plot([pts[-1][0], tcp[0]], [pts[-1][1], tcp[1]], color=_rgb("gripper"), lw=2, zorder=5, alpha=0.6)

    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.3, V.Y_MAX + 0.3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(color=_rgb("grid"), lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in argv] or sorted(HERE.glob("*.csv"), key=_order)
    if not files:
        print("no CSV files found")
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    layouts = []
    for f in files:
        rows = load_layout(f)
        problems = V.check_rows(rows)
        title = f.stem + ("" if not problems else "  (FAILS validate.py)")
        fig, ax = plt.subplots(figsize=(8, 5.5))
        draw(ax, rows, title)
        out = OUT_DIR / f"{f.stem}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        layouts.append((rows, title))
        print(f"wrote {out.relative_to(HERE.parent.parent) if out.is_relative_to(HERE.parent.parent) else out}")

    if len(layouts) > 1:
        cols = min(3, len(layouts))
        nrows = math.ceil(len(layouts) / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(6 * cols, 4.2 * nrows), squeeze=False)
        for ax, (rows, title) in zip(axes.flat, layouts):
            draw(ax, rows, title)
        for ax in list(axes.flat)[len(layouts):]:
            ax.axis("off")
        fig.tight_layout()
        out = OUT_DIR / "all_layouts.png"
        fig.savefig(out, dpi=100)
        plt.close(fig)
        print(f"wrote {out.relative_to(HERE.parent.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

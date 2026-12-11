"""
replan_figure.py - one figure for the results slide: stop vs the three replanning
planners (RRT-Connect, heat geodesic, repulsive geodesic) on human_benchmark CSVs.

    python replan_figure.py results/human_benchmark_A.csv results/human_benchmark_B.csv \
        --names "Default cell" "One obstacle" --out results/replan_comparison.png

One row per CSV (scene), three panels per row, each with its own axis:
  tasks finished in 90 s (k/n, bar = share, whisker = 95 % Wilson interval)
  time the arm spent within 0.3 m of the person (s, mean over runs)
  replanning compute charged to the robot (s per run, mean)
Reads the CSVs, never changes them.
"""
import argparse
import csv

import numpy as np

POLICIES = [("stop", "Stop"), ("replan", "Replan\nRRT"), ("replan_heat", "Replan\nheat"),
            ("replan_repulsive", "Replan\nrepulsive")]
COLORS = {"stop": "#9A9A9A", "replan": "#C77A1E", "replan_heat": "#2F6FA0", "replan_repulsive": "#3F9A6A"}
INK, MUTED, GRID = "#151515", "#5A5A5A", "#E4E2DE"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for p, _ in POLICIES:
        r = [x for x in rows if x["policy"] == p]
        if not r:
            continue
        k = sum(x["success"] == "True" for x in r)
        out[p] = {"k": k, "n": len(r), "ci": wilson(k, len(r)),
                  "near": np.mean([float(x["near_s"]) for x in r]),
                  "compute": np.mean([float(x["replan_compute_s"]) for x in r])}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--out", default="results/replan_comparison.png")
    ap.add_argument("--note", default="", help="footnote (settings of the runs)")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = a.names or a.csv
    data = [load(p) for p in a.csv]
    fig, axes = plt.subplots(len(data), 3, figsize=(13, 3.4 * len(data) + 0.3), squeeze=False)
    panels = [("Tasks finished in 90 s", "share"), ("Time near the person (s)", "near"),
              ("Replanning compute, measured (s per run)", "compute")]
    for row, (d, name) in enumerate(zip(data, names)):
        pols = [p for p, _ in POLICIES if p in d]
        labels = [dict(POLICIES)[p] for p in pols]
        x = np.arange(len(pols))
        for col, (title, key) in enumerate(panels):
            ax = axes[row, col]
            if key == "share":
                v = [d[p]["k"] / d[p]["n"] for p in pols]
                lo = [v[i] - d[p]["ci"][0] for i, p in enumerate(pols)]
                hi = [d[p]["ci"][1] - v[i] for i, p in enumerate(pols)]
                ax.bar(x, v, 0.62, color=[COLORS[p] for p in pols], edgecolor="white", linewidth=2)
                ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=4)
                for i, p in enumerate(pols):
                    ax.text(i, d[p]["ci"][1] + 0.03, f"{d[p]['k']}/{d[p]['n']}", ha="center", color=INK, fontsize=10)
                ax.set_ylim(0, 1.15)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
            else:
                v = [d[p][key] for p in pols]
                ax.bar(x, v, 0.62, color=[COLORS[p] for p in pols], edgecolor="white", linewidth=2)
                for i, val in enumerate(v):
                    ax.text(i, val + max(v) * 0.03, f"{val:.1f}", ha="center", color=INK, fontsize=10)
                ax.set_ylim(0, max(v) * 1.18 if max(v) > 0 else 1)
            ax.set_xticks(x, labels, fontsize=9, color=INK)
            ax.set_title(f"{name}: {title}" if col == 0 else title, fontsize=11, color=INK, loc="left")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=MUTED, length=0)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
    ap_note = a.note or ("50 seeds per scene. Whiskers: 95 % Wilson interval. Planar 3-joint simulation.")
    import textwrap
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(ap_note, 190)), fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()

"""
results_stats.py - confidence intervals and paired comparisons for human_benchmark CSVs.

Reads one or more results/human_benchmark_*.csv files (never changes them) and
groups the runs by configuration (layout, person, pattern, distance, margin
mode, patience, check period, compute charge, policy). For each group:

  success          k/n finished, with a 95 % Wilson interval
  moving contact   k/n runs with contact while the arm moved, 95 % Wilson interval
  task time        mean over SUCCESSFUL runs, 95 % bootstrap interval
                   (percentile, 10 000 resamples, fixed seed so it is reproducible)
  min gap          mean smallest robot-person distance
  mover hit        k/n runs that touched the moving obstacle while the arm moved (a collision)
  detour ratio     mean arm travel / static plan length over successful runs (needs the newer columns)

With --paired, every two groups of the same scene (same layout, person,
pattern, patience, check period, compute charge) are compared on the seeds
they share. For success: b = seeds where only A finished, c = only B finished,
exact two-sided McNemar test (binomial on b + c discordant seeds). A small p
(< 0.05) says the difference is unlikely to come from the seeds alone; with
10 seeds even 5 against 0 gives p = 0.06.

    python results_stats.py results/human_benchmark_d0.20_fixed_*.csv
    python results_stats.py results/human_benchmark_yields_patience3_*.csv --paired
    python results_stats.py results/*.csv --out results/stats_summary.csv

Columns that older CSVs do not have are filled with their default
(pattern "walk" if the file name has the _walk tag, otherwise "random", patience "", check period 0.5, compute charge 0).
Only numpy is needed.
"""
import argparse
import csv
import glob
import itertools
import math
import os

import numpy as np

SCENE_KEYS = ("layout", "person", "pattern", "patience_s", "check_period_s", "compute_charge", "mover",
              "mover_pattern")
GROUP_KEYS = SCENE_KEYS[:3] + ("distance_m", "margin_mode") + SCENE_KEYS[3:] + ("policy",)
DEFAULTS = {"layout": "config", "person": "oblivious", "pattern": "random", "patience_s": "",
            "check_period_s": "0.5", "compute_charge": "0", "mover": "none", "mover_pattern": ""}


def wilson(k, n, z=1.959964):
    """95 % Wilson score interval for k successes out of n (works for k = 0 and k = n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_mean(values, resamples=10_000, seed=0):
    """Mean and 95 % percentile-bootstrap interval; (nan, nan, nan) if empty."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, len(values))).mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _number(text):
    """CSV values are text; '0.5000' and '0.5' must be the same configuration."""
    try:
        return f"{float(text):g}"
    except (TypeError, ValueError):
        return text


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("pattern") in (None, "") and "_walk_" in os.path.basename(path):
                    r["pattern"] = "walk"   # files from before the pattern column, tagged in the name
                for key, value in DEFAULTS.items():
                    if r.get(key) in (None, ""):
                        r[key] = value
                for key in ("distance_m", "patience_s", "check_period_s", "compute_charge"):
                    r[key] = _number(r[key])
                r["success"] = r["success"] == "True"
                for key in ("task_time_s", "min_gap_m", "moving_contact_s"):
                    r[key] = float(r[key])
                for key in ("mover_moving_contact_s", "detour_ratio"):      # newer columns
                    r[key] = float(r[key]) if r.get(key) not in (None, "") else float("nan")
                r["run"] = int(r["run"])
                r["file"] = path
                rows.append(r)
    return rows


def group(rows, keys=GROUP_KEYS):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return groups


def summarise_group(runs):
    n = len(runs)
    ok = [r for r in runs if r["success"]]
    contact = sum(r["moving_contact_s"] > 0 for r in runs)
    hits = sum(r["mover_moving_contact_s"] > 0 for r in runs)
    detours = [r["detour_ratio"] for r in ok if not math.isnan(r["detour_ratio"])]
    t_mean, t_lo, t_hi = bootstrap_mean([r["task_time_s"] for r in ok])
    s_lo, s_hi = wilson(len(ok), n)
    c_lo, c_hi = wilson(contact, n)
    return {"n": n, "success": len(ok), "success_lo": s_lo, "success_hi": s_hi,
            "contact": contact, "contact_lo": c_lo, "contact_hi": c_hi,
            "time_mean": t_mean, "time_lo": t_lo, "time_hi": t_hi,
            "min_gap_mean": float(np.mean([r["min_gap_m"] for r in runs])),
            "mover_hits": hits, "detour_mean": float(np.mean(detours)) if detours else float("nan"),
            "seeds": sorted(r["run"] for r in runs)}


def paired(groups):
    """McNemar comparisons between groups of the same scene, on their shared seeds."""
    out = []
    by_scene = {}
    for key, runs in groups.items():
        scene = tuple(key[GROUP_KEYS.index(k)] for k in SCENE_KEYS)
        by_scene.setdefault(scene, []).append((key, runs))
    for scene, members in by_scene.items():
        for (ka, ra), (kb, rb) in itertools.combinations(sorted(members), 2):
            sa = {r["run"]: r["success"] for r in ra}
            sb = {r["run"]: r["success"] for r in rb}
            shared = sorted(set(sa) & set(sb))
            if not shared:
                continue
            b = sum(sa[s] and not sb[s] for s in shared)
            c = sum(sb[s] and not sa[s] for s in shared)
            out.append({"scene": scene, "a": ka, "b_key": kb, "shared": len(shared),
                        "a_ok": sum(sa[s] for s in shared), "b_ok": sum(sb[s] for s in shared),
                        "only_a": b, "only_b": c, "p": mcnemar_exact(b, c)})
    return out


def _label(key):
    d = dict(zip(GROUP_KEYS, key))
    return f"{d['policy']} / {d['margin_mode']}"


def _scene_text(d):
    text = f"layout {d['layout']}, person {d['person']}, pattern {d['pattern']}"
    if d["patience_s"]:
        text += f", patience {d['patience_s']} s"
    if d["mover"] != "none":
        text += f", mover {d['mover']} ({d['mover_pattern']})"
    return text + f", check period {d['check_period_s']} s, compute charge {d['compute_charge']}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Confidence intervals for human_benchmark CSVs.")
    parser.add_argument("files", nargs="+", help="CSV files or glob patterns")
    parser.add_argument("--paired", action="store_true", help="McNemar comparisons on shared seeds")
    parser.add_argument("--out", default="", help="also save the per-group table as CSV")
    args = parser.parse_args(argv)

    paths = sorted({p for pattern in args.files for p in (glob.glob(pattern) or [pattern])})
    rows = read_rows(paths)
    groups = group(rows)
    print(f"{len(rows)} runs from {len(paths)} files, {len(groups)} configurations\n")
    for key, runs in groups.items():
        seeds = [r["run"] for r in runs]
        if len(seeds) != len(set(seeds)):
            print(f"WARNING: {_label(key)} ({dict(zip(GROUP_KEYS, key))['layout']}) has repeated seeds: the same "
                  "configuration was given twice (e.g. a re-run); counts include both copies.\n")
    print("Success and contact: k/n with 95 % Wilson interval. Task time: mean of successful runs (s), "
          "95 % bootstrap interval.\n")
    table = []
    by_scene = {}
    for key in sorted(groups):
        d = dict(zip(GROUP_KEYS, key))
        by_scene.setdefault(_scene_text(d), []).append(key)
    for scene, keys in by_scene.items():
        print(f"### {scene}\n")
        print("| policy / margin | d (m) | success | 95 % CI | moving contact | 95 % CI | task time (s) | 95 % CI "
              "| min gap (m) | mover hit while moving | detour ratio |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for key in keys:
            s = summarise_group(groups[key])
            d = dict(zip(GROUP_KEYS, key))
            time_text = ("-", "-") if math.isnan(s["time_mean"]) else (
                f"{s['time_mean']:.1f}", f"{s['time_lo']:.1f}–{s['time_hi']:.1f}")
            print(f"| {_label(key)} | {d['distance_m']} | {s['success']}/{s['n']} "
                  f"| {100 * s['success_lo']:.0f}–{100 * s['success_hi']:.0f} % "
                  f"| {s['contact']}/{s['n']} | {100 * s['contact_lo']:.0f}–{100 * s['contact_hi']:.0f} % "
                  f"| {time_text[0]} | {time_text[1]} | {s['min_gap_mean']:+.2f} "
                  f"| {s['mover_hits']}/{s['n']} | {s['detour_mean']:.2f} |")
            table.append({**d, **{k: v for k, v in s.items() if k != "seeds"}})
        print()
    if args.paired:
        print("### Paired success comparisons (same seeds, exact McNemar)\n")
        print("| scene | A | B | shared seeds | A ok | B ok | only A | only B | p |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c in paired(groups):
            d = dict(zip(SCENE_KEYS, c["scene"]))
            print(f"| {d['layout']}, {d['person']}{', patience ' + d['patience_s'] if d['patience_s'] else ''} "
                  f"| {_label(c['a'])} d={c['a'][3]} | {_label(c['b_key'])} d={c['b_key'][3]} | {c['shared']} "
                  f"| {c['a_ok']} | {c['b_ok']} | {c['only_a']} | {c['only_b']} | {c['p']:.3f} |")
        print()
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            for r in table:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

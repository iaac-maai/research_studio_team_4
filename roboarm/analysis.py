"""
analysis.py - compare strategies from benchmark CSV files.

It only READS CSV files. It never runs a benchmark or a planner. RRT-Connect
and RL are judged by the same numbers: any CSV with the columns in REQUIRED
works (for RL: policy="rl", and the computing time of the network goes in
replan_compute_s).

    python analysis.py                                   # every results/human_benchmark*.csv
    python analysis.py "results/human_benchmark_easy_*.csv"
    python analysis.py --strategies none,replan/fixed    # fewer strategies: more shared seeds
    python analysis.py --out results/report.md           # also save (never overwrites)

Words used here
  condition   one layout + one kind of person + one safety distance
  strategy    how the robot reacts, e.g. "none", "stop/fixed", "replan/speed"
  seed        one repeatable test case: the same plan and the same person walk
  total time  task_time_s + replan_compute_s. The simulator freezes time while
              it replans; this adds the real computing time back. It depends on
              the computer, and it assumes the person stood still meanwhile,
              so it is an estimate.

Every average has a 95 % bootstrap interval: redraw the seeds at random (with
repeats) many times and see how much the average moves. If all runs agree
(0 % or 100 %) that interval has zero width, which looks too certain, so the
success rate also has a Wilson interval, as the RL protocol asks.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

REQUIRED = ["policy", "run", "success", "task_time_s", "moving_contact_s", "replan_compute_s"]
DEFAULT_GLOB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "human_benchmark*.csv")


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def strategy_name(policy, margin_mode):
    """"none" ignores the person, so its margin mode has no effect."""
    return policy if policy == "none" or not margin_mode else f"{policy}/{margin_mode}"


def read_row(raw, path):
    if raw["success"] not in ("True", "False"):
        raise ValueError(f"{path}: success must be True or False, got {raw['success']!r}")
    # Files written before margin modes existed used a fixed margin.
    margin = raw["margin_mode"] if "margin_mode" in raw else ("fixed" if raw["policy"] in ("stop", "replan") else "")
    row = {
        "condition": (raw.get("layout") or "config", raw.get("person") or "oblivious",
                      raw.get("distance_m") or "-"),
        "strategy": strategy_name(raw["policy"], margin),
        "seed": (raw.get("planner_seed") or raw["run"], raw.get("human_seed") or raw["run"]),
        "success": raw["success"] == "True",
        "file": os.path.basename(path),
    }
    for key in ("task_time_s", "moving_contact_s", "replan_compute_s"):
        row[key] = float(raw[key])
        if not np.isfinite(row[key]):
            raise ValueError(f"{path}: {key} is not a finite number")
    row["total_time_s"] = row["task_time_s"] + row["replan_compute_s"]
    return row


def stamp(path):
    """Date and time in the file name ("" if it has none, so it counts as oldest)."""
    m = re.search(r"_(\d{8}_\d{6})\.csv$", path)
    return m.group(1) if m else ""


def load(paths):
    """Rows of all files, and notes about anything left out.

    The same test may be in two files. If both agree (computing time may
    differ), the newest is kept. If they disagree, stop: mixing them would
    hide a real difference.
    """
    rows, notes = {}, []
    for path in sorted(paths, key=lambda p: (stamp(p), p)):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path}: missing columns {missing}")
            new = [read_row(raw, path) for raw in reader]
        if not new:
            notes.append(f"{os.path.basename(path)} has no runs, so it says nothing about any strategy "
                         "(human_benchmark.py skips a seed when its first plan fails).")
        replaced, seen = {}, set()
        for r in new:
            key = (r["condition"], r["strategy"], r["seed"])
            if key in seen:
                raise ValueError(f"{path}: the same test is listed twice: {key}")
            seen.add(key)
            old = rows.get(key)
            if old is not None:
                if any(old[k] != r[k] for k in ("success", "task_time_s", "moving_contact_s")):
                    raise ValueError(f"{old['file']} and {r['file']} disagree on {key}; pass only one of them")
                replaced.setdefault(old["file"], []).append(key)
            rows[key] = r
        for name, keys in replaced.items():
            notes.append(f"{len(keys)} runs in {name} are repeated in {os.path.basename(path)}; "
                         "counted once, using the newer file.")
    return list(rows.values()), notes


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def bootstrap_ci(values, n_boot=10000, seed=0):
    """95 % percentile bootstrap interval of the mean; None for fewer than 2 values."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def wilson_ci(k, n, z=1.959964):
    """95 % Wilson interval of k successes in n runs (as fractions)."""
    p, z2 = k / n, z * z
    mid, half = p + z2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return float(max(0.0, (mid - half) / (1 + z2 / n))), float(min(1.0, (mid + half) / (1 + z2 / n)))


def mean_ci(values, scale=1.0, digits=1, **boot):
    """Text like "57.2 [51.0, 63.1]"."""
    v = np.asarray(values, float) * scale
    if len(v) == 0:
        return "-"
    ci = bootstrap_ci(v, **boot)
    return f"{v.mean():.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else " [too few runs]")


def shared_seeds(by_strategy):
    """Seeds that every strategy ran AND finished."""
    finished = [{s for s, r in runs.items() if r["success"]} for runs in by_strategy.values()]
    return sorted(set.intersection(*finished)) if finished else []


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def report(rows, notes=(), reference="none", time_limit=90.0, **boot):
    out = ["# Benchmark analysis", "",
           "Numbers in [ ] are 95 % bootstrap intervals over seeds (Wilson where the column says so). "
           "Total time = simulated task time + real replanning computing time."]
    if notes:
        out += ["", "Notes:"] + [f"- {n}" for n in notes]
    for cond in sorted({r["condition"] for r in rows}):
        by = {}
        for r in rows:
            if r["condition"] == cond:
                by.setdefault(r["strategy"], {})[r["seed"]] = r
        by = dict(sorted(by.items()))
        out += ["", f"## Layout {cond[0]}, person {cond[1]}, distance {cond[2]} m", "",
                f"| strategy | runs | success % | success % (Wilson) | success % with total time <= {time_limit:g} s "
                "| runs with contact while moving % | contact while moving (s) | total time, finished runs (s) |",
                "|---|---|---|---|---|---|---|---|"]
        for name, runs in by.items():
            r = list(runs.values())
            ok = [x for x in r if x["success"]]
            w = wilson_ci(len(ok), len(r))
            out.append(
                f"| {name} | {len(r)} | {mean_ci([x['success'] for x in r], 100, 0, **boot)} "
                f"| {100 * len(ok) / len(r):.0f} [{100 * w[0]:.0f}, {100 * w[1]:.0f}] "
                f"| {mean_ci([x['success'] and x['total_time_s'] <= time_limit for x in r], 100, 0, **boot)} "
                f"| {mean_ci([x['moving_contact_s'] > 0 for x in r], 100, 0, **boot)} "
                f"| {mean_ci([x['moving_contact_s'] for x in r], 1, 2, **boot)} "
                f"| {mean_ci([x['total_time_s'] for x in ok], **boot)} (n={len(ok)}) |")
        if len({frozenset(runs) for runs in by.values()}) > 1:
            out += ["", "Warning: the strategies were not all run on the same seeds, "
                        "so the table above is not a like-for-like comparison."]
        out += [""] + paired_section(by, reference, boot)
    return "\n".join(out) + "\n"


def paired_section(by, reference, boot):
    """Lines comparing strategies only on seeds that all of them finished."""
    if len(by) < 2:
        return ["Paired comparison: only one strategy, nothing to compare."]
    seeds = shared_seeds(by)
    if not seeds:
        never = [n for n, runs in by.items() if not any(r["success"] for r in runs.values())]
        why = f" ({', '.join(never)} never finished)" if never else ""
        return [f"Paired comparison: not possible, no seed was finished by all strategies{why}. "
                "Use --strategies to compare fewer."]
    if reference not in by:
        return [f"Paired comparison: the reference strategy {reference!r} has no runs here."]
    lines = [f"Paired comparison: {len(seeds)} seeds finished by all {len(by)} strategies", "",
             f"| strategy | total time (s) | total time minus {reference} (s) "
             f"| contact while moving minus {reference} (s) |", "|---|---|---|---|"]
    ref = by[reference]
    for name, runs in by.items():
        def diff(key):
            return [runs[s][key] - ref[s][key] for s in seeds]
        lines.append(f"| {name} | {mean_ci([runs[s]['total_time_s'] for s in seeds], **boot)} "
                     + ("| reference | reference |" if name == reference else
                        f"| {mean_ci(diff('total_time_s'), **boot)} "
                        f"| {mean_ci(diff('moving_contact_s'), 1, 2, **boot)} |"))
    if len(seeds) < 5:
        lines += ["", "Warning: fewer than 5 shared seeds. Treat this as a hint, not a result."]
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare strategies from benchmark CSV files (read-only).")
    p.add_argument("files", nargs="*", default=[DEFAULT_GLOB], help="CSV files or patterns")
    p.add_argument("--strategies", default="", help="comma list, e.g. none,replan/fixed (default: all)")
    p.add_argument("--reference", default="none", help="strategy the others are compared with")
    p.add_argument("--time-limit", type=float, default=90.0,
                   help="limit (s) for the success column that counts computing time")
    p.add_argument("--bootstrap", type=int, default=10000, help="number of bootstrap redraws")
    p.add_argument("--seed", type=int, default=0, help="random seed of the bootstrap")
    p.add_argument("--out", default="", help="also save the report here (an existing file is never replaced)")
    args = p.parse_args(argv)

    paths = []
    for pattern in args.files:
        found = [pattern] if os.path.exists(pattern) else glob.glob(pattern)
        if not found:
            p.error(f"no file matches {pattern}")
        paths += [f for f in found if f not in paths]
    try:
        rows, notes = load(paths)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.strategies:
        wanted = args.strategies.split(",")
        unknown = sorted(set(wanted) - {r["strategy"] for r in rows})
        if unknown:
            p.error(f"unknown strategies {unknown}; found {sorted({r['strategy'] for r in rows})}")
        rows = [r for r in rows if r["strategy"] in wanted]
    text = report(rows, notes, args.reference, args.time_limit, n_boot=args.bootstrap, seed=args.seed)
    print(text, end="")
    if args.out:
        try:
            with open(args.out, "x", encoding="utf-8") as f:
                f.write(text)
        except FileExistsError:
            print(f"error: {args.out} already exists, not replaced", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Checks for analysis.py on small made-up CSV files with known answers."""
import csv

import numpy as np
import pytest

import analysis

FIELDS = ["layout", "policy", "run", "margin_mode", "success", "task_time_s", "moving_contact_s", "replan_compute_s"]


def write(path, rows, fields=FIELDS):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(fields, r)))
    return str(path)


def row(policy, run, ok=True, t=10.0, contact=0.0, compute=0.0, mode="fixed"):
    return ("easy", policy, run, mode, ok, t, contact, compute)


def by_strategy(rows):
    out = {}
    for r in rows:
        out.setdefault(r["strategy"], {})[r["seed"]] = r
    return out


def test_total_time_adds_compute(tmp_path):
    rows, _ = analysis.load([write(tmp_path / "a.csv", [row("replan", 1, t=70, compute=52)])])
    assert rows[0]["total_time_s"] == 122
    # finished in simulated time, but not within 90 s once computing is counted
    assert "| replan/fixed | 1 | 100 [too few runs] | 100 [21, 100] | 0 [too few runs]" in analysis.report(rows)


def test_shared_seeds_need_every_strategy_to_finish(tmp_path):
    rows, _ = analysis.load([write(tmp_path / "a.csv", [
        row("none", 1), row("none", 2), row("none", 3),
        row("stop", 1), row("stop", 2, ok=False), row("stop", 3)])])
    assert [s[0] for s in analysis.shared_seeds(by_strategy(rows))] == ["1", "3"]


def test_paired_difference(tmp_path):
    rows, _ = analysis.load([write(tmp_path / "a.csv", [
        row("none", 1, t=10), row("none", 2, t=20),
        row("replan", 1, t=14, compute=1), row("replan", 2, t=24, compute=1)])])
    assert "| replan/fixed | 20.0 [15.0, 25.0] | 5.0 [5.0, 5.0] |" in analysis.report(rows, n_boot=2000)


def test_no_shared_seed_is_said(tmp_path):
    rows, _ = analysis.load([write(tmp_path / "a.csv", [row("none", 1), row("stop", 1, ok=False)])])
    text = analysis.report(rows)
    assert "not possible" in text and "stop/fixed never finished" in text


def test_repeated_runs_counted_once_and_newest_kept(tmp_path):
    old = write(tmp_path / "b.csv", [row("replan", 1, compute=9)])
    new = write(tmp_path / "a_20261130_120000.csv", [row("replan", 1, compute=3)])
    rows, notes = analysis.load([new, old])
    assert len(rows) == 1 and rows[0]["replan_compute_s"] == 3 and "repeated" in notes[0]


def test_disagreeing_files_stop(tmp_path):
    a = write(tmp_path / "a.csv", [row("none", 1, t=10)])
    b = write(tmp_path / "b.csv", [row("none", 1, t=11)])
    with pytest.raises(ValueError, match="disagree"):
        analysis.load([a, b])


def test_empty_file_is_noted_and_missing_column_rejected(tmp_path):
    _, notes = analysis.load([write(tmp_path / "a.csv", [])])
    assert "no runs" in notes[0]
    with pytest.raises(ValueError, match="missing columns"):
        analysis.load([write(tmp_path / "b.csv", [], FIELDS[:-1])])


def test_rl_rows_use_the_same_path(tmp_path):
    rows, _ = analysis.load([write(tmp_path / "a.csv", [row("rl", 1, mode="")])])
    assert rows[0]["strategy"] == "rl"


def test_intervals():
    assert analysis.bootstrap_ci([1.0]) is None
    assert analysis.bootstrap_ci([3, 3, 3]) == (3.0, 3.0)
    v = np.arange(20.0)
    assert analysis.bootstrap_ci(v) == analysis.bootstrap_ci(v)
    low, high = analysis.bootstrap_ci(v)
    assert 6 < low < 9.5 < high < 13
    assert analysis.wilson_ci(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-3)


def test_out_never_overwrites(tmp_path):
    f = write(tmp_path / "a.csv", [row("none", 1)])
    out = tmp_path / "r.md"
    out.write_text("keep")
    assert analysis.main([f, "--out", str(out)]) == 1
    assert out.read_text() == "keep"

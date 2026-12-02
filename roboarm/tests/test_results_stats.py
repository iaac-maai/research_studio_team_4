"""Confidence intervals and paired comparisons for benchmark CSVs (results_stats.py)."""
import csv

import pytest

from results_stats import bootstrap_mean, group, mcnemar_exact, paired, read_rows, summarise_group, wilson


def test_wilson_known_values():
    lo, hi = wilson(8, 10)                       # textbook value: 0.490 - 0.943
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)


def test_wilson_all_or_nothing_stays_inside_0_1():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.278, abs=1e-3)
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.722, abs=1e-3)


def test_mcnemar_exact():
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)    # 2 x 0.5^5
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(8, 0) == pytest.approx(2 / 256)


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = [50.0, 52.0, 55.0, 60.0, 61.0]
    a = bootstrap_mean(values)
    assert a == bootstrap_mean(values)
    mean, lo, hi = a
    assert lo <= mean <= hi and mean == pytest.approx(55.6)
    assert all(x != x for x in bootstrap_mean([])) # nan for no successful runs


def _write(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _row(run, policy, success, mode="fixed", **extra):
    return {"layout": "config", "person": "yields", "policy": policy, "run": run, "distance_m": "0.2000",
            "margin_mode": mode, "success": str(success), "task_time_s": "50.0", "min_gap_m": "0.2",
            "moving_contact_s": "0.0", **extra}


def test_old_csvs_get_defaults_and_numbers_are_normalised(tmp_path):
    old = ["layout", "person", "policy", "run", "distance_m", "margin_mode", "success", "task_time_s",
           "min_gap_m", "moving_contact_s"]
    new = old + ["pattern", "patience_s", "check_period_s", "compute_charge"]
    _write(tmp_path / "old.csv", [_row(1, "stop", True)], old)
    _write(tmp_path / "new.csv", [_row(2, "stop", False, pattern="random", patience_s="",
                                       check_period_s="0.5000", compute_charge="0.0")], new)
    rows = read_rows([str(tmp_path / "old.csv"), str(tmp_path / "new.csv")])
    groups = group(rows)
    assert len(groups) == 1                     # same configuration once defaults are filled in
    s = summarise_group(next(iter(groups.values())))
    assert (s["n"], s["success"], s["seeds"]) == (2, 1, [1, 2])


def test_paired_uses_only_shared_seeds(tmp_path):
    fields = list(_row(1, "stop", True))
    rows = ([_row(k, "replan", True) for k in (1, 2, 3, 4)]
            + [_row(k, "stop", k == 1) for k in (1, 2, 3)])   # seed 4 has no stop run
    _write(tmp_path / "r.csv", rows, fields)
    comps = paired(group(read_rows([str(tmp_path / "r.csv")])))
    assert len(comps) == 1
    c = comps[0]
    assert c["shared"] == 3 and (c["only_a"], c["only_b"]) == (2, 0)   # sorted: replan before stop
    assert c["p"] == pytest.approx(0.5)


def test_different_scenes_are_not_compared(tmp_path):
    fields = list(_row(1, "stop", True, patience_s=""))
    rows = [_row(1, "stop", True, patience_s=""), _row(1, "replan", True, patience_s="3")]
    _write(tmp_path / "r.csv", rows, fields)
    assert paired(group(read_rows([str(tmp_path / "r.csv")]))) == []


def test_old_walk_files_are_recognised_by_their_name(tmp_path):
    old = ["layout", "person", "policy", "run", "distance_m", "margin_mode", "success", "task_time_s",
           "min_gap_m", "moving_contact_s"]
    path = tmp_path / "human_benchmark_walk_d0.20_directional_20261202_145327.csv"
    _write(path, [_row(1, "stop", True)], old)
    assert read_rows([str(path)])[0]["pattern"] == "walk"


def test_mover_runs_are_a_separate_scene_and_count_hits(tmp_path):
    fields = list(_row(1, "stop", True, mover="cart", mover_pattern="random", mover_moving_contact_s="0.5",
                       detour_ratio="1.2"))
    _write(tmp_path / "m.csv", [_row(1, "stop", True, mover="cart", mover_pattern="random",
                                     mover_moving_contact_s="0.5", detour_ratio="1.2")], fields)
    _write(tmp_path / "p.csv", [_row(1, "stop", True)], list(_row(1, "stop", True)))
    groups = group(read_rows([str(tmp_path / "m.csv"), str(tmp_path / "p.csv")]))
    assert len(groups) == 2
    cart = [g for k, g in groups.items() if "cart" in k][0]
    s = summarise_group(cart)
    assert s["mover_hits"] == 1 and s["detour_mean"] == pytest.approx(1.2)

"""The judge's arithmetic and order of work, and the report's verdict."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sprint.rl.judge import (FIRST, MODES, candidate_command, complete_snapshots, elo, next_snapshot,
                             own_snapshots, pair_statistics, parse_arguments)
from sprint.rl.report import hours_by_version, main, verdict


def test_elo_is_symmetric_and_finite_at_the_extremes() -> None:
    assert elo(0.5, 100) == 0.0
    assert elo(0.76, 100) == pytest.approx(-elo(0.24, 100)) and elo(0.76, 100) == pytest.approx(200.2, abs=0.5)
    assert elo(0.0, 100) == pytest.approx(elo(0.005, 100)) and elo(1.0, 100) == pytest.approx(-elo(0.0, 100))


def test_pair_statistics_use_the_pair_as_the_unit() -> None:
    games = [
        {"pair": 0, "a_is_white": True, "result": "1-0"}, {"pair": 0, "a_is_white": False, "result": "1-0"},
        {"pair": 1, "a_is_white": True, "result": "1/2-1/2"}, {"pair": 1, "a_is_white": False, "result": "0-1"},
        {"pair": 2, "a_is_white": True, "result": "0-1"}, {"pair": 2, "a_is_white": False, "result": "1-0"},
    ]
    score, error = pair_statistics(games)
    assert score == pytest.approx((0.5 + 0.75 + 0.0) / 3)
    assert error == pytest.approx((((0.5 - score) ** 2 + (0.75 - score) ** 2 + score ** 2) / 2 / 3) ** 0.5)
    assert pair_statistics(games[:2])[0] == 0.5
    with pytest.raises(ValueError):
        pair_statistics([])


def test_the_start_is_judged_first_then_the_newest_and_the_last_snapshot_ends_it() -> None:
    pool = [FIRST, "snap-000010.pt", "snap-000020.pt"]
    assert next_snapshot(pool, set(), None) == FIRST
    assert next_snapshot(pool, {FIRST}, None) == "snap-000020.pt"
    assert next_snapshot(pool, {FIRST, "snap-000020.pt"}, None) == "snap-000010.pt"
    assert next_snapshot(pool, set(pool), None) is None
    assert next_snapshot(pool, {FIRST}, "snap-000023.pt") == "snap-000023.pt"  # older ones are dropped at the end
    assert next_snapshot(pool, {FIRST, "snap-000023.pt"}, "snap-000023.pt") is None
    assert next_snapshot(pool, set(), "snap-000023.pt") == FIRST


def test_only_the_runs_own_snapshots_are_judged() -> None:
    pool = ["seed-snap-000100.pt", "seed-snap-000545.pt", "snap-000000.pt", "snap-000010.pt"]
    assert own_snapshots(pool) == ["snap-000000.pt", "snap-000010.pt"]  # seeds are opponents in training only
    assert next_snapshot(own_snapshots(pool), {"snap-000000.pt", "snap-000010.pt"}, None) is None


def test_a_snapshot_is_complete_once_every_mode_asked_for_has_its_line() -> None:
    judged = {(FIRST, "greedy"), (FIRST, "sampled"), ("snap-000010.pt", "greedy")}
    assert complete_snapshots(judged, MODES) == {FIRST}
    assert complete_snapshots(judged, ("greedy",)) == {FIRST, "snap-000010.pt"}
    assert complete_snapshots(judged, ("sampled",)) == {FIRST}
    assert complete_snapshots(set(), MODES) == set()
    assert parse_arguments(["--run", "r", "--opponent", "o"]).modes == list(MODES)
    assert parse_arguments(["--run", "r", "--opponent", "o", "--modes", "sampled"]).modes == ["sampled"]


def test_the_two_modes_differ_only_in_how_long_the_bot_samples() -> None:
    greedy = candidate_command(Path("/runs/a b/snap-000000.pt"), "greedy", 0.5, 4)
    sampled = candidate_command(Path("/runs/a b/snap-000000.pt"), "sampled", 0.5, 4)
    assert greedy == ("python -m sprint.bot.net_bot --checkpoint '/runs/a b/snap-000000.pt' --temperature 0.5 "
                      "--sample-moves 4 --seed {seed}")
    assert sampled == greedy.replace(" --sample-moves 4", "")
    with pytest.raises(ValueError):
        candidate_command(Path("x.pt"), "argmax", 0.5, 4)


def _row(version: int, elo_value: float, error: float = 30.0, mode: str = "greedy") -> dict:
    return {"snapshot": f"snap-{version:06d}.pt", "mode": mode, "version": version, "games": 240, "score": 0.2,
            "score_se": 0.02, "elo": elo_value, "elo_se": error}


def test_the_verdict_needs_the_gain_and_a_last_snapshot_that_still_rises() -> None:
    assert verdict([_row(0, -340)], 100)["passed"] is False
    rising = verdict([_row(0, -340), _row(40, -260), _row(80, -220)], 100)
    assert rising["passed"] and rising["gain"] == 120 and rising["gain_se"] == pytest.approx(42.4, abs=0.1)
    assert not verdict([_row(0, -340), _row(40, -200), _row(80, -220)], 100)["passed"]  # past the mark but falling
    assert not verdict([_row(0, -340), _row(40, -300), _row(80, -260)], 100)["passed"]  # rising but short of it
    assert verdict([_row(80, -220), _row(0, -340)], 100)["passed"]  # two snapshots: order by version, no trend test


def test_the_report_prints_the_curve_with_training_hours(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    metrics = [{"iteration": 1, "version": 0, "hours": 0.01, "rows": 1000, "games": 30},
               {"iteration": 2, "version": 1, "hours": 0.02, "rows": 1000, "games": 30},
               {"iteration": 3, "version": 2, "hours": 0.05, "rows": 1000, "games": 30}]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in metrics))
    judged = (_row(0, -340), _row(2, -200), _row(0, -300, mode="sampled"), _row(2, -290, mode="sampled"))
    (tmp_path / "judge.jsonl").write_text("".join(json.dumps(row) + "\n" for row in judged))
    assert hours_by_version(metrics) == {0: 0.0, 1: 0.02, 2: 0.05}
    assert main(["--run", str(tmp_path), "--mark", "100"]) == 0
    printed = capsys.readouterr().out
    assert "3 iterations, version 2" in printed and "verdict: PASS" in printed
    assert "for information: FAIL (gain +10" in printed and printed.index("greedy:") < printed.index("sampled:")
    assert "      2   0.05    240" in printed

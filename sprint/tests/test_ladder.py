"""Summaries of our own ladder games, from replays in the arena's format."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sprint.arena import ladder

FIXTURE = Path(__file__).parent / "fixtures" / "replay_68254aiz.json"
WHITE_TEAM = "4c181de5ace742458d7a6f91d657e912"  # "Ex Republics", which lost this game as White


@pytest.fixture(scope="module")
def replay() -> dict:
    return json.loads(FIXTURE.read_text())


def test_a_game_is_described_from_our_side(replay: dict) -> None:
    row = ladder.describe(replay, WHITE_TEAM, {"strongly-invisible": 2004.0})
    assert row["colour"] == "white" and row["points"] == 0.0
    assert row["opponent"] == "Strongly Invisible" and row["opponent_rating"] == 2004.0
    assert row["version"] == 32 and row["plies"] == 93
    assert row["ending"] in ("walked into an attack", "failed to escape a hidden check", "failed to escape a visible check")
    assert 0.0 < row["seconds_per_move"] < 10.0


def test_the_winner_is_told_how_the_opponent_fell(replay: dict) -> None:
    row = ladder.describe(replay, "strongly-invisible", {})
    assert row["colour"] == "black" and row["points"] == 1.0
    assert row["opponent"] == "Ex Republics" and row["opponent_rating"] is None
    assert row["ending"].startswith("opponent ")


def test_a_forfeit_is_reported_as_such(replay: dict) -> None:
    forfeited = {**replay, "result": "0-1", "reason": "Time forfeit", "frames": replay["frames"][:11]}
    assert ladder.describe(forfeited, WHITE_TEAM, {})["ending"] == "Time forfeit"
    assert ladder.describe(forfeited, "strongly-invisible", {})["ending"] == "opponent: Time forfeit"


def test_summary_groups_by_version_opponent_strength_and_ending() -> None:
    rows = [
        {"points": 1.0, "version": 2, "opponent": "A", "opponent_rating": 2100.0, "ending": "opponent walked into an attack",
         "colour": "white", "plies": 40, "seconds_per_move": 3.0},
        {"points": 0.0, "version": 2, "opponent": "A", "opponent_rating": 2100.0, "ending": "walked into an attack",
         "colour": "black", "plies": 50, "seconds_per_move": 3.2},
        {"points": 0.5, "version": 3, "opponent": "B", "opponent_rating": 1600.0, "ending": "Threefold repetition",
         "colour": "white", "plies": 90, "seconds_per_move": 2.8},
        {"points": 1.0, "version": 3, "opponent": "C", "opponent_rating": None, "ending": "opponent: Time forfeit",
         "colour": "black", "plies": 12, "seconds_per_move": 3.1},
    ]
    summary = ladder.summarize(rows)
    assert summary["games"] == 4 and summary["points"] == 2.5 and summary["score"] == pytest.approx(0.625)
    assert summary["by_version"] == {2: {"games": 2, "points": 1.0}, 3: {"games": 2, "points": 1.5}}
    assert summary["by_opponent_rating"]["1900+"] == {"games": 2, "points": 1.0}
    assert summary["by_opponent_rating"]["below 1700"] == {"games": 1, "points": 0.5}
    assert summary["by_opponent_rating"]["unrated"] == {"games": 1, "points": 1.0}
    assert summary["losses_by_ending"] == {"walked into an attack": 1}
    assert summary["by_colour"] == {"white": {"games": 2, "points": 1.5}, "black": {"games": 2, "points": 1.0}}

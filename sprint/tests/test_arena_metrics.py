"""Replay statistics must agree with the independently computed dataset labels."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sprint.arena.metrics import SideStats, replay_stats
from sprint.data.build_dataset import encode_game, replay_frames
from sprint.data.replay_store import compact_record

FIXTURES = Path(__file__).parent / "fixtures"


def _as_replay(record: dict) -> dict:
    frames = [{"white": frame.white, "black": frame.black, "move": None} for frame in replay_frames(record["moves"])]
    for index, uci in enumerate(record["moves"]):
        frames[index + 1]["move"] = uci
    return {"frames": frames}


def _records() -> list[dict]:
    games = [json.loads(line) for line in (FIXTURES / "games_small.jsonl").read_text().splitlines()]
    return [compact_record(json.loads((FIXTURES / "replay_68254aiz.json").read_text())), *games]


@pytest.mark.parametrize("record", _records(), ids=lambda record: record["id"])
def test_counts_match_the_dataset_labels(record: dict) -> None:
    stats = replay_stats(_as_replay(record))
    labels = encode_game(record, game_index=0, teams={})
    for side, colour in (("white", 1), ("black", 0)):
        rows = labels["color"] == colour
        mine = stats[side]
        assert mine.moves == int(rows.sum())
        assert mine.in_check_visible + mine.in_check_hidden == int(labels["in_check"][rows].sum())
        failed = int((labels["move_loses"] & labels["in_check"])[rows].sum())
        assert mine.failed_visible + mine.failed_hidden == failed
        assert mine.walked_in == int((labels["move_loses"] & ~labels["in_check"])[rows].sum())


def test_the_fixture_set_contains_both_kinds_of_check_and_of_loss() -> None:
    total = SideStats()
    for record in _records():
        stats = replay_stats(_as_replay(record))
        total = total + stats["white"] + stats["black"]
    assert total.in_check_visible > 0 and total.in_check_hidden > 0
    assert total.failed_visible + total.failed_hidden > 0 and total.walked_in > 0
    rates = total.rates()
    assert rates["moves"] == total.moves
    assert 0 <= rates["failed_hidden_rate"] <= 1


def test_rates_are_nan_without_data_instead_of_dividing_by_zero() -> None:
    rates = SideStats().rates()
    assert rates["moves"] == 0 and rates["walked_in_per_1000_moves"] != rates["walked_in_per_1000_moves"]

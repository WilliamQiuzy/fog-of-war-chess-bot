"""Unit tests for the replay archive format (no network)."""
from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import pytest

from sprint.data.replay_store import (
    ReplayFormatError,
    ShardWriter,
    compact_record,
    is_raw_sample,
    iter_shard_records,
    scan_done_ids,
)

FIXTURE = Path(__file__).parent / "fixtures" / "replay_68254aiz.json"


@pytest.fixture()
def raw() -> dict:
    return json.loads(FIXTURE.read_text())


def test_compact_record_keeps_everything_needed_to_rebuild_the_game(raw: dict) -> None:
    record = compact_record(raw)

    frames = raw["frames"]
    assert record["id"] == "68254aiz"
    assert record["plies"] == len(frames) - 1 == 93
    assert record["moves"] == [frame["move"] for frame in frames[1:]]
    assert record["clocks"] == [frame["clocks"] for frame in frames]
    assert record["finalBoard"] == frames[-1]["board"]
    assert (record["result"], record["reason"]) == ("0-1", "King capturable")
    assert record["white"] == "Ex Republics" and record["black"] == "Strongly Invisible"
    assert record["whiteVersion"] == 32 and record["blackVersion"] == 42
    assert record["blackStaff"] is True and record["whiteStaff"] is False
    assert record["tc"] == [180.0, 2.0]
    assert record["rulesVersion"] == "fow-v1"


def test_compact_record_is_much_smaller_than_the_raw_replay(raw: dict) -> None:
    compact = json.dumps(compact_record(raw), separators=(",", ":"))
    assert len(compact) < len(json.dumps(raw)) / 5


def test_compact_record_does_not_mutate_its_input(raw: dict) -> None:
    before = copy.deepcopy(raw)
    compact_record(raw)
    assert raw == before


@pytest.mark.parametrize(
    "damage",
    [
        lambda r: r["frames"].pop(3),  # ply gap
        lambda r: r["frames"][0].update(move="e2e4"),  # frame 0 must have no move
        lambda r: r["frames"][5].update(move=None),  # later frames need a move
        lambda r: r["frames"][2].update(board="x" * 63),  # malformed board
        lambda r: r.update(frames=[]),
        lambda r: r.pop("id"),
    ],
)
def test_compact_record_rejects_structurally_broken_replays(raw: dict, damage) -> None:
    damage(raw)
    with pytest.raises(ReplayFormatError):
        compact_record(raw)


def test_raw_sample_selection_is_deterministic_and_about_one_percent() -> None:
    ids = [f"{n:08x}" for n in range(20000)]
    chosen = [game_id for game_id in ids if is_raw_sample(game_id)]
    assert chosen == [game_id for game_id in ids if is_raw_sample(game_id)]
    assert 100 <= len(chosen) <= 300


def test_shard_writer_rotates_and_round_trips(tmp_path: Path) -> None:
    records = [{"id": f"game{n:04d}", "moves": ["e2e4"] * n} for n in range(7)]
    with ShardWriter(tmp_path, prefix="compact", shard_size=3) as writer:
        for record in records:
            writer.write(record)

    shards = sorted(tmp_path.glob("compact-*.jsonl.gz"))
    assert len(shards) == 3
    loaded = [rec for shard in shards for rec in iter_shard_records(shard)]
    assert loaded == records
    assert scan_done_ids(tmp_path, prefix="compact") == {r["id"] for r in records}


def test_new_writer_never_appends_to_an_existing_shard(tmp_path: Path) -> None:
    with ShardWriter(tmp_path, prefix="compact", shard_size=10) as writer:
        writer.write({"id": "a"})
    with ShardWriter(tmp_path, prefix="compact", shard_size=10) as writer:
        writer.write({"id": "b"})
    assert len(list(tmp_path.glob("compact-*.jsonl.gz"))) == 2
    assert scan_done_ids(tmp_path, prefix="compact") == {"a", "b"}


def test_truncated_shard_tail_is_tolerated_and_not_counted(tmp_path: Path) -> None:
    with ShardWriter(tmp_path, prefix="compact", shard_size=100) as writer:
        for n in range(50):
            writer.write({"id": f"g{n}", "pad": "x" * 200})
    shard = next(tmp_path.glob("compact-*.jsonl.gz"))
    data = shard.read_bytes()
    shard.write_bytes(data[: len(data) // 2])  # simulate a crash mid-write

    done = scan_done_ids(tmp_path, prefix="compact")
    assert 0 < len(done) < 50
    assert done <= {f"g{n}" for n in range(50)}


def test_shards_are_plain_gzip_jsonl(tmp_path: Path) -> None:
    with ShardWriter(tmp_path, prefix="raw", shard_size=5) as writer:
        writer.write({"id": "z", "n": 1})
    shard = next(tmp_path.glob("raw-*.jsonl.gz"))
    with gzip.open(shard, "rt") as handle:
        assert [json.loads(line) for line in handle] == [{"id": "z", "n": 1}]

"""Tests for the replay fetcher's pure logic (index walking, pacing). No network."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sprint.data import fetch_replays
from sprint.data.fetch_replays import (
    ArenaClient,
    Archiver,
    FetchError,
    IndexState,
    TokenBucket,
    walk_index,
)
from sprint.data.replay_store import ShardWriter, scan_done_ids

PAGE = 3


class FakeArena:
    """Newest-first paginated game list whose cursors survive new games arriving."""

    def __init__(self, count: int) -> None:
        self.games = [{"id": f"g{n:03d}"} for n in range(count - 1, -1, -1)]
        self.calls: list[str | None] = []

    def add_new(self, count: int) -> None:
        start = len(self.games)
        self.games = [{"id": f"g{n:03d}"} for n in range(start + count - 1, start - 1, -1)] + self.games

    def page(self, cursor: str | None) -> dict[str, Any]:
        self.calls.append(cursor)
        start = 0 if cursor is None else next(
            i for i, game in enumerate(self.games) if game["id"] == cursor
        ) + 1
        chunk = self.games[start:start + PAGE]
        more = start + PAGE < len(self.games)
        return {"games": chunk, "nextCursor": chunk[-1]["id"] if chunk and more else None}


def collect(
    arena: FakeArena,
    known: set[str],
    state: IndexState,
    max_pages: int | None = None,
    lose_last_page_after: int | None = None,
) -> tuple[list[str], IndexState]:
    """Drive walk_index the way the fetcher does: store a page's games, then its state.

    ``lose_last_page_after`` simulates a crash while storing the final page: only that
    many of its games are stored and its state is never saved.
    """
    seen: list[str] = []
    pages = 0
    for page in walk_index(arena.page, known, state):
        pages += 1
        last = max_pages is not None and pages >= max_pages
        games = page.games
        if last and lose_last_page_after is not None:
            games = games[:lose_last_page_after]
        for game in games:
            seen.append(game["id"])
            known.add(game["id"])
        if last and lose_last_page_after is not None:
            break
        state = page.state
        if last:
            break
    return seen, state


def test_first_run_walks_every_game_newest_first() -> None:
    arena = FakeArena(10)
    seen, state = collect(arena, set(), IndexState())
    assert seen == [f"g{n:03d}" for n in range(9, -1, -1)]
    assert state.tail_done


def test_resume_picks_up_new_games_then_continues_from_the_saved_tail() -> None:
    arena = FakeArena(20)
    known: set[str] = set()
    first, state = collect(arena, known, IndexState(), max_pages=2)
    assert first == [f"g{n:03d}" for n in range(19, 13, -1)]
    assert not state.tail_done

    arena.add_new(5)  # games g020..g024 are played while we were away
    arena.calls.clear()
    second, state = collect(arena, known, state)

    assert second[:5] == [f"g{n:03d}" for n in range(24, 19, -1)]  # head first
    assert sorted(first + second) == [f"g{n:03d}" for n in range(25)]  # nothing lost
    assert len(set(first + second)) == 25  # nothing duplicated
    assert state.tail_done
    # The already-indexed middle is skipped rather than re-walked page by page.
    assert len(arena.calls) <= 2 + 1 + 5


def test_crash_while_storing_a_page_loses_nothing_on_resume() -> None:
    arena = FakeArena(12)
    known: set[str] = set()
    first, state = collect(arena, known, IndexState(), max_pages=3, lose_last_page_after=1)
    assert len(first) == 7

    second, state = collect(arena, known, state)
    assert sorted(first + second) == [f"g{n:03d}" for n in range(12)]
    assert len(set(first + second)) == 12
    assert state.tail_done


def test_finished_index_only_needs_a_head_check() -> None:
    arena = FakeArena(9)
    known: set[str] = set()
    _, state = collect(arena, known, IndexState())
    arena.calls.clear()
    seen, state = collect(arena, known, state)
    assert seen == [] and state.tail_done
    assert len(arena.calls) == 1


def test_empty_arena_terminates() -> None:
    seen, state = collect(FakeArena(0), set(), IndexState())
    assert seen == [] and state.tail_done


def test_state_round_trips_through_json() -> None:
    state = IndexState(tail_cursor="abc", tail_done=False)
    assert IndexState.from_json(state.to_json()) == state
    assert IndexState.from_json({}) == IndexState()


def test_token_bucket_enforces_the_average_rate() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    bucket = TokenBucket(rate=4.0, clock=clock, sleep=sleep)
    for _ in range(9):
        bucket.acquire()
    assert now[0] == pytest.approx(2.0, abs=1e-6)  # 8 waits of 0.25 s after the first

    bucket.set_rate(1.0)
    bucket.acquire()
    assert now[0] == pytest.approx(3.0, abs=1e-6)


def test_token_bucket_rejects_nonpositive_rates() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate=0.0)


def test_walk_stops_on_a_cursor_that_does_not_advance() -> None:
    def stuck(cursor: str | None) -> dict[str, Any]:
        return {"games": [{"id": "g1"}], "nextCursor": "same"}

    with pytest.raises(RuntimeError, match="cursor"):
        for _ in walk_index(stuck, set(), IndexState()):
            pass


class ScriptedClient(ArenaClient):
    """ArenaClient whose network layer replays a fixed list of responses."""

    def __init__(self, bucket: TokenBucket, script: list[tuple[int, dict[str, str], bytes]]) -> None:
        super().__init__(bucket)
        self.script = list(script)
        self.requests = 0

    def _request(self, path: str) -> tuple[int, dict[str, str], bytes]:
        self.requests += 1
        return self.script.pop(0)


@pytest.fixture()
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make retries instant, and record how long the client wanted to wait."""
    waits: list[float] = []
    monkeypatch.setattr(fetch_replays.time, "sleep", waits.append)
    monkeypatch.setattr(ArenaClient, "_consecutive_failures", 0)
    return waits


def _bucket(rate: float) -> TokenBucket:
    return TokenBucket(rate, clock=lambda: 0.0, sleep=lambda seconds: None)


def test_a_rate_limit_reply_never_raises_the_configured_rate(no_waiting: list[float]) -> None:
    bucket = _bucket(0.5)
    client = ScriptedClient(bucket, [(429, {"retry-after": "7"}, b""), (200, {}, b'{"ok": true}')])
    assert client.get_json("/x") == {"ok": True}
    assert bucket.rate <= 0.5
    assert max(no_waiting) >= 7  # Retry-After is honoured

    fast = _bucket(8.0)
    ScriptedClient(fast, [(429, {}, b""), (200, {}, b"{}")]).get_json("/x")
    assert 1.0 <= fast.rate < 8.0  # and a fast run does slow down


@pytest.mark.parametrize("body", [b"<html>busy</html>", b"[1, 2, 3]", b"", b"\xff\xfe"])
def test_a_reply_that_is_not_a_json_object_is_a_fetch_error(no_waiting: list[float], body: bytes) -> None:
    client = ScriptedClient(_bucket(5.0), [(200, {}, body)] * 10)
    with pytest.raises(FetchError):
        client.get_json("/x")


def test_server_errors_are_retried_then_given_up(no_waiting: list[float]) -> None:
    client = ScriptedClient(_bucket(5.0), [(500, {}, b"")] * 2 + [(200, {}, b'{"id": "a"}')])
    assert client.get_json("/x") == {"id": "a"}
    assert client.requests == 3
    hopeless = ScriptedClient(_bucket(5.0), [(503, {}, b"")] * 20)
    with pytest.raises(FetchError):
        hopeless.get_json("/x")
    assert hopeless.requests == fetch_replays.MAX_ATTEMPTS


def test_only_one_archiver_may_use_a_directory(tmp_path: Path) -> None:
    first = Archiver(tmp_path, rate=5.0, workers=1, max_games=None)
    with pytest.raises(RuntimeError, match="already"):
        Archiver(tmp_path, rate=5.0, workers=1, max_games=None)
    first.close()
    Archiver(tmp_path, rate=5.0, workers=1, max_games=None).close()  # free again once released


def test_unusual_replays_are_set_aside_instead_of_stopping_the_run(tmp_path: Path) -> None:
    good = json.loads((Path(__file__).parent / "fixtures" / "replay_68254aiz.json").read_text())
    weird_clock = {**good, "id": "weird001", "frames": [{**good["frames"][0], "clocks": [None, 1.0]}]}
    not_frames = {**good, "id": "weird002", "frames": "oops"}
    odd_name = {**good, "id": "weird003", "white": "team \udc80 name", "frames": []}
    archiver = Archiver(tmp_path, rate=5.0, workers=1, max_games=None)
    for raw in (good, weird_clock, not_frames, odd_name):
        archiver._store(raw["id"], raw)
    archiver.close()
    assert scan_done_ids(tmp_path, "compact") == {good["id"]}
    assert scan_done_ids(tmp_path, "odd") == {"weird001", "weird002", "weird003"}


def test_a_closed_shard_writer_refuses_further_records(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path, prefix="compact", shard_size=10)
    writer.write({"id": "a"})
    writer.close()
    with pytest.raises(ValueError):
        writer.write({"id": "b"})
    assert len(list(tmp_path.glob("compact-*.jsonl.gz"))) == 1

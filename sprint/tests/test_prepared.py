"""The prepared table: stored moves for games an opponent repeats, found by a hash of our own turns.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider sprint/tests/test_prepared.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import chess
import pytest

from sprint.bot import search_bot
from sprint.bot.search_bot import SearchPlayer, load_prepared, trail_after, trail_at, trail_start
from sprint.search.pywrap import build_library
from sprint.search.testkit import referee


@pytest.fixture(scope="session", autouse=True)
def library() -> Path:
    return build_library()


def _lines(log: io.StringIO) -> list[dict]:
    """The statistics lines of a player's log."""
    return [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")]


def _black_after(first: str) -> tuple[referee.FowBoard, str]:
    """(the board after White's first move, what Black sees of it)."""
    board = referee.FowBoard()
    board.push(chess.Move.from_uci(first))
    return board, referee.observation(board, chess.BLACK)


def _player(monkeypatch: pytest.MonkeyPatch, table: Path, log: io.StringIO) -> SearchPlayer:
    monkeypatch.setattr(search_bot, "PREPARED_FILE", table)
    return SearchPlayer(chess.BLACK, seed=3, max_particles=300, threads=1, budget_scale=0.03,
                        options={"max_depth": 1}, log=log)


def test_the_trail_depends_on_the_side_on_every_view_and_on_every_move() -> None:
    white, black = trail_start(chess.WHITE), trail_start(chess.BLACK)
    assert white != black
    key = trail_at(black, "view one")
    assert len(key) == 16 and key == trail_at(black, "view one")
    assert key != trail_at(white, "view one") and key != trail_at(black, "view two")
    assert trail_after(key, "e7e5") != trail_after(key, "c7c6")
    # The second turn's key carries the first turn with it.
    assert trail_at(trail_after(key, "e7e5"), "view two") != trail_at(trail_after(key, "c7c6"), "view two")


def test_a_table_that_is_missing_or_broken_is_an_empty_table(tmp_path: Path) -> None:
    assert load_prepared(tmp_path / "absent.json") == {}
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert load_prepared(broken) == {}
    a_list = tmp_path / "list.json"
    a_list.write_text("[1, 2]")
    assert load_prepared(a_list) == {}
    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({"aa": {"move": "e2e4"}, "bb": "e2e4"}))
    assert load_prepared(mixed) == {"aa": {"move": "e2e4"}}  # an entry that is no object is dropped


def test_a_stored_move_is_played_and_the_next_one_needs_the_same_game(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    board, view = _black_after("d2d4")
    first = trail_at(trail_start(chess.BLACK), view)
    after = referee.FowBoard()
    for uci in ("d2d4", "g8h6", "a2a3"):
        after.push(chess.Move.from_uci(uci))
    second = trail_at(trail_after(first, "g8h6"), referee.observation(after, chess.BLACK))
    table = tmp_path / "prepared.json"
    table.write_text(json.dumps({first.hex(): {"move": "g8h6"}, second.hex(): {"move": "h6g8"}}))
    log = io.StringIO()
    player = _player(monkeypatch, table, log)
    player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
    player.observe(view)
    move = player.choose(60.0)
    assert move.uci() == "g8h6"  # no search would start with it
    player.record(move)
    board.push(move)
    player.observe(referee.observation(board, chess.BLACK))
    board.push(chess.Move.from_uci("a2a3"))
    player.observe(referee.observation(board, chess.BLACK))
    again = player.choose(60.0)
    assert again.uci() == "h6g8"
    lines = _lines(log)
    assert [line["prep"] for line in lines] == [{"move": "g8h6"}, {"move": "h6g8"}]
    assert [line["key"] for line in lines] == [first.hex()[:8], second.hex()[:8]]
    assert all(line["fallbacks"] == 0 for line in lines)


def test_another_game_leaves_the_table_and_the_bot_plays_its_own_move(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored game goes 1.d4 Nh6 2.a3; in this one White takes the knight, and the second entry is not reached."""
    board, view = _black_after("d2d4")
    first = trail_at(trail_start(chess.BLACK), view)
    stored = referee.FowBoard()
    for uci in ("d2d4", "g8h6", "a2a3"):
        stored.push(chess.Move.from_uci(uci))
    second = trail_at(trail_after(first, "g8h6"), referee.observation(stored, chess.BLACK))
    table = tmp_path / "prepared.json"
    table.write_text(json.dumps({first.hex(): {"move": "g8h6"}, second.hex(): {"move": "a7a6"}}))
    log = io.StringIO()
    player = _player(monkeypatch, table, log)
    player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
    player.observe(view)
    move = player.choose(60.0)
    assert move.uci() == "g8h6"
    player.record(move)
    board.push(move)
    player.observe(referee.observation(board, chess.BLACK))
    board.push(chess.Move.from_uci("c1h6"))  # not the stored reply, and Black sees it
    assert referee.observation(board, chess.BLACK) != referee.observation(stored, chess.BLACK)
    player.observe(referee.observation(board, chess.BLACK))
    again = player.choose(60.0)
    assert again in referee.fow_moves(board)
    lines = _lines(log)
    assert lines[0]["prep"] == {"move": "g8h6"} and "prep" not in lines[1]
    assert lines[1]["key"] != second.hex()[:8]


def test_the_same_views_reach_the_table_whatever_the_unseen_moves_were(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The key is made of what we saw: Black sees the same after 1.e4 as after 1.d4, so both reach the first entry."""
    _, stored_view = _black_after("d2d4")
    board, view = _black_after("e2e4")
    assert view == stored_view
    first = trail_at(trail_start(chess.BLACK), stored_view)
    table = tmp_path / "prepared.json"
    table.write_text(json.dumps({first.hex(): {"move": "g8h6"}}))
    log = io.StringIO()
    player = _player(monkeypatch, table, log)
    player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
    player.observe(view)
    assert player.choose(60.0).uci() == "g8h6" and _lines(log)[0]["prep"] == {"move": "g8h6"}


def test_a_stored_move_that_is_not_legal_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    board, view = _black_after("d2d4")
    first = trail_at(trail_start(chess.BLACK), view)
    table = tmp_path / "prepared.json"
    table.write_text(json.dumps({first.hex(): {"move": "e7e2"}}))
    log = io.StringIO()
    player = _player(monkeypatch, table, log)
    player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
    player.observe(view)
    move = player.choose(60.0)
    assert move in referee.fow_moves(board) and move.uci() != "e7e2"
    line = _lines(log)[0]
    assert line["prep"] == {} and line["fallbacks"] == 0  # the entry was found, and nothing of it was used


def test_an_entry_with_a_wait_window_needs_the_first_move_to_have_taken_that_long(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Black is idle while White makes its first move: an entry may ask for that time to lie in a window."""
    _, view = _black_after("d2d4")
    first = trail_at(trail_start(chess.BLACK), view)
    table = tmp_path / "prepared.json"
    table.write_text(json.dumps({first.hex(): {"move": "g8h6", "wait": [0.15, 0.60]}}))
    played = {}
    for waited in (0.30, 0.01, 3.0):
        log = io.StringIO()
        player = _player(monkeypatch, table, log)
        player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
        player.observe(view)
        player.waited = waited  # as if the other side's first move had taken this long
        played[waited] = player.choose(60.0).uci()
        line = _lines(log)[0]
        assert line["wait"] == waited and ("prep" in line) == (waited == 0.30)
    assert played[0.30] == "g8h6"


def test_the_wait_is_the_idle_time_before_the_first_turn_and_is_logged_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    log = io.StringIO()
    player = _player(monkeypatch, tmp_path / "absent.json", log)
    board, view = _black_after("d2d4")
    player.observe(referee.observation(referee.FowBoard(), chess.BLACK))
    time.sleep(0.3)  # the other side thinks; we use no processor time
    player.observe(view)
    move = player.choose(60.0)
    assert 0.25 <= player.waited < 5.0
    player.record(move)
    board.push(move)
    player.observe(referee.observation(board, chess.BLACK))
    board.push(chess.Move.from_uci("a2a3"))
    player.observe(referee.observation(board, chess.BLACK))
    player.choose(60.0)
    lines = _lines(log)
    assert lines[0]["wait"] == round(player.waited, 3) and "wait" not in lines[1]


def test_the_packager_puts_the_table_where_the_bot_looks_for_it() -> None:
    from sprint.box import package_bot

    assert package_bot.REPO / package_bot.PREPARED_FILE == search_bot.PREPARED_FILE

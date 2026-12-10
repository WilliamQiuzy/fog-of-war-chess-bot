"""Tests of v15's two additions to the package's search_bot.py.  Run against an unpacked, patched package:

    cd PACKAGE && FOW_SEARCH_NO_BUILD=1 FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s6/libfowsearch.dylib \
        PYTHONPATH=. python -m pytest -q ~/fow-sprint/runs/analysis/handover-2026-12-08/test_v15.py
"""
import hashlib
import io
import json

import chess
import pytest

from sprint.bot import search_bot
from sprint.bot.search_bot import AHEAD_MATERIAL, LINE_KEY_LENGTH, REPEAT_MARGINS, SearchPlayer, fresher_move, load_lines

START = "RNBQKBNRPPPPPPPP" + "-" * 16 + "?" * 32


def row(move, q, r=0, l=0.0, f=1):
    return {"m": move, "v": q, "q": q, "r": r, "l": l, "f": f, "p": 0.1}


def score(entry):
    return entry["q"]


# ---------------------------------------------------------------- load_lines

def test_lines_missing_file_is_no_lines(tmp_path):
    assert load_lines(tmp_path / "none.json") == {}


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '"text"', ""])
def test_lines_unreadable_table_is_no_lines(tmp_path, text):
    path = tmp_path / "lines.json"
    path.write_text(text)
    assert load_lines(path) == {}


def test_lines_keeps_text_rows_only(tmp_path):
    path = tmp_path / "lines.json"
    path.write_text(json.dumps({"ab": "d2d4", "cd": 5, "ef": None}))
    assert load_lines(path) == {"ab": "d2d4"}


# ---------------------------------------------------------------- fresher_move

def test_fresher_replaces_a_repeat_when_ahead():
    top = [row("g1h1", 0.50, r=1), row("a2a3", 0.45), row("h2h3", 0.44)]
    assert fresher_move("g1h1", top, AHEAD_MATERIAL, score) == "a2a3"


def test_fresher_not_when_level_or_behind():
    top = [row("g1h1", 0.50, r=1), row("a2a3", 0.49)]
    assert fresher_move("g1h1", top, AHEAD_MATERIAL - 1, score) == "g1h1"
    assert fresher_move("g1h1", top, -500, score) == "g1h1"


def test_fresher_leaves_a_move_that_does_not_repeat():
    top = [row("g1h1", 0.50), row("a2a3", 0.49)]
    assert fresher_move("g1h1", top, 900, score) == "g1h1"


def test_fresher_margin_is_half_a_pawn_for_a_second_occurrence():
    inside = [row("g1h1", 0.50, r=1), row("a2a3", 0.50 - REPEAT_MARGINS[0] + 0.001)]
    outside = [row("g1h1", 0.50, r=1), row("a2a3", 0.50 - REPEAT_MARGINS[0] - 0.001)]
    assert fresher_move("g1h1", inside, 300, score) == "a2a3"
    assert fresher_move("g1h1", outside, 300, score) == "g1h1"


def test_fresher_margin_is_a_pawn_for_a_third_occurrence_and_beyond():
    for count in (2, 3, 7):
        inside = [row("g1h1", 0.50, r=count), row("a2a3", 0.50 - REPEAT_MARGINS[1] + 0.001)]
        outside = [row("g1h1", 0.50, r=count), row("a2a3", 0.50 - REPEAT_MARGINS[1] - 0.001)]
        assert fresher_move("g1h1", inside, 300, score) == "a2a3"
        assert fresher_move("g1h1", outside, 300, score) == "g1h1"


def test_fresher_never_takes_a_riskier_or_unfinished_move():
    top = [row("g1h1", 0.50, r=1), row("a2a3", 0.50, l=0.01), row("h2h3", 0.50, f=0)]
    assert fresher_move("g1h1", top, 300, score) == "g1h1"


def test_fresher_needs_fewer_repeats_not_as_many():
    top = [row("g1h1", 0.50, r=1), row("f1e1", 0.55, r=1)]
    assert fresher_move("g1h1", top, 300, score) == "g1h1"
    top = [row("g1h1", 0.50, r=2), row("f1e1", 0.45, r=1), row("a2a3", 0.40)]
    assert fresher_move("g1h1", top, 300, score) == "f1e1"  # the best of those that repeat less


def test_fresher_lets_a_capture_stand():
    top = [row("g1h1", 0.50, r=1), row("a2a3", 0.50)]
    assert fresher_move("g1h1", top, 300, score, capture=True) == "g1h1"


def test_fresher_with_a_move_the_table_does_not_know():
    assert fresher_move("g1h1", [row("a2a3", 0.5)], 300, score) == "g1h1"
    assert fresher_move("g1h1", [], 300, score) == "g1h1"


# ---------------------------------------------------------------- the player's side

class Tracker:
    def __init__(self, view):
        self.current = view


def bare_player(lines, view=START):
    """A player with only what ``_line`` and ``_fresher`` read."""
    player = SearchPlayer.__new__(SearchPlayer)
    player.lines, player._seen, player.line_move, player.repeat = lines, hashlib.sha1(), None, None
    player.tracker, player.log, player.side = Tracker(view), io.StringIO(), chess.WHITE
    return player


def key_of(*views):
    history = hashlib.sha1()
    for view in views:
        history.update(view.encode())
    return history.hexdigest()[:LINE_KEY_LENGTH]


def test_line_plays_the_move_of_a_known_history():
    player = bare_player({key_of(START): "d2d4"})
    legal = list(chess.Board().legal_moves)
    assert player._line(legal) == chess.Move.from_uci("d2d4")
    assert player.line_move == "d2d4"


def test_line_key_is_the_whole_history_of_views():
    second = START[:11] + "-" + START[12:27] + "P" + START[28:]
    player = bare_player({key_of(START, second): "g1f3"})
    legal = list(chess.Board().legal_moves)
    assert player._line(legal) is None and player.line_move is None  # the first view alone is not in the table
    player.tracker.current = second
    assert player._line(legal) == chess.Move.from_uci("g1f3")
    fresh = bare_player({key_of(START, second): "g1f3"}, view=second)  # the same view after another history
    assert fresh._line(legal) is None


def test_line_move_that_is_not_legal_is_not_played():
    player = bare_player({key_of(START): "d2d5"})
    assert player._line(list(chess.Board().legal_moves)) is None
    assert player.line_move is None and "line: d2d5 is not legal here" in player.log.getvalue()


def test_line_trouble_leaves_the_move_to_the_search():
    player = bare_player({key_of(START): "nonsense"})
    assert player._line(list(chess.Board().legal_moves)) is None
    assert "problem: line:" in player.log.getvalue()


class Engine:
    def __init__(self, decision):
        self.decision = decision

    def last_decision(self):
        return self.decision


def test_player_fresher_reports_the_move_it_replaced():
    view = "------K-" + "-" * 48 + "?" * 8
    player = bare_player({}, view=view)
    player._prior_bonus = player._repetition_penalty = 0.0
    player.engine = Engine({"material": 500, "top": [row("g1h1", 0.5, r=1), row("g1f1", 0.48)]})
    assert player._fresher("g1h1") == "g1f1" and player.repeat == "g1h1"


def test_player_fresher_keeps_a_capture_in_view():
    view = "------Kr" + "-" * 48 + "?" * 8
    player = bare_player({}, view=view)
    player._prior_bonus = player._repetition_penalty = 0.0
    player.engine = Engine({"material": 500, "top": [row("g1h1", 0.5, r=1), row("g1f1", 0.48)]})
    assert player._fresher("g1h1") == "g1h1" and player.repeat is None


def test_player_fresher_survives_a_broken_table():
    player = bare_player({})
    player.engine = Engine({"material": 500})
    assert player._fresher("g1h1") == "g1h1"
    assert "problem: repetition:" in player.log.getvalue()


def test_the_package_table_opens_with_the_queens_pawn():
    from pathlib import Path
    table = load_lines(Path(search_bot.__file__).resolve().parents[2] / search_bot.LINES_FILE)
    if not table:
        pytest.skip("no lines.json beside this copy")
    assert table[key_of(START)] == "d2d4"

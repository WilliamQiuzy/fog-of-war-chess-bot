"""Values that stay alive when the game is decided -- the standing, the centred squashing, caution only when
ahead -- and a move's worth as a look at what is hidden.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_standing.py
"""
from __future__ import annotations

import pytest

from sprint.tests.test_search_material import COVERED, LONG, QUIET, _engine, _table

# A queen, two rooks and three pawns against a knight; the knight covers a2.
AHEAD = "6k1/8/8/8/1n6/8/5PPP/R2Q1RK1 w - - 0 1"
BEHIND = "r3qrk1/5ppp/8/8/8/1N6/8/6K1 w - - 0 1"  # a knight against all that; a5 is covered by the rook


def gap(fen: str, safe: str, losing: str, **options: float) -> tuple[float, dict]:
    """How much better the search values the safe move than the one that gives a piece away."""
    with _engine((fen,), max_depth=2, **options) as engine:
        _, stats = engine.choose(100.0, LONG)
        table = _table(engine)
    return table[safe]["v"] - table[losing]["v"], stats


def test_the_standing_is_the_evaluation_before_the_move() -> None:
    _, ahead = gap(AHEAD, "g1h1", "a1a2")
    _, behind = gap(BEHIND, "g1h1", "b3a5")
    _, level = gap("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "g1f3", "e2e4")
    assert ahead["standing"] > 1500 and behind["standing"] < -1500 and abs(level["standing"]) < 100


def test_a_rook_given_away_while_winning_hardly_shows_until_the_values_are_centred() -> None:
    flat, _ = gap(AHEAD, "g1h1", "a1a2")
    centred, _ = gap(AHEAD, "g1h1", "a1a2", value_center=1.0)
    half, _ = gap(AHEAD, "g1h1", "a1a2", value_center=0.5)
    assert 0.0 < flat < 0.05      # tanh is flat up there: a rook for a few hundredths
    assert centred > 0.4          # what a rook is worth at level material
    assert flat < half < centred


def test_near_level_the_centring_can_be_left_out() -> None:
    def table(fen: str, **options: float) -> tuple[dict[str, dict], dict]:
        with _engine((fen,), max_depth=2, **options) as engine:
            _, stats = engine.choose(100.0, LONG)
            return _table(engine), stats

    plain, stats = table(QUIET)  # a knight up: a standing of a few hundred
    inside, _ = table(QUIET, value_center=1.0, value_center_from=stats["standing"] + 50.0)
    assert all(inside[move]["v"] == pytest.approx(entry["v"], abs=1e-9) for move, entry in plain.items())
    outside, _ = table(QUIET, value_center=1.0, value_center_from=stats["standing"] - 50.0)  # centred on the 50 beyond
    assert any(abs(outside[move]["v"] - entry["v"]) > 0.01 for move, entry in plain.items())
    flat, _ = gap(AHEAD, "g1h1", "a1a2")
    zoned, _ = gap(AHEAD, "g1h1", "a1a2", value_center=1.0, value_center_from=300.0)
    whole, _ = gap(AHEAD, "g1h1", "a1a2", value_center=1.0)
    assert flat < 0.05 and zoned > 0.4 and whole > 0.4  # far ahead a rook counts either way


def test_a_piece_thrown_after_the_rest_while_losing_shows_too() -> None:
    flat, _ = gap(BEHIND, "g1h1", "b3a5")
    centred, _ = gap(BEHIND, "g1h1", "b3a5", value_center=1.0)
    assert 0.0 <= flat < 0.05 and centred > 0.2


def test_at_level_material_centring_changes_no_choice() -> None:
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    with _engine((start,), max_depth=2) as engine:
        move, _ = engine.choose(100.0, LONG)
        plain = _table(engine)
    with _engine((start,), max_depth=2, value_center=1.0) as engine:
        centred_move, _ = engine.choose(100.0, LONG)
        centred = _table(engine)
    assert centred_move == move
    order = sorted(plain, key=lambda m: -plain[m]["v"])
    assert order == sorted(centred, key=lambda m: (-centred[m]["v"], order.index(m)))


def test_caution_can_wait_until_the_game_is_won() -> None:
    def table(**options: float) -> tuple[dict[str, dict], dict]:
        with _engine((QUIET, COVERED), weights=[3.0, 1.0], max_depth=2, **options) as engine:
            _, stats = engine.choose(100.0, LONG)
            return _table(engine), stats

    plain, stats = table()
    wary, _ = table(hang_possible=0.2)
    assert wary["c3d5"]["q"] == pytest.approx(plain["c3d5"]["q"] - 0.2 * 0.5, abs=1e-6)
    standing = stats["standing"]  # a knight up
    assert 100 < standing < 600
    late, _ = table(hang_possible=0.2, hang_from=standing + 100.0)   # not far enough ahead: no caution
    assert late["c3d5"]["q"] == pytest.approx(plain["c3d5"]["q"], abs=1e-6)
    early, _ = table(hang_possible=0.2, hang_from=standing - 100.0)  # far enough
    assert early["c3d5"]["q"] == pytest.approx(wary["c3d5"]["q"], abs=1e-6)
    assert stats["material"] == 320  # a knight, whatever the position is worth
    by_men, _ = table(hang_possible=0.2, hang_from_material=300.0)
    assert by_men["c3d5"]["q"] == pytest.approx(wary["c3d5"]["q"], abs=1e-6)
    not_yet, _ = table(hang_possible=0.2, hang_from_material=400.0)
    assert not_yet["c3d5"]["q"] == pytest.approx(plain["c3d5"]["q"], abs=1e-6)
    both_needed, _ = table(hang_possible=0.2, hang_from_material=300.0, hang_from=standing + 100.0)
    assert both_needed["c3d5"]["q"] == pytest.approx(plain["c3d5"]["q"], abs=1e-6)


# A knight I cannot see stands on b8 or on b6.  From b1 the rook would see which; from a5 it would not.
KNIGHT_FAR = "1n5k/8/8/8/8/8/8/R3K3 w - - 0 1"
KNIGHT_NEAR = "7k/8/1n6/8/8/8/8/R3K3 w - - 0 1"


def test_a_move_that_would_tell_the_particles_apart_is_worth_something() -> None:
    def table(**options: float) -> dict[str, dict]:
        with _engine((KNIGHT_FAR, KNIGHT_NEAR), weights=[1.0, 1.0], **options) as engine:
            engine.choose(100.0, LONG)
            return _table(engine)

    plain = table()
    assert all(entry["i"] == 0.0 for entry in plain.values())  # not looked at unless asked for
    curious = table(scout=0.5)
    assert curious["a1b1"]["i"] == pytest.approx(0.693, abs=0.001)   # two views, even odds: ln 2
    assert curious["a1a5"]["i"] == 0.0 and curious["e1e2"]["i"] == 0.0
    assert curious["a1a6"]["i"] == pytest.approx(0.693, abs=0.001)   # the sixth rank shows it as well
    assert curious["a1b1"]["q"] == pytest.approx(plain["a1b1"]["q"] + 0.5 * 0.693, abs=0.002)
    assert curious["a1a5"]["q"] == pytest.approx(plain["a1a5"]["q"], abs=1e-6)
    uneven = None
    with _engine((KNIGHT_FAR, KNIGHT_NEAR), weights=[3.0, 1.0], scout=0.5) as engine:
        engine.choose(100.0, LONG)
        uneven = _table(engine)
    assert 0.0 < uneven["a1b1"]["i"] < 0.693  # less to learn when one of the two is likely anyway

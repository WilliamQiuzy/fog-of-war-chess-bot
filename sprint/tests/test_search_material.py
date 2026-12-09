"""Material at risk: what captures can win, the training labels, and the rule that uses a network's estimate.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_material.py
"""
from __future__ import annotations

import chess
import pytest

from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine, SearchError
from sprint.starter_rules import FowBoard, fow_moves
from sprint.tests.test_search_features import random_game

LONG = 60.0


@pytest.mark.parametrize("fen, gain", [
    (chess.STARTING_FEN, 0),
    ("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 950),      # a queen nothing guards
    ("4k3/8/2p5/3q4/8/8/8/3RK3 w - - 0 1", 450),    # guarded by a pawn: queen for rook
    ("4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1", 0),      # a guarded pawn is not worth a rook
    ("4k3/8/2p5/3p4/4P3/8/8/3RK3 w - - 0 1", 100),  # but a pawn can take it: pawn for pawn, then the rook retakes
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", 850),        # a promotion counts
    ("3k4/8/8/8/8/8/8/3RK3 w - - 0 1", 0),          # kings are not taken here
    ("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1", 0),         # though a king retakes like any other piece
    ("3q4/8/8/8/8/8/8/3QK2k w - - 0 1", 950),
])
def test_capture_gain(fen: str, gain: int) -> None:
    assert pywrap.capture_gain(fen) == gain


def test_capture_gain_is_capped_and_refuses_a_bad_fen() -> None:
    assert pywrap.capture_gain("4k3/8/8/2q1q3/3P4/8/8/4K3 w - - 0 1") == 850  # the other queen takes the pawn back
    assert pywrap.capture_gain("1q2k3/P7/8/8/8/8/8/4K3 w - - 0 1") == 1000  # queen and promotion: more than the cap
    with pytest.raises(SearchError):
        pywrap.capture_gain("not a fen")


@pytest.mark.parametrize("seed", range(3))
def test_labels_of_a_game_are_the_capture_gain_after_every_available_move(seed: int) -> None:
    moves = random_game(400 + seed, plies=40)
    rows = pywrap.game_move_losses(moves)
    assert len(rows) == len(moves)
    board = FowBoard()
    for row, uci in zip(rows, moves):
        expected = {}
        for move in fow_moves(board):
            after = board.copy(stack=False)
            after.push(move)
            expected[(move.from_square, move.to_square, move.promotion or 0)] = pywrap.capture_gain(after.fen())
        assert row == expected, board.fen()
        board.push(chess.Move.from_uci(uci))
    with pytest.raises(SearchError):
        pywrap.game_move_losses(["e2e4", "e2e4"])


# The knight can go to d5 among other squares.  In the second position a bishop White cannot see covers d5.
QUIET = "4k3/8/8/8/8/2N5/8/4K3 w - - 0 1"
COVERED = "4k1b1/8/8/8/8/2N5/8/4K3 w - - 0 1"


def _engine(fens, weights=None, **options: float) -> SearchEngine:
    engine = SearchEngine(True, seed=1, max_particles=1000)
    engine.reset(list(fens), weights)
    engine.set_option("max_depth", 1)
    engine.set_option("prior_bonus", 0.0)
    for name, value in options.items():
        engine.set_option(name, value)
    return engine


def _table(engine: SearchEngine) -> dict[str, dict]:
    return {entry["m"]: entry for entry in engine.last_decision()["top"]}


def test_particles_estimate_what_the_reply_wins() -> None:
    with _engine((QUIET, COVERED), weights=[3.0, 1.0], hang_strength=1.0) as engine:
        engine.set_root_hang({"c3d5": 0.0})
        engine.choose(100.0, LONG)
        entry = _table(engine)["c3d5"]
        assert entry["gp"] == pytest.approx(0.25 * 0.32) and entry["g"] == 0.0
    with _engine((QUIET, COVERED), weights=[3.0, 1.0]) as engine:  # not computed unless it is used
        engine.set_root_hang({"c3d5": 0.0})
        engine.choose(100.0, LONG)
        assert _table(engine)["c3d5"]["gp"] == 0.0


def test_the_material_at_risk_counts_against_a_move_at_the_asked_weight() -> None:
    # A quarter of the belief has the bishop: Nd5 puts 0.25 * 0.32 of a thousand centipawns at risk.
    with _engine((QUIET, COVERED), weights=[3.0, 1.0], max_depth=2) as engine:
        engine.choose(100.0, LONG)
        plain = _table(engine)
    with _engine((QUIET, COVERED), weights=[3.0, 1.0], max_depth=2, hang_aversion=0.5) as engine:
        assert engine.get_option("hang_aversion") == 0.5
        engine.choose(100.0, LONG)
        averse = _table(engine)
    entry = averse["c3d5"]
    assert plain["c3d5"]["gp"] == 0.0 and entry["gp"] == pytest.approx(0.25 * 0.32)   # worked out only when used
    assert entry["v"] == pytest.approx(plain["c3d5"]["v"])                              # the value stays the search's
    assert entry["q"] == pytest.approx(plain["c3d5"]["q"] - 0.5 * 0.25 * 0.32, abs=1e-6)
    safe = [move for move, other in averse.items() if other["gp"] == 0.0]
    assert safe and all(averse[move]["q"] == pytest.approx(plain[move]["q"]) for move in safe)


def test_enough_aversion_to_material_at_risk_takes_the_choice_to_a_move_that_risks_none() -> None:
    # Depth 1 does not see the bishop's reply at all: Nd5 is as good as any knight move.
    with _engine((QUIET, COVERED), weights=[1.0, 1.0], hang_aversion=20.0) as engine:
        uci, _ = engine.choose(100.0, LONG)
        table = _table(engine)
        assert table["c3d5"]["gp"] == pytest.approx(0.16) and table[uci]["gp"] == 0.0


# The same with a queen: on c4 (or b3) the bishop White cannot see takes it.
QUEEN_QUIET = "4k3/8/8/8/8/2Q5/8/4K3 w - - 0 1"
QUEEN_COVERED = "4k1b1/8/8/8/8/2Q5/8/4K3 w - - 0 1"


def test_what_the_belief_holds_possible_counts_whatever_it_holds_likely() -> None:
    # One particle in two has the bishop, with a quarter of the weight: a piece's worth is at stake in half of them.
    with _engine((QUIET, COVERED), weights=[3.0, 1.0], max_depth=2) as engine:
        engine.choose(100.0, LONG)
        plain = _table(engine)
    with _engine((QUIET, COVERED), weights=[3.0, 1.0], max_depth=2, hang_possible=0.2) as engine:
        assert engine.get_option("hang_possible") == 0.2
        engine.choose(100.0, LONG)
        wary = _table(engine)
    entry = wary["c3d5"]
    assert plain["c3d5"]["ga"] == 0.0 and entry["ga"] == pytest.approx(0.5) and entry["gf"] == pytest.approx(0.5 * 0.32)
    assert entry["gp"] == pytest.approx(0.25 * 0.32)                          # the weighted estimate is still the belief's
    assert entry["q"] == pytest.approx(plain["c3d5"]["q"] - 0.2 * 0.5, abs=1e-6)
    safe = [move for move, other in wary.items() if other["ga"] == 0.0]
    assert safe and all(wary[move]["q"] == pytest.approx(plain[move]["q"]) for move in safe)


def test_the_queen_can_be_held_to_a_stricter_standard_than_the_other_pieces() -> None:
    def table(fens, **options: float) -> dict[str, dict]:
        with _engine(fens, weights=[3.0, 1.0], max_depth=2, **options) as engine:
            engine.choose(100.0, LONG)
            return _table(engine)

    plain, strict = table((QUEEN_QUIET, QUEEN_COVERED)), table((QUEEN_QUIET, QUEEN_COVERED), hang_possible=0.1, hang_possible_queen=1.0)
    assert strict["c3c4"]["ga"] == pytest.approx(0.5)
    assert strict["c3c4"]["q"] == pytest.approx(plain["c3c4"]["q"] - 1.0 * 0.5, abs=1e-6)       # the queen's own weight
    assert strict["e1d1"]["q"] == pytest.approx(plain["e1d1"]["q"] - 0.1 * strict["e1d1"]["ga"], abs=1e-6)
    knight, lenient = table((QUIET, COVERED)), table((QUIET, COVERED), hang_possible=0.1, hang_possible_queen=1.0)
    assert lenient["c3d5"]["q"] == pytest.approx(knight["c3d5"]["q"] - 0.1 * 0.5, abs=1e-6)     # a knight: the general weight
    only_queen = table((QUIET, COVERED), hang_possible_queen=1.0)
    assert only_queen["c3d5"]["q"] == pytest.approx(knight["c3d5"]["q"], abs=1e-6)              # no general weight: untouched


def test_a_move_the_network_calls_costly_gives_way_to_one_it_does_not() -> None:
    with _engine((QUIET,), hang_strength=1.0) as engine:
        favourite, _ = engine.choose(100.0, LONG)
        legal = [entry["m"] for entry in engine.last_decision()["top"]]
        assert len(legal) > 1 and all(entry["g"] == -1.0 for entry in _table(engine).values())
        engine.set_root_hang({favourite: 0.32})  # the particles see no danger: all of it counts
        second, _ = engine.choose(100.0, LONG)
        assert second != favourite
        assert _table(engine)[favourite]["g"] == pytest.approx(0.32)
        engine.record_move(second)  # the estimate was for that choice only


def test_what_the_particles_already_see_is_not_counted_twice() -> None:
    # Every particle has the bishop: the search already knows Nd5 costs the knight, so an outside
    # estimate that says the same changes nothing, with or without it.
    with _engine((COVERED,), hang_strength=1.0, max_depth=2) as engine:
        plain, _ = engine.choose(100.0, LONG)
        values = {move: entry["v"] for move, entry in _table(engine).items()}
        assert plain != "c3d5"
        engine.set_root_hang({"c3d5": 0.32})
        again, _ = engine.choose(100.0, LONG)
        entry = _table(engine)["c3d5"]
        assert again == plain and entry["gp"] == pytest.approx(0.32) and entry["v"] == pytest.approx(values["c3d5"])


def test_rule_one_also_credits_a_move_the_network_thinks_safer_than_the_particles_do() -> None:
    # Half the belief has the bishop.  Told that Nd5 costs nothing, rule 0 changes nothing;
    # rule 1 gives the move back what the particles took off, and it is chosen again.
    fens, weights = (QUIET, COVERED), [1.0, 1.0]
    with _engine(fens, weights=weights, max_depth=2) as engine:
        engine.choose(100.0, LONG)
        plain = {move: entry["v"] for move, entry in _table(engine).items()}
    rival = max((move for move in plain if move != "c3d5"), key=lambda move: plain[move])
    assert plain["c3d5"] < plain[rival]
    for rule, expected in ((0, rival), (1, "c3d5")):
        with _engine(fens, weights=weights, max_depth=2, hang_strength=1.0, hang_rule=rule) as engine:
            engine.set_root_hang({"c3d5": 0.0, rival: 0.0})
            uci, _ = engine.choose(100.0, LONG)
            assert _table(engine)["c3d5"]["gp"] == pytest.approx(0.16)
            assert uci == expected, (rule, uci)


@pytest.mark.parametrize("hang", [{"c3d5": 1.5}, {"c3d5": float("nan")}, {"zz": 0.1}])
def test_malformed_outside_hang_is_refused(hang: dict) -> None:
    with _engine((QUIET,)) as engine:
        with pytest.raises(SearchError):
            engine.set_root_hang(hang)

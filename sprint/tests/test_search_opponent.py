"""The opponent model of the belief: which of their hidden moves it finds likely.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_opponent.py

``prior_eval_strength`` s makes a move exp(s * d / 100) times likelier than one that leaves the mover
d centipawns worse off by the tuned evaluation (on top of the capture and check factors).
"""
from __future__ import annotations

import math

import chess
import pytest

from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine
from sprint.starter_rules import FowBoard, observation

PIECE_CP = (100, 300, 300, 500, 900, 0)  # pawn..king
UNIT = 16
BONUS_CP = 50  # for a pawn on the fourth rank of its e-file, seen from its own side


def weights() -> list[int]:
    """Material only, plus BONUS_CP for a pawn on e4 (White) / e5 (Black)."""
    flat = []
    for _end in range(2):
        for piece, value in enumerate(PIECE_CP):
            flat += [UNIT * (value + (BONUS_CP if piece == 0 and square == chess.E4 else 0)) for square in range(64)]
    return flat + [0] * (pywrap.eval_weight_count() - len(flat))


def after_one_hidden_reply(strength: float, with_weights: bool = True) -> tuple[float, float]:
    """Belief weights of ...e5 and ...a6 after 1.a3 and a black move White does not see."""
    engine = SearchEngine(chess.WHITE, seed=1, max_particles=1000)
    engine.set_option("prior_capture_weight", 1.0)
    engine.set_option("prior_check_weight", 1.0)
    engine.set_option("prior_floor", 0.0)
    if with_weights:
        engine.set_eval_weights(weights())
    engine.set_option("prior_eval_strength", strength)
    assert engine.get_option("prior_eval_strength") == strength
    board = FowBoard()
    engine.observe(observation(board, chess.WHITE))
    engine.record_move("a2a3")
    board.push_uci("a2a3")
    engine.observe(observation(board, chess.WHITE))
    board.push_uci("g8f6")
    engine.observe(observation(board, chess.WHITE))
    assert engine.particle_count() == 20

    def weight(reply: str) -> float:
        line = FowBoard()
        line.push_uci("a2a3")
        line.push_uci(reply)
        return engine.weight_of(line.fen())

    return weight("e7e5"), weight("a7a6")


def test_without_strength_every_hidden_reply_is_as_likely() -> None:
    good, plain = after_one_hidden_reply(0.0)
    assert good == pytest.approx(plain) and good > 0


def test_a_reply_that_improves_their_position_is_likelier_by_the_stated_factor() -> None:
    good, plain = after_one_hidden_reply(2.0)
    assert good / plain == pytest.approx(math.exp(2.0 * BONUS_CP / 100), rel=0.02)
    mild_good, mild_plain = after_one_hidden_reply(0.5)
    assert 1.0 < mild_good / mild_plain < good / plain


def test_without_the_tuned_evaluation_the_strength_changes_nothing() -> None:
    good, plain = after_one_hidden_reply(2.0, with_weights=False)
    assert good == pytest.approx(plain)


def test_two_threads_work_out_the_same_belief_as_one() -> None:
    """The opponent model evaluates every move of every particle; on a large belief two threads share that."""
    def belief(threads: int) -> list[tuple[str, float]]:
        engine = SearchEngine(chess.WHITE, seed=1, max_particles=20000)
        engine.set_eval_weights(weights())
        engine.set_option("prior_eval_strength", 1.0)
        engine.set_option("prior_threads", threads)
        assert engine.get_option("prior_threads") == threads
        board = FowBoard()
        engine.observe(observation(board, chess.WHITE))
        for own, reply in (("a2a3", "g8f6"), ("h2h3", "e7e5"), ("a3a4", "d7d5"), ("h3h4", "b8c6")):
            engine.record_move(own)
            board.push_uci(own)
            engine.observe(observation(board, chess.WHITE))
            board.push_uci(reply)
            engine.observe(observation(board, chess.WHITE))
        return engine.particles()

    one, two = belief(1), belief(2)
    assert len(one) > 4096  # large enough for the second thread to be used
    assert one == two


def test_castling_can_be_made_likelier_than_other_quiet_moves() -> None:
    # Strong teams castle when they can far more often than the evaluation, which pays for the right
    # to castle, expects of them (about twenty times, among the moves the other side does not see).
    start = "4k2r/8/8/8/8/8/8/4K3 w k - 0 1"

    def ratio(castle_weight: float | None) -> float:
        engine = SearchEngine(chess.WHITE, seed=1, max_particles=1000)
        engine.reset([start])
        for name, value in (("prior_capture_weight", 1.0), ("prior_check_weight", 1.0), ("prior_floor", 0.0)):
            engine.set_option(name, value)
        if castle_weight is not None:
            engine.set_option("prior_castle_weight", castle_weight)
            assert engine.get_option("prior_castle_weight") == (castle_weight if castle_weight > 0 else 1.0)
        board = FowBoard(start)
        engine.record_move("e1d1")
        board.push_uci("e1d1")
        engine.observe(observation(board, chess.WHITE))
        board.push_uci("e8g8")
        engine.observe(observation(board, chess.WHITE))
        castled = engine.weight_of(board.fen())
        other = FowBoard(start)
        other.push_uci("e1d1")
        other.push_uci("h8g8")
        return castled / engine.weight_of(other.fen())

    assert ratio(None) == pytest.approx(1.0)
    assert ratio(20.0) == pytest.approx(20.0, rel=1e-3)
    assert ratio(-3.0) == pytest.approx(1.0)  # nonsense is ignored

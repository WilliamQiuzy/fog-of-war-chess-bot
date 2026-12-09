"""The punishing opponent: takes what hangs, does not walk in, and otherwise follows the policy it is given."""
from __future__ import annotations

import chess
import numpy as np
import pytest

from sprint.rl.punisher import Punisher, capture_gain, choose, walk_in_loss
from sprint.starter_rules import FowBoard, fow_moves

SHARP = Punisher(uptake=1.0, sight=1.0, temperature=1.0)
BLIND = Punisher(uptake=0.0, sight=0.0, temperature=1.0)


def _uniform(moves: list[chess.Move]) -> np.ndarray:
    return np.full(len(moves), 1.0 / len(moves))


def test_capture_gain_counts_the_piece_given_back() -> None:
    # White's rook can take a pawn guarded by a pawn (1 - 5) or a loose knight (3).
    board = FowBoard("4k3/8/2p5/3p3n/8/8/8/3RK2R w - - 0 1")
    assert capture_gain(board, chess.Move.from_uci("d1d5")) == pytest.approx(-4.0)
    assert capture_gain(board, chess.Move.from_uci("h1h5")) == pytest.approx(3.0)
    assert board.fen() == FowBoard("4k3/8/2p5/3p3n/8/8/8/3RK2R w - - 0 1").fen()  # the board is left as it was


def test_capture_gain_knows_en_passant_and_promotion() -> None:
    passing = FowBoard("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert capture_gain(passing, chess.Move.from_uci("e5d6")) == pytest.approx(1.0)
    promoting = FowBoard("3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    assert capture_gain(promoting, chess.Move.from_uci("e7d8q")) == pytest.approx(5.0 + 8.0)


def test_walk_in_loss_sees_the_unguarded_piece_the_cheap_attacker_and_the_king() -> None:
    board = FowBoard("4k3/8/2p5/8/8/8/3P4/3QK3 w - - 0 1")
    assert walk_in_loss(board, chess.Move.from_uci("d1a4")) == 0.0  # nothing attacks a4
    assert walk_in_loss(board, chess.Move.from_uci("d1g4")) == 0.0
    guarded = FowBoard("4k3/8/2p5/8/8/2P5/8/3QK3 w - - 0 1")
    assert walk_in_loss(guarded, chess.Move.from_uci("d1d5")) == pytest.approx(9.0)  # pawn takes an unguarded queen
    backed = FowBoard("4k3/8/2p5/8/2P5/8/8/3QK3 w - - 0 1")
    assert walk_in_loss(backed, chess.Move.from_uci("d1d5")) == pytest.approx(8.0)  # guarded: queen for pawn
    exposed = FowBoard("4k3/8/8/8/8/8/4r3/3K4 w - - 0 1")
    assert walk_in_loss(exposed, chess.Move.from_uci("d1e1")) == pytest.approx(100.0)  # the king steps into the rook


def test_a_sharp_punisher_takes_the_loose_piece_and_a_blind_one_may_not() -> None:
    board = FowBoard("4k3/8/2p5/3p3n/8/8/8/3RK2R w - - 0 1")
    moves = fow_moves(board)
    take = moves.index(chess.Move.from_uci("h1h5"))
    rng = np.random.default_rng(0)
    assert all(choose(board, moves, _uniform(moves), SHARP, rng) == take for _ in range(20))
    picks = {choose(board, moves, _uniform(moves), BLIND, rng) for _ in range(200)}
    assert len(picks) > 5  # without uptake it is the policy's own spread


def test_a_sharp_punisher_refuses_walk_ins_the_policy_asks_for() -> None:
    board = FowBoard("4k3/8/2p5/8/8/2P5/8/3QK3 w - - 0 1")
    moves = fow_moves(board)
    blunder = moves.index(chess.Move.from_uci("d1d5"))
    eager = np.full(len(moves), 0.01)
    eager[blunder] = 1.0  # the policy loves the losing move
    rng = np.random.default_rng(1)
    assert all(choose(board, moves, eager, SHARP, rng) != blunder for _ in range(50))
    assert sum(choose(board, moves, eager, BLIND, rng) == blunder for _ in range(50)) > 30


def test_with_nothing_but_losing_moves_it_plays_the_least_bad() -> None:
    # Both queen moves land on a square a pawn attacks: d5 unguarded (the queen), d4 guarded (queen for pawn).
    board = FowBoard("6k1/8/2p5/4p3/8/2P5/8/3Q2K1 w - - 0 1")
    moves = [chess.Move.from_uci("d1d5"), chess.Move.from_uci("d1d4")]
    assert [walk_in_loss(board, move) for move in moves] == [9.0, 8.0]
    rng = np.random.default_rng(2)
    weights = np.asarray([0.5, 0.5])
    no_uptake = Punisher(uptake=0.0, sight=1.0, temperature=1.0)
    assert all(moves[choose(board, moves, weights, no_uptake, rng)].uci() == "d1d4" for _ in range(20))

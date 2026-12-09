"""The training game loop must be the referee's game, seen through the live bot's encoder."""
from __future__ import annotations

import random
from collections import Counter

import chess
import numpy as np
import pytest

from sprint.bot.encoder import LiveEncoder
from sprint.data import features as F
from sprint.rl.game import CLOCK_BASE, CLOCK_GAIN, EXTRAS, FogGame, board_string, full_board_extras
from sprint.starter_rules import FowBoard, fow_moves, make_frame, observation, outcome, position_key


def _random_game(seed: int, max_plies: int = 1000) -> tuple[FogGame, list[chess.Move]]:
    rng = random.Random(seed)
    game, played = FogGame(max_plies), []
    while game.result is None:
        move = rng.choice(game.decision().moves)
        played.append(move)
        game.play(move)
    return game, played


@pytest.mark.parametrize("seed", range(6))
def test_a_random_game_ends_as_the_referee_says_and_shows_what_the_live_encoder_would(seed: int) -> None:
    rng = random.Random(seed)
    game = FogGame()
    board, repetitions = FowBoard(), Counter({position_key(FowBoard()): 1})
    encoders = {side: LiveEncoder(side) for side in (chess.WHITE, chess.BLACK)}
    own_moves = {chess.WHITE: 0, chess.BLACK: 0}
    while outcome(board, repetitions) is None:
        for side, encoder in encoders.items():
            encoder.observe(observation(board, side))
        decision = game.decision()
        mover = board.turn
        assert decision.side == mover
        assert sorted(decision.moves, key=str) == sorted(fow_moves(board), key=str)
        # The bot works out its moves from what it is shown: the same set, so one action space in training and play.
        assert sorted(decision.moves, key=str) == sorted(encoders[mover].legal_moves(), key=str)
        live = encoders[mover].inputs(CLOCK_BASE + CLOCK_GAIN * own_moves[mover])
        assert set(decision.inputs) == set(live)
        for name, values in live.items():
            assert np.array_equal(decision.inputs[name], values[0]), name
        assert np.array_equal(decision.board, F.encode_board(make_frame(board, (0.0, 0.0))["board"], mover))
        move = rng.choice(decision.moves)
        encoders[mover].record_move(move)
        board.push(move)
        repetitions[position_key(board)] += 1
        own_moves[mover] += 1
        game.play(move)
    assert game.result == outcome(board, repetitions)
    assert game.plies == len(board.move_stack)


def test_scores_are_from_each_side_and_a_finished_game_takes_no_more_moves() -> None:
    game, played = _random_game(3)
    result = game.result[0]
    expected = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}[result]
    assert game.score(chess.WHITE) == expected and game.score(chess.BLACK) == -expected
    with pytest.raises(ValueError):
        game.decision()
    with pytest.raises(ValueError):
        game.play(played[0])


def test_the_move_limit_is_a_draw_and_an_unfinished_game_has_no_score() -> None:
    game = FogGame(max_plies=2)
    with pytest.raises(ValueError):
        game.score(chess.WHITE)
    game.play(chess.Move.from_uci("g1f3"))
    game.play(chess.Move.from_uci("g8f6"))
    assert game.result == ("1/2-1/2", "Move limit reached") and game.score(chess.BLACK) == 0.0


def test_full_board_extras_put_the_mover_first() -> None:
    board = FowBoard()
    for uci in ("e2e4", "e7e5", "e1e2"):  # White's king has moved: White has no castling rights left
        board.push(chess.Move.from_uci(uci))
    black = full_board_extras(board, chess.BLACK)
    white = full_board_extras(board, chess.WHITE)
    assert black.shape == (EXTRAS,) and black.dtype == np.float32
    assert black[:4].tolist() == [1.0, 1.0, 0.0, 0.0] and white[:4].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert black[4] == pytest.approx(0.01) and black[5] == pytest.approx(3 / 200)
    assert board_string(board) == make_frame(board, (0.0, 0.0))["board"]

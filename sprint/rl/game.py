"""One game for the training actors: the referee's rules, and each player's live encoder.

The loop is ``referee.run_match`` without processes or clocks: check the outcome, then the move
limit, show both players the position, let the side to move play.  Network inputs come from
``LiveEncoder``, the very code the deployed bot runs, so training and play cannot drift apart.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import chess
import numpy as np

from sprint.bot.encoder import LiveEncoder
from sprint.data import features as F
from sprint.starter_rules import FowBoard, fow_moves, observation, outcome, position_key

MAX_PLIES = 1000  # starter README: games that reach 1,000 plies end as rated draws
MOVE_LIMIT = ("1/2-1/2", "Move limit reached")
# The clock a player that answers at once is shown in a 180+2 game: what the network sees when it plays.
CLOCK_BASE = 180.0
CLOCK_GAIN = 1.95
EXTRAS = 6  # full-board scalars for the critic: four castling rights, halfmove clock, ply
_ROOKS = {chess.WHITE: (chess.BB_H1, chess.BB_A1), chess.BLACK: (chess.BB_H8, chess.BB_A8)}


@dataclass(frozen=True)
class Decision:
    """Everything known when a move is due: the mover's inputs, its moves, and the hidden truth."""

    side: chess.Color
    inputs: dict[str, np.ndarray]  # LiveEncoder.inputs() without the batch dimension
    moves: list[chess.Move]
    board: np.ndarray  # true board, F.encode_board codes from the mover's side (never a policy input)
    extras: np.ndarray  # float32[EXTRAS], see full_board_extras


def board_string(board: chess.Board) -> str:
    """The 64-character a1..h8 string the referee writes into replays."""
    cells = ["-"] * 64
    for square, piece in board.piece_map().items():
        cells[square] = piece.symbol()
    return "".join(cells)


def full_board_extras(board: chess.Board, side: chess.Color) -> np.ndarray:
    """Own and enemy castling rights (king side, queen side), halfmove clock / 100 and ply / 200."""
    rights = board.clean_castling_rights()
    flags = [float(bool(rights & mask)) for colour in (side, not side) for mask in _ROOKS[colour]]
    return np.asarray([*flags, board.halfmove_clock / 100.0, len(board.move_stack) / 200.0], dtype=np.float32)


class FogGame:
    """A game in progress.  ``result`` is None until it is over, then the referee's (result, reason)."""

    def __init__(self, max_plies: int = MAX_PLIES) -> None:
        self.board = FowBoard()
        self.result: tuple[str, str] | None = None
        self._max_plies = max_plies
        self._repetitions: Counter = Counter({position_key(self.board): 1})
        self._encoders = {side: LiveEncoder(side) for side in (chess.WHITE, chess.BLACK)}
        self._own_moves = {chess.WHITE: 0, chess.BLACK: 0}
        self._advance()

    @property
    def plies(self) -> int:
        return len(self.board.move_stack)

    def _advance(self) -> None:
        terminal = outcome(self.board, self._repetitions)
        if terminal is None and self.plies >= self._max_plies:
            terminal = MOVE_LIMIT
        if terminal is not None:
            self.result = terminal
            return
        for side, encoder in self._encoders.items():
            encoder.observe(observation(self.board, side))

    def decision(self) -> Decision:
        if self.result is not None:
            raise ValueError("the game is over")
        side = self.board.turn
        clock = CLOCK_BASE + CLOCK_GAIN * self._own_moves[side]
        inputs = {name: values[0] for name, values in self._encoders[side].inputs(clock).items()}
        return Decision(side, inputs, fow_moves(self.board), F.encode_board(board_string(self.board), side),
                        full_board_extras(self.board, side))

    def play(self, move: chess.Move) -> None:
        """Make the side to move's move (one of ``decision().moves``) and show both players the result."""
        if self.result is not None:
            raise ValueError("the game is over")
        side = self.board.turn
        self._encoders[side].record_move(move)
        self.board.push(move)
        self._repetitions[position_key(self.board)] += 1
        self._own_moves[side] += 1
        self._advance()

    def score(self, side: chess.Color) -> float:
        """+1 if ``side`` won, -1 if it lost, 0 for a draw."""
        if self.result is None:
            raise ValueError("the game is not over")
        result = self.result[0]
        if result == "1/2-1/2":
            return 0.0
        return 1.0 if (result == "1-0") == (side == chess.WHITE) else -1.0

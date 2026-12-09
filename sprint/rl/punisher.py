"""A training opponent that punishes: the imitation policy, corrected by a look at the true board.

Strong ladder teams take what is left hanging about two times in three and rarely step onto a
square a hidden piece covers; the imitation policy sampled move by move does neither reliably.
This opponent takes a winning capture with probability ``uptake`` and, with probability ``sight``
per candidate, refuses a sampled move that would lose material or the king at once.  It sees the
whole board, which no real opponent does: it is a training partner, never a judge.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

VALUES = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0, chess.QUEEN: 9.0,
          chess.KING: 100.0}
WINNING_CAPTURE = 1.5  # a capture must net more than this to be taken on sight
WALK_IN = 2.0  # a move that stands to lose this much at once is a walk-in
CANDIDATES = 4  # sampled moves looked at before settling for the least bad


@dataclass(frozen=True)
class Punisher:
    """How sharp this opponent is in one game."""

    uptake: float  # chance of playing the best winning capture when there is one
    sight: float  # chance, per sampled move, of seeing that it walks into a loss
    temperature: float  # of the imitation policy it otherwise samples


def capture_gain(board: chess.Board, move: chess.Move) -> float:
    """Material a capture nets if the other side then takes back (one exchange on the true board)."""
    victim = board.piece_type_at(move.to_square)
    gain = VALUES[victim] if victim is not None else (VALUES[chess.PAWN] if board.is_en_passant(move) else 0.0)
    mover = board.piece_type_at(move.from_square)
    if move.promotion is not None:
        gain += VALUES[move.promotion] - VALUES[chess.PAWN]
        mover = move.promotion
    side = board.turn
    board.push(move)
    try:
        exposed = board.is_attacked_by(not side, move.to_square)
    finally:
        board.pop()
    return gain - (VALUES[mover] if exposed else 0.0)


def walk_in_loss(board: chess.Board, move: chess.Move) -> float:
    """What the move stands to lose at once: the king if it is left attacked, else the moved piece.

    The piece counts in full when it lands attacked and unguarded, and by its surplus over the
    cheapest attacker when guarded.
    """
    side = board.turn
    piece = move.promotion or board.piece_type_at(move.from_square)
    board.push(move)
    try:
        king = board.king(side)
        if king is None or board.is_attacked_by(not side, king):
            return VALUES[chess.KING]
        attackers = board.attackers(not side, move.to_square)
        if not attackers:
            return 0.0
        if not board.is_attacked_by(side, move.to_square):
            return VALUES[piece]
        cheapest = min(VALUES[board.piece_type_at(square)] for square in attackers)
        return max(0.0, VALUES[piece] - cheapest)
    finally:
        board.pop()


def choose(board: chess.Board, moves: list[chess.Move], probabilities: np.ndarray, style: Punisher,
           rng: np.random.Generator) -> int:
    """Index of this opponent's move among ``moves``; ``probabilities`` is the imitation policy over them."""
    if rng.random() < style.uptake:
        best, best_gain = -1, WINNING_CAPTURE
        for index, move in enumerate(moves):
            if board.is_capture(move):
                gain = capture_gain(board, move)
                if gain > best_gain and walk_in_loss(board, move) < VALUES[chess.KING]:
                    best, best_gain = index, gain
        if best >= 0:
            return best
    weights = np.asarray(probabilities, dtype=np.float64)
    weights = weights / weights.sum()
    wanted = min(CANDIDATES, int((weights > 0).sum()))
    sampled = rng.choice(len(moves), size=wanted, replace=False, p=weights)
    least, least_loss = int(sampled[0]), float("inf")
    for index in sampled.tolist():
        if rng.random() >= style.sight:
            return index
        loss = walk_in_loss(board, moves[index])
        if loss < WALK_IN:
            return index
        if loss < least_loss:
            least, least_loss = index, loss
    return least

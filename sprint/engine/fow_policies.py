"""Seeded move-selection policies that drive the referee into rarely visited rules.

Uniformly random Fog-of-War games end at the first hung king (about 34 plies)
and almost never castle, capture en passant, promote or repeat a position.  Each
policy here biases a random game toward one of those features; the games are
then replayed through the C++ engine and compared with the referee ply by ply.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from fow_oracle import Frame, ReferenceGame, chess, referee

CORNERS = frozenset({chess.A1, chess.H1, chess.A8, chess.H8})
PROMOTION_NAMES = {chess.QUEEN: "q", chess.ROOK: "r", chess.BISHOP: "b", chess.KNIGHT: "n"}

Weigher = Callable[["Turn", "chess.Move"], float]


@dataclass
class Turn:
    """What a weigher may look at when scoring the moves of one ply."""

    game: ReferenceGame
    probe: "chess.Board"  # scratch copy; the reference board itself is never popped
    rng: random.Random
    memo: dict  # per-game scratch (e.g. each side's previous move)

    @property
    def board(self):
        return self.game.board


@dataclass(frozen=True)
class Policy:
    name: str
    weigh: Weigher
    safe: float  # probability that a ply avoids moves which leave the own king capturable
    plies: tuple[int, ...]  # max_plies is drawn from here per game
    share: int = 2  # relative number of games
    through_terminal: bool = False  # keep playing after the referee would have stopped
    expect: tuple[str, ...] = ()  # statistics that must be non-zero over the policy's games


def _uniform(turn: Turn, move) -> float:
    return 1.0


def _castle(turn: Turn, move) -> float:
    board = turn.board
    if board.is_castling(move):
        return 5000.0
    piece = board.piece_type_at(move.from_square)
    back_rank = chess.BB_RANK_1 if board.turn else chess.BB_RANK_8
    if piece in (chess.KING, chess.ROOK):
        return 0.02 if board.clean_castling_rights() & back_rank else 1.0  # keep the rights while they last
    if chess.BB_SQUARES[move.from_square] & back_rank:
        return 30.0  # clear the back rank
    return 3.0 if piece == chess.PAWN else 1.0


def _en_passant(turn: Turn, move) -> float:
    board = turn.board
    if board.is_en_passant(move):
        return 150.0  # usually taken, sometimes declined
    if board.piece_type_at(move.from_square) != chess.PAWN:
        return 1.0
    target = move.to_square
    if abs(target - move.from_square) == 16:
        enemy_pawns = board.pawns & board.occupied_co[not board.turn]
        file = chess.square_file(target)
        beside = [target + step for step in (-1, 1) if 0 <= file + step <= 7]
        return 400.0 if any(enemy_pawns & chess.BB_SQUARES[sq] for sq in beside) else 4.0
    return 25.0 if chess.square_rank(target) == (4 if board.turn else 3) else 6.0


def _promotion(turn: Turn, move) -> float:
    board = turn.board
    if move.promotion:
        return 3000.0  # the four promotion pieces stay equally likely
    victim = board.piece_type_at(move.to_square)
    if board.piece_type_at(move.from_square) == chess.PAWN:
        rank = chess.square_rank(move.to_square)
        advance = rank if board.turn else 7 - rank
        return 10.0 * advance * advance * (3.0 if victim else 1.0)
    return 0.1 if victim == chess.PAWN else 1.0


def _corner_capture(turn: Turn, move) -> float:
    board = turn.board
    victim = board.piece_type_at(move.to_square)
    if victim == chess.ROOK and move.to_square in CORNERS:
        return 5000.0
    piece = board.piece_type_at(move.from_square)
    if piece == chess.ROOK and move.from_square in CORNERS:
        return 0.02  # leave the targets at home
    if victim:
        return 20.0
    if piece == chess.PAWN and chess.square_file(move.from_square) in (1, 6):
        return 15.0  # open the long diagonals
    return 5.0 if piece in (chess.BISHOP, chess.QUEEN) else 1.0


def _king_walk(turn: Turn, move) -> float:
    return 25.0 if turn.board.piece_type_at(move.from_square) == chess.KING else 1.0


def _is_reversal(move, previous) -> bool:
    return previous is not None and (move.from_square, move.to_square) == (previous.to_square, previous.from_square)


def _shuffle_repeat(turn: Turn, move) -> float:
    board = turn.board
    if len(board.move_stack) < turn.memo.setdefault("opening", turn.rng.choice((0, 4, 10, 20))):
        return 1.0
    if board.is_zeroing(move):
        return 0.002
    eagerness = turn.memo.setdefault("eagerness", turn.rng.choice((3.0, 30.0, 300.0)))
    return eagerness if _is_reversal(move, turn.memo.get(("last", board.turn))) else 1.0


def _shuffle_fifty(turn: Turn, move) -> float:
    board = turn.board
    if len(board.move_stack) < turn.memo.setdefault("opening", turn.rng.choice((0, 6, 16, 30))):
        return 1.0
    if board.is_zeroing(move):
        return 1e-6
    turn.probe.push(move)
    seen = turn.game.repetitions[referee.position_key(turn.probe)]
    turn.probe.pop()
    return (1.0, 0.3)[seen] if seen < 2 else 1e-5  # twofold is fine, threefold would end the game


def _zombie(turn: Turn, move) -> float:
    return 4.0 if turn.board.piece_type_at(move.to_square) else 1.0


_MIXABLE: tuple[Weigher, ...] = (_uniform, _castle, _en_passant, _promotion, _corner_capture, _king_walk)


def _mixed(turn: Turn, move) -> float:
    ply = len(turn.board.move_stack)
    if turn.memo.get("mixed_ply") != ply:
        turn.memo["mixed_ply"] = ply
        turn.memo["mixed"] = turn.rng.choice(_MIXABLE)
    return turn.memo["mixed"](turn, move)


SHORT, MEDIUM, LONG = (40, 80), (80, 160, 300), (150, 400)

POLICIES: dict[str, Policy] = {
    policy.name: policy
    for policy in (
        Policy("uniform", _uniform, 0.0, MEDIUM, expect=("end:King capturable",)),
        Policy("uniform_safe", _uniform, 0.97, SHORT + MEDIUM,
               expect=("end:Move limit reached", "capture", "right_lost:king_move", "right_lost:rook_move")),
        Policy("castle", _castle, 0.98, SHORT, share=3,
               expect=("castle:e1g1", "castle:e1c1", "castle:e8g8", "castle:e8c8")),
        Policy("en_passant", _en_passant, 0.98, SHORT + MEDIUM, share=3, expect=("en_passant", "ep_declined")),
        Policy("promotion", _promotion, 0.98, MEDIUM, share=3,
               expect=("promotion:q", "promotion:r", "promotion:b", "promotion:n", "promotion_capture")),
        Policy("corner_capture", _corner_capture, 0.98, MEDIUM, share=3, expect=("right_lost:rook_captured",)),
        Policy("king_walk", _king_walk, 0.98, MEDIUM, expect=("king_move",)),
        Policy("shuffle_repeat", _shuffle_repeat, 1.0, MEDIUM, expect=("end:Threefold repetition",)),
        Policy("shuffle_fifty", _shuffle_fifty, 1.0, LONG, expect=("end:50-move rule", "twofold")),
        Policy("zombie", _zombie, 0.3, SHORT, through_terminal=True, expect=("king_captured", "after_terminal")),
        Policy("mixed", _mixed, 0.95, MEDIUM + LONG, share=3, expect=("capture",)),
    )
}


def _hangs_king(probe, move) -> bool:
    probe.push(move)
    king = probe.king(not probe.turn)
    hung = king is None or probe.is_attacked_by(probe.turn, king)
    probe.pop()
    return hung


def _choose(policy: Policy, turn: Turn):
    moves = turn.game.legal_moves()
    if turn.rng.random() < policy.safe:
        moves = [move for move in moves if not _hangs_king(turn.probe, move)] or moves
    return turn.rng.choices(moves, [policy.weigh(turn, move) for move in moves])[0]


def _describe(board, move) -> list[str]:
    """Statistics about one reference move, recorded before it is pushed."""
    seen = []
    piece = board.piece_type_at(move.from_square)
    victim = board.piece_type_at(move.to_square)
    rights = board.clean_castling_rights()
    if board.is_castling(move):
        seen.append(f"castle:{move.uci()}")
    elif piece == chess.KING:
        seen.append("king_move")
        if rights & (chess.BB_RANK_1 if board.turn else chess.BB_RANK_8):
            seen.append("right_lost:king_move")
    if piece == chess.ROOK and rights & chess.BB_SQUARES[move.from_square]:
        seen.append("right_lost:rook_move")
    if victim and rights & chess.BB_SQUARES[move.to_square]:
        seen.append("right_lost:rook_captured")
    if victim == chess.KING:
        seen.append("king_captured")
    if board.is_en_passant(move):
        seen.append("en_passant")
    elif any(board.generate_pseudo_legal_ep()):
        seen.append("ep_declined")
    if move.promotion:
        seen.append(f"promotion:{PROMOTION_NAMES[move.promotion]}")
        if victim:
            seen.append("promotion_capture")
    if victim:
        seen.append("capture")
    return seen


def play_reference_game(policy: Policy, seed: str) -> tuple[list[str], list[Frame], int, Counter]:
    """Play one seeded game on the referee; returns (moves, frames, max_plies, statistics)."""
    rng = random.Random(seed)
    game = ReferenceGame(max_plies=rng.choice(policy.plies))
    memo: dict = {}
    frames = [game.frame()]
    moves: list[str] = []
    stats: Counter = Counter()
    ended = False
    while True:
        frame = frames[-1]
        if frame.repetitions == 2:
            stats["twofold"] += 1
        if frame.reason is not None and not ended:
            ended = True
            stats[f"end:{frame.reason}"] += 1
        if ended and (not policy.through_terminal or len(moves) >= game.max_plies):
            break
        if not frame.moves:
            break
        if ended:
            stats["after_terminal"] += 1
        turn = Turn(game, game.board.copy(stack=False), rng, memo)
        move = _choose(policy, turn)
        stats.update(_describe(game.board, move))
        memo[("last", game.board.turn)] = move
        game.push(move)
        moves.append(move.uci())
        frames.append(game.frame())
    return moves, frames, game.max_plies, stats

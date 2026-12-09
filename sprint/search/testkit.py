"""Support for the belief and search tests: the course referee as the oracle.

Nothing here re-implements a rule.  Positions are python-chess boards driven by
``starter/referee.py`` (through the engine's differential harness), and the
"exact belief" is a brute-force enumeration over such boards.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import fow_oracle as oracle  # noqa: E402
from fow_oracle import chess, referee  # noqa: E402
from fow_policies import POLICIES, play_reference_game  # noqa: E402

__all__ = [
    "POLICIES",
    "ExactBelief",
    "board_at",
    "board_key",
    "chess",
    "game_goes_on",
    "gives_check",
    "key_to_fen",
    "move_kinds",
    "oracle",
    "play_reference_game",
    "played_frames",
    "referee",
]

CASTLING_MOVES = frozenset({"e1g1", "e1c1", "e8g8", "e8c8"})


def board_key(board) -> str:
    """referee.position_key rendered like the engine's particle keys."""
    return oracle.key_string(referee.position_key(board))


def key_to_fen(key: str) -> str:
    """'<64 squares>/<w|b>/<KQkq|->/<ep|->' -> FEN (clocks 0 1)."""
    squares, turn, castling, en_passant = key.split("/")
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for char in squares[rank * 8 : rank * 8 + 8]:
            if char == "-":
                empty += 1
                continue
            row += (str(empty) if empty else "") + char
            empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return f"{'/'.join(rows)} {turn} {castling} {en_passant} 0 1"


def game_goes_on(board) -> bool:
    """The referee does not stop here: no king to take, and a move to make."""
    king = board.king(not board.turn)
    if king is None or board.is_attacked_by(board.turn, king):
        return False
    return bool(referee.fow_moves(board))


def gives_check(board, move) -> bool:
    """After the move the mover attacks the other side's king (still on the board)."""
    mover = board.turn
    board.push(move)
    king = board.king(not mover)
    attacked = king is not None and board.is_attacked_by(mover, king)
    board.pop()
    return attacked


def board_at(moves: Iterable[str], ply: int):
    """The referee's board after the first ``ply`` moves."""
    board = referee.FowBoard()
    for uci in list(moves)[:ply]:
        board.push(chess.Move.from_uci(uci))
    return board


def played_frames(frames) -> list:
    """The frames at which the referee sent observations (the game was still on)."""
    played = []
    for frame in frames:
        if frame.reason is not None:
            break
        played.append(frame)
    return played


def move_kinds(moves: list[str], frames) -> list[tuple[str, ...]]:
    """Per ply, which of castle / en_passant / promotion / capture its move is."""
    kinds = []
    for ply, uci in enumerate(moves):
        board = frames[ply].board
        source, target = chess.parse_square(uci[:2]), chess.parse_square(uci[2:4])
        piece = board[source].lower()
        found = []
        if piece == "k" and uci in CASTLING_MOVES:
            found.append("castle")
        if piece == "p" and board[target] == "-" and source % 8 != target % 8:
            found.append("en_passant")
        if len(uci) == 5:
            found.append("promotion")
        if board[target] != "-":
            found.append("capture")
        kinds.append(tuple(found))
    return kinds


class ExactBelief:
    """The filter described in belief.hpp, by brute force on referee boards.

    ``states`` maps a position key to (board, probability).  One call to
    ``advance`` consumes one ply: my move if I made it, and the observation
    received afterwards.
    """

    def __init__(
        self, white: bool, boards: Iterable, capture_weight: float = 1.0, check_weight: float = 1.0, floor: float = 0.0
    ) -> None:
        self.white = white
        # The opponent model of prior.hpp (TacticalPrior): how many times likelier than a quiet
        # move a capture is, and a move that leaves my king attacked.
        self.capture_weight = capture_weight
        self.check_weight = check_weight
        self.floor = floor  # share of the uniform distribution mixed in (BeliefConfig.prior_floor)
        boards = list(boards)
        self.states = {board_key(board): (board.copy(stack=False), 1.0 / len(boards)) for board in boards}

    def turn(self) -> bool:
        return next(iter(self.states.values()))[0].turn

    def cost(self) -> int:
        """Successors the next ply will try if it is the opponent's."""
        if self.turn() == self.white:
            return len(self.states)
        sample = list(self.states.values())[:50]
        mean = sum(len(referee.fow_moves(board)) for board, _ in sample) / len(sample)
        return int(mean * len(self.states))

    def advance(self, view: str, my_move: str | None) -> None:
        mine = self.turn() == self.white
        if mine and my_move is None:
            raise ValueError("my own ply needs the move I played")
        wanted = chess.Move.from_uci(my_move) if mine else None
        found: dict[str, tuple] = {}
        for board, weight in self.states.values():
            moves = referee.fow_moves(board)
            if mine:
                moves, shares = ([wanted] if wanted in moves else []), [weight]
            else:
                shares = [weight * probability for probability in self.prior(board, moves)]
            for move, share in zip(moves, shares):
                board.push(move)
                if game_goes_on(board) and referee.observation(board, self.white) == view:
                    key = board_key(board)
                    if key in found:
                        found[key] = (found[key][0], found[key][1] + share)
                    else:
                        found[key] = (board.copy(stack=False), share)
                board.pop()
        total = sum(weight for _, weight in found.values())
        self.states = {key: (board, weight / total) for key, (board, weight) in found.items()}

    def prior(self, board, moves: list) -> list[float]:
        """Probability of each opponent move: uniform, or weighted towards captures and checks."""
        if self.capture_weight == 1.0 and self.check_weight == 1.0:
            return [1.0 / len(moves)] * len(moves)
        raw = [
            (self.capture_weight if board.is_capture(move) else 1.0) * (self.check_weight if gives_check(board, move) else 1.0)
            for move in moves
        ]
        total = sum(raw)
        return [(1.0 - self.floor) * value / total + self.floor / len(moves) for value in raw]

    def weights(self) -> dict[str, float]:
        return {key: weight for key, (_, weight) in self.states.items()}

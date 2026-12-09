"""Live counterpart of the dataset builder: network inputs from what the bot is shown."""
from __future__ import annotations

import chess
import numpy as np

from sprint.data import features as F
from sprint.data.memory import PlayerMemory
from sprint.starter_rules import ObservationTracker


class LiveEncoder:
    """Feed it every observation and every own move; ask it for inputs and legal moves."""

    def __init__(self, side: chess.Color) -> None:
        self._side = side
        self._tracker = ObservationTracker(side)
        self._memory = PlayerMemory()
        self._kingside_rook = chess.BB_SQUARES[chess.square(7, 0 if side else 7)]
        self._queenside_rook = chess.BB_SQUARES[chess.square(0, 0 if side else 7)]

    @property
    def side(self) -> chess.Color:
        return self._side

    def observe(self, view: str) -> None:
        self._tracker.observe(view)
        self._memory.observe(F.encode_observation(view, self._side))

    def legal_moves(self) -> list[chess.Move]:
        """Every move the rules allow, derived from observations alone."""
        return self._tracker.legal_moves()

    def record_move(self, move: chess.Move) -> None:
        """Call once with the move actually sent to the referee."""
        view = self._tracker.current
        if view is None:
            raise ValueError("no observation received yet")
        enemy_symbols = "pnbrqk" if self._side else "PNBRQK"
        target = view[move.to_square]
        victim: int | None = None
        if target in enemy_symbols:
            victim = enemy_symbols.index(target) + 1
        elif (view[move.from_square].lower() == "p" and target == "-"
              and chess.square_file(move.from_square) != chess.square_file(move.to_square)):
            victim = chess.PAWN  # en passant
        self._memory.record_own_move(
            F.canonical_square(move.from_square, self._side),
            F.canonical_square(move.to_square, self._side),
            victim,
        )
        self._tracker.record_move(move)

    def inputs(self, clock: float) -> dict[str, np.ndarray]:
        """Arrays for the current decision, each with a leading batch dimension of one."""
        snapshot = self._memory.snapshot()
        rights = int(bool(self._tracker.rights & self._kingside_rook)) | (
            int(bool(self._tracker.rights & self._queenside_rook)) << 1
        )
        snapshot.update(
            rights=np.asarray(rights, dtype=np.uint8),
            clock=np.asarray(clock, dtype=np.float32),
            ply=np.asarray(self._memory.ply, dtype=np.uint16),
        )
        return {name: values[np.newaxis] for name, values in snapshot.items()}

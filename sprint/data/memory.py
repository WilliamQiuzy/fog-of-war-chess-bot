"""What one player has been shown so far, turned into network inputs.

This is the single implementation behind both the training data and the live
bot, so the two cannot drift apart.  It only ever consumes that player's own
observations and own moves.  All squares are in the player's canonical
orientation (see :mod:`sprint.data.features`).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from sprint.data import features as F


class PlayerMemory:
    """Running summary of one player's observations and moves."""

    def __init__(self) -> None:
        self._seen_type = np.zeros(64, dtype=np.uint8)
        self._seen_ply = np.zeros(64, dtype=np.int32)
        self._visible_ply = np.full(64, -1, dtype=np.int32)
        self._own = np.zeros(64, dtype=bool)
        self._lost = np.zeros(64, dtype=bool)
        self._history: deque[np.ndarray] = deque(maxlen=F.HISTORY)
        self._own_moves: deque[tuple[int, int]] = deque(maxlen=4)
        self._captured = np.zeros(len(F.CAPTURABLE_TYPES), dtype=np.uint8)
        self._ply = -1

    @property
    def ply(self) -> int:
        """Index of the latest observation (the game's ply counter), -1 before the first."""
        return self._ply

    def observe(self, codes: np.ndarray) -> None:
        """Take in the next observation (canonical codes from ``encode_observation``)."""
        self._ply += 1
        visible = codes != F.OBS_UNKNOWN
        enemy = codes >= F.OBS_ENEMY
        own = (codes >= F.OBS_OWN) & ~enemy
        self._seen_type[enemy] = codes[enemy] - F.OBS_ENEMY + 1
        self._seen_ply[enemy] = self._ply
        self._seen_type[visible & ~enemy] = 0
        self._visible_ply[visible] = self._ply
        self._lost = self._own & ~own
        self._own = own
        self._history.append(codes)

    def record_own_move(self, from_square: int, to_square: int, victim_type: int | None) -> None:
        """Note the player's own move (canonical squares) and what it captured, if anything."""
        self._own_moves.append((from_square, to_square))
        if victim_type in F.CAPTURABLE_TYPES:
            self._captured[F.CAPTURABLE_TYPES.index(victim_type)] += 1

    def snapshot(self) -> dict[str, np.ndarray]:
        """Input arrays for a decision made on the latest observation (no batch dimension)."""
        if self._ply < 0:
            raise ValueError("no observation received yet")
        obs = np.full((F.HISTORY, 64), F.OBS_PAD, dtype=np.uint8)
        obs[F.HISTORY - len(self._history):] = np.stack(self._history)
        remembered = self._seen_type > 0
        own_moves = np.full(8, F.NO_SQUARE, dtype=np.uint8)
        flat = [square for pair in self._own_moves for square in pair]
        if flat:
            own_moves[8 - len(flat):] = flat
        return {
            "obs": obs,
            "seen_type": self._seen_type.copy(),
            "seen_age": np.where(remembered, np.minimum(self._ply - self._seen_ply, F.AGE_CAP), 0).astype(np.uint8),
            "unseen_age": np.where(
                self._visible_ply >= 0, np.minimum(self._ply - self._visible_ply, F.AGE_CAP), F.AGE_CAP
            ).astype(np.uint8),
            "lost_now": self._lost.copy(),
            "own_moves": own_moves,
            "captured": self._captured.copy(),
        }

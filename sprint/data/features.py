"""Encoding constants shared by the dataset builder, the trainer and the bot.

Everything is stored in *canonical orientation*: the player to move is at the
bottom of the board (rank 1) and its pieces are "own".  For Black that means
mirroring ranks (square ``s`` becomes ``s ^ 56``) and swapping piece case.
"""
from __future__ import annotations

import chess
import numpy as np

FEATURE_VERSION = 4  # bump whenever the meaning or layout of any stored array changes
HISTORY = 8  # observations kept per sample: one per ply, i.e. the last four full moves

# Observation square codes (what the player was shown).
OBS_UNKNOWN = 0
OBS_EMPTY = 1
OBS_OWN = 2  # OBS_OWN + piece_type - 1, piece_type in 1..6 (pawn..king)
OBS_ENEMY = 8
OBS_PAD = 14  # no observation yet (before the game started)
OBS_CLASSES = 15

# True-board square codes (labels; never an input at play time).
BOARD_EMPTY = 0
BOARD_OWN = 1
BOARD_ENEMY = 7
BOARD_CLASSES = 13

RESULT_LOSS, RESULT_DRAW, RESULT_WIN = 0, 1, 2
HANG_STEP = 4  # centipawns per unit of the stored legal_hang label (a byte: up to 1020)
HANG_FULL = 1000  # centipawns that count as a hang target of 1 (kMaxCaptureGain in the search library)
TRUTH_STEPS = 250  # steps per unit of the optional legal_truth label: the mover's win probability after the move, a byte
TRUTH_UNKNOWN = 255  # legal_truth where the engine did not judge the move
PROMO_CODES: dict[int | None, int] = {None: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4}
NO_SQUARE = 64
CAPTURABLE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
AGE_CAP = 255

FLIP = np.arange(64, dtype=np.int64) ^ 56  # canonical[s] = original[FLIP[s]] for Black

_WHITE_SYMBOLS = "PNBRQK"
_BLACK_SYMBOLS = "pnbrqk"


def _table(own: str, enemy: str, empty: int, own_base: int, enemy_base: int, unknown: int | None) -> np.ndarray:
    table = np.full(256, 255, dtype=np.uint8)
    table[ord("-")] = empty
    if unknown is not None:
        table[ord("?")] = unknown
    for offset, (mine, theirs) in enumerate(zip(own, enemy)):
        table[ord(mine)] = own_base + offset
        table[ord(theirs)] = enemy_base + offset
    return table


_OBS_TABLE = {
    chess.WHITE: _table(_WHITE_SYMBOLS, _BLACK_SYMBOLS, OBS_EMPTY, OBS_OWN, OBS_ENEMY, OBS_UNKNOWN),
    chess.BLACK: _table(_BLACK_SYMBOLS, _WHITE_SYMBOLS, OBS_EMPTY, OBS_OWN, OBS_ENEMY, OBS_UNKNOWN),
}
_BOARD_TABLE = {
    chess.WHITE: _table(_WHITE_SYMBOLS, _BLACK_SYMBOLS, BOARD_EMPTY, BOARD_OWN, BOARD_ENEMY, None),
    chess.BLACK: _table(_BLACK_SYMBOLS, _WHITE_SYMBOLS, BOARD_EMPTY, BOARD_OWN, BOARD_ENEMY, None),
}


def _encode(text: str, table: np.ndarray, side: chess.Color) -> np.ndarray:
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    if raw.shape != (64,):
        raise ValueError("expected a 64-character board string")
    codes = table[raw]
    if (codes == 255).any():
        raise ValueError(f"unexpected character in {text!r}")
    return codes if side == chess.WHITE else codes[FLIP]


def encode_observation(text: str, side: chess.Color) -> np.ndarray:
    """Canonical observation codes for ``side``'s 64-character observation string."""
    return _encode(text, _OBS_TABLE[side], side)


def encode_board(text: str, side: chess.Color) -> np.ndarray:
    """Canonical true-board codes from ``side``'s point of view."""
    return _encode(text, _BOARD_TABLE[side], side)


def canonical_square(square: int, side: chess.Color) -> int:
    return square if side == chess.WHITE else square ^ 56


def policy_index(from_square: int, to_square: int, side: chess.Color) -> int:
    """Index of a move in the 64*64 from-to policy, in canonical squares."""
    return canonical_square(from_square, side) * 64 + canonical_square(to_square, side)

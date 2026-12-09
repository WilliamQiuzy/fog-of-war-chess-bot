"""Single import point for the official starter rules (the oracle for everything here).

The starter directory is a byte-for-byte snapshot that the project checks for
stray files, so importing it must never leave a ``__pycache__`` behind.
"""
from __future__ import annotations

import sys
from pathlib import Path

_STARTER = Path(__file__).resolve().parents[1] / "starter"
if str(_STARTER) not in sys.path:
    sys.path.insert(0, str(_STARTER))

_previous = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    from referee import (  # noqa: E402
        Bot, BotFailure, FowBoard, fow_moves, make_frame, observation, outcome, position_key, run_match,
    )
    from uniform_random import ObservationTracker, candidates  # noqa: E402
finally:
    sys.dont_write_bytecode = _previous

__all__ = [
    "Bot", "BotFailure", "FowBoard", "ObservationTracker", "candidates", "fow_moves", "make_frame", "observation",
    "outcome", "position_key", "run_match",
]

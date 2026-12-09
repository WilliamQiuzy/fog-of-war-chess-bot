"""Independent re-derivation of the model inputs, for differential tests.

Written separately from ``build_dataset._Memory`` (by the code reviewer) and
deliberately naive: it consumes only what a bot receives during a game, i.e.
its own observation strings, its own moves and its clock.  If the builder ever
uses hidden state or the future for an *input*, it will disagree with this.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np

from sprint.data import features as F
from sprint.data.build_dataset import replay_frames

_PIECE = {symbol: number + 1 for number, symbol in enumerate("pnbrqk")}


def _mirror(square: int, white: bool) -> int:
    return square if white else square ^ 56


def reference_inputs(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-ply inputs for the side to move, derived from observations only."""
    frames = list(replay_frames(record["moves"]))
    clocks = record["clocks"]
    state: dict[bool, dict[str, Any]] = {}
    for white in (True, False):
        rank = 0 if white else 7
        state[white] = {
            "hist": [], "seen": [0] * 64, "seen_ply": [0] * 64, "vis_ply": [-1] * 64, "prev_own": None,
            "lost": [False] * 64, "captured": [0] * 5, "own_moves": [], "last_view": None,
            "rights": {chess.square(0, rank), chess.square(7, rank)}, "king_start": chess.square(4, rank),
        }
    rows = []
    for ply in range(len(record["moves"])):
        for white in (True, False):
            st = state[white]
            view = frames[ply].white if white else frames[ply].black
            own_symbols = "PNBRQK" if white else "pnbrqk"
            enemy_symbols = "pnbrqk" if white else "PNBRQK"
            codes = []
            for char in view:
                if char == "?":
                    codes.append(F.OBS_UNKNOWN)
                elif char == "-":
                    codes.append(F.OBS_EMPTY)
                elif char in own_symbols:
                    codes.append(F.OBS_OWN + own_symbols.index(char))
                else:
                    codes.append(F.OBS_ENEMY + enemy_symbols.index(char))
            canon = [codes[_mirror(square, white)] for square in range(64)]
            st["hist"].append(canon)
            own_now = [F.OBS_OWN <= code < F.OBS_ENEMY for code in canon]
            st["lost"] = (
                [bool(before and not now) for before, now in zip(st["prev_own"], own_now)]
                if st["prev_own"] else [False] * 64
            )
            st["prev_own"] = own_now
            for square, code in enumerate(canon):
                if code >= F.OBS_ENEMY:
                    st["seen"][square] = code - F.OBS_ENEMY + 1
                    st["seen_ply"][square] = ply
                elif code != F.OBS_UNKNOWN:
                    st["seen"][square] = 0
                if code != F.OBS_UNKNOWN:
                    st["vis_ply"][square] = ply
            king, rook = ("K", "R") if white else ("k", "r")
            if view[st["king_start"]] != king:
                st["rights"] = set()
            st["rights"] = {square for square in st["rights"] if view[square] == rook}
            st["last_view"] = view

        mover = ply % 2 == 0
        st = state[mover]
        rank = 0 if mover else 7
        window = np.full((F.HISTORY, 64), F.OBS_PAD)
        recent = st["hist"][-F.HISTORY:]
        window[F.HISTORY - len(recent):] = recent
        rows.append({
            "obs": window,
            "seen_type": list(st["seen"]),
            "seen_age": [min(ply - st["seen_ply"][s], 255) if st["seen"][s] else 0 for s in range(64)],
            "unseen_age": [min(ply - st["vis_ply"][s], 255) if st["vis_ply"][s] >= 0 else 255 for s in range(64)],
            "lost_now": list(st["lost"]),
            "own_moves": [F.NO_SQUARE] * (8 - len(st["own_moves"][-8:])) + st["own_moves"][-8:],
            "rights": int(chess.square(7, rank) in st["rights"]) | (int(chess.square(0, rank) in st["rights"]) << 1),
            "captured": list(st["captured"]),
            "clock": clocks[ply][0 if mover else 1],
            "ply": ply,
        })

        move = chess.Move.from_uci(record["moves"][ply])
        view = st["last_view"]
        origin, target = move.from_square, move.to_square
        piece = view[origin].lower()
        victim = view[target]
        if victim in ("pnbrqk" if mover else "PNBRQK"):
            if _PIECE[victim.lower()] != 6:
                st["captured"][_PIECE[victim.lower()] - 1] += 1
        elif piece == "p" and chess.square_file(origin) != chess.square_file(target) and victim == "-":
            st["captured"][0] += 1  # en passant
        st["own_moves"] += [_mirror(origin, mover), _mirror(target, mover)]
        if piece == "k":
            st["rights"] = set()
        st["rights"].discard(origin)
    return rows

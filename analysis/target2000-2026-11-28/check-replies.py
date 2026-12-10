#!/usr/bin/env python3
"""What a team does when it is checked from the fog, and what its own hidden checks are made of.

    PYTHONPATH=~/fow-sprint/repo python check-replies.py [SINCE=2026-11-10] [MIN_RATING=1700]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules, plus our
version-10 ladder games (opponents rated MIN_RATING or more).  A hidden check: after a move the
mover attacks the other king and the checked side sees none of the attackers' squares.  The reply
either loses the king at once (the game ends with it), or moves the king, takes the checker, or
puts something in between.  Per team as the checked side: hidden checks faced, and the shares of
those four.  Per team as the giver: its hidden checks by checking piece, how many were quiet
moves, and how often each kind wins at once.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-10"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def record(face, give, giver, taker, attackers, board, was_capture, reply, lost, king):
    """One hidden check: `board` is the position after it, `reply` the checked side's answer (None at the end)."""
    piece = NAME[max(board.piece_type_at(sq) for sq in attackers)]
    g = give[giver]
    g["n"] += 1
    g[piece] += 1
    g[piece + "_win"] += lost
    g["quiet"] += not was_capture
    g["quiet_win"] += lost and not was_capture
    g["capture_win"] += lost and was_capture
    f = face[taker]
    f["n"] += 1
    if lost or reply is None:
        f["lost"] += lost
        return
    if reply.from_square == king:
        f["king moved"] += 1
    elif reply.to_square in attackers:
        f["took the checker"] += 1
    else:
        f["put something between"] += 1


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    face = defaultdict(lambda: defaultdict(float))
    give = defaultdict(lambda: defaultdict(float))
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] < SINCE or rating.get(g["white"], 0) < FLOOR or rating.get(g["black"], 0) < FLOOR:
                    continue
                moves = [chess.Move.from_uci(u) for u in g["moves"]]
                truth = FowBoard()
                for t, move in enumerate(moves):
                    mover = truth.turn
                    was_capture = truth.piece_at(move.to_square) is not None
                    truth.push(move)
                    king = truth.king(not mover)
                    if king is None:
                        break
                    attackers = truth.attackers(mover, king)
                    if not attackers:
                        continue
                    view = observation(truth, not mover)
                    if any(view[sq] != "?" for sq in attackers):
                        continue
                    lost = t + 2 == len(moves) and "capturable" in g.get("reason", "") and g["result"] == ("1-0" if mover else "0-1")
                    reply = moves[t + 1] if t + 1 < len(moves) else None
                    giver, taker = (g["white"], g["black"]) if mover else (g["black"], g["white"])
                    record(face, give, giver, taker, list(attackers), truth, was_capture, reply, lost, king)
    for path in glob.glob(str(ROOT / "data/ladder/games/*.json")):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(g["black"] if white else g["white"], 0) < FLOOR:
            continue
        frames = g["frames"]
        for t in range(1, len(frames)):
            mover = t % 2 == 1
            board = chess.Board(None)
            for square, symbol in enumerate(frames[t]["board"]):
                if symbol not in "-?":
                    board.set_piece_at(square, chess.Piece.from_symbol(symbol))
            king = board.king(not mover)
            if king is None:
                break
            attackers = list(board.attackers(mover, king))
            if not attackers or any(frames[t]["black" if mover else "white"][sq] != "?" for sq in attackers):
                continue
            target = chess.parse_square(frames[t]["move"][2:4])
            was_capture = frames[t - 1]["board"][target] not in "-?"
            lost = t + 2 == len(frames) and "capturable" in g.get("reason", "") and g["result"] == ("1-0" if mover else "0-1")
            reply = chess.Move.from_uci(frames[t + 1]["move"]) if t + 1 < len(frames) else None
            ours = mover == white
            record(face, give, "Preface v10 (ladder)" if ours else "(opponents of Preface)",
                   "(opponents of Preface)" if ours else "Preface v10 (ladder)", attackers, board, was_capture, reply, lost, king)
    rating["Preface v10 (ladder)"] = 3000.0
    teams = sorted((t for t in face if face[t]["n"] >= 300 and not t.startswith("(")), key=lambda t: -rating.get(t, 0))[:16]
    print(f"checked from the fog (since {SINCE}, {FLOOR:.0f}+ teams): what the checked side did")
    print("team                    faced   king lost at once   king moved   took the checker   put something between")
    for team in teams:
        f = face[team]
        n = f["n"]
        print(f"{team[:22]:22s} {int(n):6d}      {f['lost'] / n:6.1%}           {f['king moved'] / n:6.1%}        {f['took the checker'] / n:6.1%}             {f['put something between'] / n:6.1%}")
    print("its own hidden checks: share by checking piece (and how often that wins at once); quiet moves among them")
    for team in teams:
        s = give[team]
        n = max(s["n"], 1)
        pieces = "  ".join(f"{name} {s[name] / n:4.0%} ({s[name + '_win'] / max(s[name], 1):4.0%})" for name in ("queen", "rook", "bishop", "knight", "pawn"))
        quiet = s["quiet"]
        print(f"{team[:22]:22s} {int(n):6d}  {pieces}  | quiet {quiet / n:4.0%} (win {s['quiet_win'] / max(quiet, 1):4.0%}), capturing win {s['capture_win'] / max(n - quiet, 1):4.0%}")


if __name__ == "__main__":
    main()

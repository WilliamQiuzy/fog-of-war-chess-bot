"""Exposure to hidden attacks, in strong teams' seats: after the team's move and after our bot's move in the same
position, how many replies does the opponent have that put a piece where the mover will not see it and newly
attack a knight, bishop, rook or queen it would win?  (seat-detail rows: fen, played, move.)
    PYTHONPATH=. python exposure.py SEAT-DETAIL.json
"""
import json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, fow_moves, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
c = Counter()


def exposure(board, white):
    """(short, long) counts of the opponent's hidden new winning attacks in this position (the opponent to move)."""
    short = long_ = 0
    for reply in fow_moves(board):
        mover = board.piece_at(reply.from_square)
        if mover is None or board.piece_at(reply.to_square) is not None:
            continue   # a capture is observed
        after = board.copy()
        after.push(reply)
        if after.king(white) is None:
            continue
        view = observation(after, white)
        if view[reply.to_square] != "?":
            continue
        for target in after.attacks(reply.to_square):
            piece = after.piece_at(target)
            if piece is None or piece.color != white or piece.piece_type not in WORTH:
                continue
            if target in board.attacks(reply.from_square) and mover.piece_type != chess.PAWN:
                continue
            if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(white, target):
                if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                    long_ += 1
                else:
                    short += 1
                break
    return short, long_


for row in rows:
    start = FowBoard(row["fen"]) if not isinstance(row["fen"], chess.Board) else row["fen"]
    white = start.turn
    balance = sum(VALUE[ch.lower()] * (1 if ch.isupper() == white else -1) for ch in row["fen"].split()[0] if ch.isalpha())
    if not -1 <= balance <= 1:
        continue
    c["positions"] += 1
    for who, uci in (("team", row["played"]), ("ours", row["move"])):
        board = start.copy()
        board.push(chess.Move.from_uci(uci))
        if board.king(not white) is None or board.king(white) is None:
            continue
        s, l = exposure(board, white)
        c[(who, "n")] += 1
        c[(who, "short")] += s
        c[(who, "long")] += l
        c[(who, "any short")] += s > 0
        c[(who, "any long")] += l > 0
    c["same move"] += row["played"] == row["move"]
print(f"{c['positions']} level positions, same move in {c['same move'] / c['positions']:.0%}")
for who in ("team", "ours"):
    n = c[(who, "n")]
    print(f"   after {who:4s} move: hidden winning attacks open to the opponent — short {c[(who, 'short')] / n:.3f} a position (any in {c[(who, 'any short')] / n:.1%}), long {c[(who, 'long')] / n:.3f} (any in {c[(who, 'any long')] / n:.1%})")

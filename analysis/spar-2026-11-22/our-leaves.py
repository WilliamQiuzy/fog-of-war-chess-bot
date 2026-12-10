"""Our own avoidable piece losses in ladder games (the clean count of leaves.py), one a line: the move, what a
better move would have kept, the reply that wins and the reply really played.
    PYTHONPATH=. python our-leaves.py VERSION MIN_RATING MIN_PLY [MAX_PLY]
One-off analysis script, not repository code.
"""
import json, sys
from pathlib import Path

import chess

from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

ROOT = Path.home() / "fow-sprint"
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
low, high = int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10000


def material(board, white):
    return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())


def judge(board, move, white):
    after = board.copy(); after.push(move)
    king = after.king(white)
    gained = material(after, white) - material(board, white)
    if king is None or after.is_attacked_by(not white, king):
        return gained - 1000
    return gained - pywrap.capture_gain(after.fen())


count = 0
for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    other = g["black"] if white else g["white"]
    if (g["whiteVersion"] if white else g["blackVersion"]) != int(sys.argv[1]) or rating.get(other, 0) < float(sys.argv[2]):
        continue
    moves = [f["move"] for f in g["frames"][1:]]
    truth = FowBoard()
    for t, uci in enumerate(moves):
        mover_white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        if mover_white == white and low <= t < high and t + 1 < len(moves) and truth.king(True) is not None and truth.king(False) is not None:
            balance = sum(VALUE[p.piece_type] // 100 * (1 if p.color == white else -1) for p in truth.piece_map().values() if p.piece_type != chess.KING)
            if abs(balance) <= 2:
                played = judge(truth, move, white)
                options = {m.uci(): judge(truth, m, white) for m in fow_moves(truth)}
                best = max(options, key=options.get)
                if played <= -300 and options[best] - played >= 200:
                    after = truth.copy(); after.push(move)
                    if after.king(white) is not None and after.king(not white) is not None and not after.is_attacked_by(white, after.king(not white)):
                        theirs = {m.uci(): judge(after, m, not white) for m in fow_moves(after)}
                        top = max(theirs, key=theirs.get) if theirs else None
                        if played <= -900 or (top and theirs[top] >= 300):
                            count += 1
                            reply = moves[t + 1]
                            view = observation(truth, white)
                            taker = chess.Move.from_uci(top).from_square if top else None
                            seen = "taker in view" if taker is not None and view[taker] != "?" else "taker unseen"
                            pieces = sum(1 for p in truth.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING))
                            print(f"{path.stem} vs {other[:14]:14s} ply {t:3d} ({pieces} pieces) we {uci} ({played:+d}; best {best} {options[best]:+d}) | their best {top} ({theirs.get(top, 0):+d}, {seen}) played {reply} ({theirs.get(reply, -9999):+d}) | {truth.fen()}")
        truth.push(move)
print(count, "avoidable losses")

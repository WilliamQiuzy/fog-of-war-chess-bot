"""The cases leaves.py counts, one a line, for our ladder games against strong teams: their move that left a
piece, our best reply by the judge and what we played.
    PYTHONPATH=. python leaves-list.py VERSION MIN_RATING
One-off analysis script, not repository code.
"""
import importlib.util, json, sys
from pathlib import Path

import chess

from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}


def material(board, white):
    return sum(fp.VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())


def judge(board, move, white):
    after = board.copy(); after.push(move)
    king = after.king(white)
    gained = material(after, white) - material(board, white)
    if king is None or after.is_attacked_by(not white, king):
        return gained - 1000
    return gained - pywrap.capture_gain(after.fen())


kinds = {}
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
        balance = sum(fp.VALUE[p.piece_type] // 100 * (1 if p.color == mover_white else -1) for p in truth.piece_map().values() if p.piece_type != chess.KING)
        if mover_white != white and abs(balance) <= 2 and t + 1 < len(moves) and truth.king(True) is not None and truth.king(False) is not None:
            played = judge(truth, move, mover_white)
            best = max(judge(truth, m, mover_white) for m in fow_moves(truth))
            if played <= -300 and best - played >= 200:
                after = truth.copy(); after.push(move)
                if after.king(white) is not None and not (after.king(not white) is None or after.is_attacked_by(white, after.king(not white))):
                    ours = {m.uci(): judge(after, m, white) for m in fow_moves(after)}
                    top = max(ours, key=ours.get)
                    reply = moves[t + 1]
                    view = observation(after, white)
                    target = chess.Move.from_uci(top)
                    kind = "taken" if ours.get(reply, -9999) >= 300 else "no reply wins 300" if ours[top] < 300 else "missed"
                    kinds[kind] = kinds.get(kind, 0) + 1
                    print(f"{path.stem} vs {other[:14]:14s} ply {t:3d} their {uci} (judge {played:+d}, best {best:+d}) | our best {top} ({ours[top]:+d}) played {reply} ({ours.get(reply, -9999):+d}) | {kind} | {after.fen()}")
        truth.push(move)
print(kinds)

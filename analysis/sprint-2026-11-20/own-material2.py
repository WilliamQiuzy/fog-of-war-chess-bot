"""The seat metric on our own ladder games: per 1000 of our moves, king lost / piece lost (avoidably) / piece won (missed),
for our side and for the opponents, by version and by opponent rating band."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import chess
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
s = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
rating = {g["id"]: g["opponent_rating"] for g in s["games"]}
acc = defaultdict(lambda: defaultdict(int))
def judge(truth, move, white):
    victim = truth.piece_at(move.to_square)
    took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
    after = truth.copy(); after.push(move)
    king = after.king(white)
    if king is None or after.is_attacked_by(not white, king):
        return True, took - 1000
    return False, took - pywrap.capture_gain(after.fen())
for path in sorted((Path.home() / "fow-sprint/data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    v = g["whiteVersion"] if white else g["blackVersion"]
    r = rating.get(path.stem, 1700)
    band = "1750+" if r >= 1750 else "<1750"
    truth = FowBoard()
    for t, f in enumerate(g["frames"][1:]):
        move = chess.Move.from_uci(f["move"])
        mover_white = truth.turn
        ours = mover_white == white
        best = max(judge(truth, m, mover_white)[1] for m in fow_moves(truth))
        king, net = judge(truth, move, mover_white)
        bal = sum({"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}[c.lower()] * (1 if c.isupper() == mover_white else -1) for c in truth.board_fen() if c.isalpha())
        bucket = "behind 5+" if bal <= -5 else "behind 2-4" if bal <= -2 else "level" if bal <= 1 else "ahead 2-4" if bal <= 4 else "ahead 5+"
        for key in ((f"v{v}", band, "ours" if ours else "theirs"), (f"v{v}", "all", "ours" if ours else "theirs"), (f"v{v}", band + " " + bucket, "ours" if ours else "theirs")):
            a = acc[key]
            a["n"] += 1; a["king"] += king; a["lose"] += (not king) and net <= -300; a["avoid"] += (not king) and net <= -300 and best >= -100
            a["win"] += net >= 300; a["missed"] += best >= 300 and net < 300
        truth.push(move)
for key in sorted(acc):
    a = acc[key]; n = a["n"]
    print(f"{key[0]:3s} vs {key[1]:17s} {key[2]:6s} {n:5d} moves | king lost {1000 * a['king'] / n:5.1f} | loses a piece {1000 * a['lose'] / n:5.1f} (avoidable {1000 * a['avoid'] / n:5.1f}) | wins a piece {1000 * a['win'] / n:5.1f} (missed {1000 * a['missed'] / n:5.1f})")

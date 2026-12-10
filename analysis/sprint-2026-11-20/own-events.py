"""Our ladder games of one version: every move of ours after which the reply could win a piece although some move avoided it,
while we were level or ahead: what was lost, how, whether its taker was in view, and whether the opponent took it."""
import json, os, sys
from pathlib import Path
import chess
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
PV = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
version = int(sys.argv[1]); low = int(sys.argv[2]) if len(sys.argv) > 2 else -1
s = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
info = {g["id"]: g for g in s["games"]}
def judge(truth, move, white):
    victim = truth.piece_at(move.to_square)
    took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
    after = truth.copy(); after.push(move)
    king = after.king(white)
    if king is None or after.is_attacked_by(not white, king):
        return True, took - 1000
    return False, took - pywrap.capture_gain(after.fen())
count = 0
for path in sorted((Path.home() / "fow-sprint/data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    if (g["whiteVersion"] if white else g["blackVersion"]) != version:
        continue
    meta = info.get(path.stem, {})
    truth = FowBoard()
    frames = g["frames"]
    for t, f in enumerate(frames[1:]):
        move = chess.Move.from_uci(f["move"])
        if truth.turn == white:
            bal = sum(PV[c.lower()] * (1 if c.isupper() == white else -1) for c in truth.board_fen() if c.isalpha())
            king, net = judge(truth, move, white)
            if bal >= low and (king or net <= -300):
                best = max(judge(truth, m, white)[1] for m in fow_moves(truth))
                if best >= -100:
                    before = observation(truth, white)
                    after = truth.copy(); after.push(move)
                    later = observation(after, white)
                    top = None
                    for reply in fow_moves(after):
                        victim = after.piece_at(reply.to_square)
                        if victim is None or victim.color != white:
                            continue
                        nxt = after.copy(); nxt.push(reply)
                        gain = (10000 if victim.piece_type == chess.KING else VALUE[victim.piece_type] - pywrap.capture_gain(nxt.fen()))
                        if top is None or gain > top[0]:
                            top = (gain, reply, victim.piece_type)
                    gain, reply, victim = top
                    seen = "seen" if before[reply.from_square] != "?" else "revealed" if later[reply.from_square] != "?" else "unseen"
                    how = "onto" if reply.to_square == move.to_square else "left" if truth.is_attacked_by(not white, reply.to_square) else "opened"
                    actual = frames[t + 2]["move"] if t + 2 < len(frames) else "-"
                    took = "TOOK IT" if actual[2:4] == reply.uci()[2:4] and after.piece_at(chess.parse_square(actual[2:4])) is not None else "did not take"
                    mover = truth.piece_at(move.from_square).symbol().upper()
                    count += 1
                    print(f"{path.stem} vs {meta.get('opponent', '?')[:14]:14s} ({meta.get('opponent_rating', 0):.0f}) pts {meta.get('points')} ply {t + 1:3d} bal {bal:+d}: {mover}{move.uci()} -> {chess.piece_name(victim):6s} {how}-{seen:8s} by {reply.uci()} | opponent played {actual} ({took})")
        truth.push(move)
print(count, "events")

"""Examples of our avoidable piece losses of one kind from seat-detail's positions.
    PYTHONPATH=. python seat-examples.py seat-detail-1.json HOW COUNT [queen]
HOW: onto-seen (moved onto a square a piece in view before the move takes on), onto-revealed (taker in view only
after the move), onto-unseen, left-seen, left-unseen.
"""
import json, random, sys
from collections import Counter
from pathlib import Path
import chess
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
def kind(fen, uci):
    board = FowBoard(fen); white = board.turn
    move = chess.Move.from_uci(uci)
    before = observation(board, white)
    after = board.copy(); after.push(move)
    later = observation(after, white)
    best = None
    for reply in fow_moves(after):
        victim = after.piece_at(reply.to_square)
        if victim is None or victim.color != white:
            continue
        nxt = after.copy(); nxt.push(reply)
        gain = VALUE[victim.piece_type] - pywrap.capture_gain(nxt.fen())
        if best is None or gain > best[0]:
            best = (gain, reply, victim.piece_type)
    if best is None:
        return None
    gain, reply, victim = best
    seen = "seen" if before[reply.from_square] != "?" else "revealed" if later[reply.from_square] != "?" else "unseen"
    if reply.to_square == move.to_square:
        how = "onto"
    elif board.is_attacked_by(not white, reply.to_square):
        how = "left"
    else:
        how = "opened"
    in_check = board.is_attacked_by(not white, board.king(white))
    return f"{how}-{seen}", reply, victim, gain, in_check, before
data = json.loads(Path(sys.argv[1]).read_text())
want, count = sys.argv[2], int(sys.argv[3])
queen = len(sys.argv) > 4
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
tally = Counter(); checks = Counter(); picked = []
n = len(data["rows"])
for r in data["rows"]:
    if not lose(r["ours"], r["best"]):
        continue
    k = kind(r["fen"], r["move"])
    if k is None:
        continue
    tally[k[0]] += 1
    checks[k[0]] += k[4]
    if k[0] == want and (not queen or k[2] == chess.QUEEN):
        picked.append((r, k))
print({key: f"{1000 * c / n:.1f} ({checks[key]} of {c} while in check)" for key, c in sorted(tally.items())})
random.seed(3)
for r, k in random.sample(picked, min(count, len(picked))):
    mine, other = r.get("mine") or {}, r.get("other") or {}
    print(f"\n{r['team']} ply {r['ply']}: we play {r['move']} (net {r['ours'][1]}), the team played {r['played']} (net {r['theirs'][1]}); reply {k[1].uci()} takes a {chess.piece_name(k[2])}, gain {k[3]}; in check {k[4]}")
    print(f"   depth {r['stats']['depth']} on {r['stats']['used']} of {r['stats']['particles']} particles | our move: value {mine.get('v')} score {mine.get('q')} p_loss {mine.get('l')} | team's move: value {other.get('v')} score {other.get('q')} p_loss {other.get('l')}")
    print("   " + r["fen"])
    view = k[5]
    for rank in range(7, -1, -1):
        print("      " + view[rank * 8:rank * 8 + 8])

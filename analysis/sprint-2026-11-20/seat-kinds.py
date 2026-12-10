"""Breakdown of the pieces lost avoidably in seat-detail's positions: ours against the teams' own.
    PYTHONPATH=. python seat-kinds.py seat-detail-1.json [TEAM ...]     (teams: only those seats)
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import chess

from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
NAME = {chess.PAWN: "pawn", chess.KNIGHT: "minor", chess.BISHOP: "minor", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}

def kind(fen, uci):
    """How the piece is lost: (what was lost, how, whether its taker was in view, the mover)."""
    board = FowBoard(fen)
    white = board.turn
    move = chess.Move.from_uci(uci)
    mover = board.piece_at(move.from_square).piece_type
    took = board.piece_at(move.to_square)
    seen_before = observation(board, white)
    after = board.copy(); after.push(move)
    seen_after = observation(after, white)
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
    _, reply, victim = best
    taker_seen = "taker seen" if seen_before[reply.from_square] != "?" or seen_after[reply.from_square] != "?" else "taker unseen"
    if reply.to_square == move.to_square:
        how = "moved onto it by capturing" if took is not None else "moved onto it"
    elif board.is_attacked_by(not white, reply.to_square):
        guards_before = len(board.attackers(white, reply.to_square)); guards_after = len(after.attackers(white, reply.to_square))
        how = "was attacked, guard removed" if guards_after < guards_before else "was attacked, left there"
    else:
        how = "line opened onto it"
    return NAME[victim], how, taker_seen, NAME[mover]

data = json.loads(Path(sys.argv[1]).read_text())
teams = set(sys.argv[2:])
rows = [r for r in data["rows"] if not teams or r["team"] in teams]
n = len(rows)
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
tables = {"team": Counter(), "ours": Counter()}
depth = defaultdict(list)
for r in rows:
    for who, move, pair in (("team", r["played"], r["theirs"]), ("ours", r["move"], r["ours"])):
        if lose(pair, r["best"]):
            k = kind(r["fen"], move)
            if k is None:
                continue
            tables[who][k] += 1
            if who == "ours":
                depth[k[1], k[2]].append((r["stats"].get("depth"), r["stats"].get("particles"), (r.get("mine") or {}).get("v"), (r.get("mine") or {}).get("q")))
print(f"{n} positions{' in the seats of ' + ', '.join(sorted(teams)) if teams else ''}; avoidable piece losses per 1000 moves: team {1000 * sum(tables['team'].values()) / n:.1f}, ours {1000 * sum(tables['ours'].values()) / n:.1f}")
for title, index in (("what is lost", 0), ("how", 1), ("taker", 2), ("the piece moved", 3)):
    print(f" by {title}:")
    for key in sorted({k[index] for t in tables.values() for k in t}):
        a = sum(c for k, c in tables["team"].items() if k[index] == key); b = sum(c for k, c in tables["ours"].items() if k[index] == key)
        print(f"   {key:28s} team {1000 * a / n:5.1f} | ours {1000 * b / n:5.1f}")
print(" by how and taker:")
for key in sorted({(k[1], k[2]) for t in tables.values() for k in t}):
    a = sum(c for k, c in tables["team"].items() if (k[1], k[2]) == key); b = sum(c for k, c in tables["ours"].items() if (k[1], k[2]) == key)
    d = depth.get(key, [])
    deep = sorted(x[0] for x in d if x[0] is not None); big = sum(1 for x in d if (x[1] or 0) > 1000)
    print(f"   {key[0]:28s} {key[1]:13s} team {1000 * a / n:5.1f} | ours {1000 * b / n:5.1f} | our depth median {deep[len(deep) // 2] if deep else '-'}, {big} of {len(d)} with 1000+ particles")
print(" queen lost, by how and taker:")
for key in sorted({(k[1], k[2]) for t in tables.values() for k in t if k[0] == "queen"}):
    a = sum(c for k, c in tables["team"].items() if k[0] == "queen" and (k[1], k[2]) == key); b = sum(c for k, c in tables["ours"].items() if k[0] == "queen" and (k[1], k[2]) == key)
    print(f"   {key[0]:28s} {key[1]:13s} team {1000 * a / n:5.1f} | ours {1000 * b / n:5.1f}")

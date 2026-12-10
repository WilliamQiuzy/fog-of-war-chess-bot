"""Our ladder games of one version, split by who was first a piece up: the capture that did it, how the piece came
to be taken (moved onto the square, left standing after a new attack, line opened by the loser's own move), whether
the taker was in the loser's view when it chose, and whether any move would still have kept the piece.
    PYTHONPATH=. python first-piece.py VERSION [they|we]     (they: we lost the first piece; we: the opponent did)
"""
import collections, json, os, sys
from pathlib import Path
import chess
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves

ROOT = Path.home() / "fow-sprint"
PV = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
LONG = (chess.BISHOP, chess.ROOK, chess.QUEEN)
AVOIDABLE = 200  # a move that keeps this much more than the one played existed

def balance(board, white):
    return sum(PV[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.isalpha())

def first_up(series):
    """(frame, balance) from which one side stays at least a piece up for four frames, as in v7shape.py."""
    for t in range(len(series) - 4):
        if abs(series[t]) >= 3 and all(abs(x) >= 3 and (x > 0) == (series[t] > 0) for x in series[t:t + 4]):
            return t, series[t]
    return None

def judge(truth, move, white):
    """Net centipawns of a move on the true board: what it takes minus what the reply wins by captures."""
    victim = truth.piece_at(move.to_square)
    took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
    after = truth.copy(); after.push(move)
    king = after.king(white)
    if king is None or after.is_attacked_by(not white, king):
        return took - 1000
    return took - pywrap.capture_gain(after.fen())

def winnable(truth, white):
    """The loser's knights, bishops, rooks and queens that a capture would win right now (taker cheaper, or no guard)."""
    out = []
    for square, piece in truth.piece_map().items():
        if piece.color != white or piece.piece_type in (chess.PAWN, chess.KING):
            continue
        takers = truth.attackers(not white, square)
        if not takers:
            continue
        cheapest = min(VALUE[truth.piece_at(a).piece_type] or 10000 for a in takers)
        if cheapest < VALUE[piece.piece_type] or not truth.attackers(white, square):
            out.append(square)
    return out

def analyse(game, loser_white):
    frames = game["frames"]
    side = "white" if loser_white else "black"
    series = [balance(f["board"], loser_white) for f in frames]
    first = first_up(series)
    if first is None or first[1] > 0:
        return None
    t0 = first[0]
    truths = [FowBoard()]
    for f in frames[1:]:
        board = truths[-1].copy(); board.push(chess.Move.from_uci(f["move"])); truths.append(board)
    # The run of captures that ends in the lasting deficit, and the winner's first capture in it: the move the
    # loser made just before that one (its own capture, if it began the exchange) is where the piece went.
    start = t0
    while start - 1 >= 2 and series[start - 1] != series[start - 2]:
        start -= 1
    c = start if (start % 2 == 1) != loser_white else start + 1
    lost = series[c - 2] - series[t0]
    line = " ".join(frames[k]["move"] for k in range(c - 1, t0 + 1))
    reply = chess.Move.from_uci(frames[c]["move"])
    f, s = reply.from_square, reply.to_square
    decide, before_reply = truths[c - 2], truths[c - 1]
    victim, taker = before_reply.piece_at(s), before_reply.piece_at(f)
    mine = chess.Move.from_uci(frames[c - 1]["move"])
    view = frames[c - 2][side]
    seen = view[f] != "?"
    new_by = None
    if victim is None:
        how = "promotion" if reply.promotion else "en passant"
    elif mine.to_square == s:
        how = "onto, capturing" if decide.piece_at(s) is not None else "onto"
    elif f not in decide.attackers(not loser_white, s):
        how = "opened by own move"
    else:
        earlier = truths[c - 3] if c >= 3 else None
        stood = earlier is not None and earlier.piece_at(s) == victim and earlier.piece_at(f) == taker and f in earlier.attackers(not loser_white, s)
        if stood:
            guards_then, guards_now = len(decide.attackers(loser_white, s)), len(before_reply.attackers(loser_white, s))
            how = "standing attack, guard removed" if guards_now < guards_then else "standing attack, left"
        else:
            arrived = chess.Move.from_uci(frames[c - 2]["move"])
            new_by = "arrived" if arrived.to_square == f else "uncovered"
            how = "new attack, left"
    played = judge(decide, mine, loser_white)
    best = max(judge(decide, m, loser_white) for m in fow_moves(decide))
    avoidable = best - played >= AVOIDABLE
    king = decide.king(loser_white)
    in_check = king is not None and decide.is_attacked_by(not loser_white, king)
    targets = winnable(decide, loser_white)
    cause = None
    if not avoidable:
        cause = "in check" if in_check else "two or more attacked" if len(targets) >= 2 else "one attacked, no way out" if targets else "other"
    creator = chess.Move.from_uci(frames[c - 2]["move"])
    return {
        "ply": c, "t0": t0, "before": series[c - 2], "lost": lost, "line": line, "victim": victim.symbol().lower() if victim else "-",
        "taker": taker.symbol().lower(), "long": taker.piece_type in LONG, "seen": seen, "how": how, "new_by": new_by,
        "mine": mine.uci(), "reply": reply.uci(), "avoidable": avoidable, "played": played, "best": best, "cause": cause,
        "in_check": in_check, "targets": len(targets), "creator": creator.uci(), "creator_seen": view[creator.to_square] != "?",
        "creator_capture": truths[c - 3].piece_at(creator.to_square) is not None if c >= 3 else False,
    }

if __name__ == "__main__":
    version = int(sys.argv[1]); who = sys.argv[2] if len(sys.argv) > 2 else "they"
    summary = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
    info = {g["id"]: g for g in summary["games"]}
    rows = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != version:
            continue
        r = analyse(g, white if who == "they" else not white)
        if r is None:
            continue
        meta = info.get(path.stem, {})
        r.update(id=path.stem, opponent=meta.get("opponent", "?"), rating=meta.get("opponent_rating", 0), points=meta.get("points"))
        rows.append(r)
    rows.sort(key=lambda r: (r["how"], r["seen"], r["ply"]))
    for r in rows:
        kind = "long " if r["long"] else "short"
        tail = "avoidable (best %+d, played %+d)" % (r["best"], r["played"]) if r["avoidable"] else "NOT avoidable: %s (targets %d)" % (r["cause"], r["targets"])
        print(f"{r['id']} vs {r['opponent'][:14]:14s} {r['rating']:4.0f} pts {r['points']} | ply {r['ply']:3d} bal {r['before']:+d} lost {r['lost']} | {r['line']:34s}: "
              f"{r['taker']}x{r['victim']} {kind} taker {'seen  ' if r['seen'] else 'UNSEEN'} | {r['how']:30s} {r['new_by'] or '':9s} | {tail}"
              f" | their move before: {r['creator']}{' x' if r['creator_capture'] else ''} {'seen' if r['creator_seen'] else 'unseen'}")
    print(len(rows), "games")
    def table(title, key):
        count = collections.Counter(key(r) for r in rows)
        print(title + ": " + ", ".join(f"{k} {v}" for k, v in count.most_common()))
    table("how", lambda r: r["how"])
    table("how x taker in view", lambda r: (r["how"], "seen" if r["seen"] else "unseen"))
    table("taker in view", lambda r: "seen" if r["seen"] else "unseen")
    table("taker", lambda r: ("long" if r["long"] else "short") + " " + r["taker"])
    table("victim", lambda r: r["victim"])
    table("avoidable at the last move", lambda r: "yes" if r["avoidable"] else "no: " + r["cause"])
    table("phase", lambda r: "ply <30" if r["ply"] < 30 else "30-59" if r["ply"] < 60 else "60-89" if r["ply"] < 90 else "90+")
    table("balance before", lambda r: "ahead 2+" if r["before"] >= 2 else "level" if r["before"] >= -1 else "behind 2+")
    table("opponent", lambda r: "1900+" if r["rating"] >= 1900 else "1700-1899" if r["rating"] >= 1700 else "<1700")
    print("points from these games: %.1f / %d" % (sum(r["points"] or 0 for r in rows), len(rows)))

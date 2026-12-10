"""Root rules tried offline on seat-replay.py tables, with the judge that the capture search cannot fool: a
rule re-picks among the moves the king rule allows by score minus its own terms; the pick is judged one reply
ahead on the true board (material it gains, a promotion counted, less the most a single reply then nets; a
reply that leaves its own king to be taken does not count).  Per 1000 decisions, at level material and over
all: picks that leave a piece (300 cp) or a queen's worth (800), picks that win a piece, kings left.

Terms a rule may use: gp (the belief's expected material the reply wins, share of 1000 cp), gf (the same with
every particle counting alike), ga (share of particles with a piece's worth at stake), and what the mover
knows of its own move: queen, rook, minor, king, pawn (1 if that piece moves), capture, far (lands in the far
half), quiet (no capture).
    PYTHONPATH=. python rules.py SEAT.jsonl
One-off analysis script, not repository code.
"""
import json, random, sys
from multiprocessing import Pool

import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
RULES = [
    ("v9", lambda e, x: 0.0),
    ("gp 0.45", lambda e, x: 0.45 * e["gp"]),
    ("ga 0.3", lambda e, x: 0.3 * e["ga"]),
    ("ga 0.6", lambda e, x: 0.6 * e["ga"]),
    ("gf 0.45", lambda e, x: 0.45 * e["gf"]),
    ("gf 0.9", lambda e, x: 0.9 * e["gf"]),
    ("queen: gp 1", lambda e, x: 1.0 * e["gp"] * x["queen"]),
    ("queen: gp 3", lambda e, x: 3.0 * e["gp"] * x["queen"]),
    ("queen: ga 0.5", lambda e, x: 0.5 * e["ga"] * x["queen"]),
    ("queen: ga 1", lambda e, x: 1.0 * e["ga"] * x["queen"]),
    ("queen: ga 2", lambda e, x: 2.0 * e["ga"] * x["queen"]),
    ("queen: ga 4", lambda e, x: 4.0 * e["ga"] * x["queen"]),
    ("queen: gf 2", lambda e, x: 2.0 * e["gf"] * x["queen"]),
    ("queen quiet far 0.05", lambda e, x: 0.05 * x["queen"] * x["quiet"] * x["far"]),
    ("queen quiet far 0.15", lambda e, x: 0.15 * x["queen"] * x["quiet"] * x["far"]),
    ("queen far 0.15", lambda e, x: 0.15 * x["queen"] * x["far"]),
    ("queen quiet 0.03", lambda e, x: 0.03 * x["queen"] * x["quiet"]),
    ("queen quiet 0.08", lambda e, x: 0.08 * x["queen"] * x["quiet"]),
    ("queen: ga 2, others ga 0.3", lambda e, x: (2.0 * x["queen"] + 0.3 * (1 - x["queen"])) * e["ga"]),
    ("by value: ga times piece / 5", lambda e, x: e["ga"] * x["worth"] / 5.0),
]


def one(game):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves

    def material(board, white):
        return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    rows = []
    for d in game["decisions"]:
        table = d["table"]
        if d["chosen"] not in table or not table:
            continue
        least = min(e[2] for e in table.values())
        truth = FowBoard(d["fen"])
        white = truth.turn
        allowed = {}
        for uci, e in table.items():
            if e[2] > least + 1e-9:
                continue
            move = chess.Move.from_uci(uci)
            piece = truth.piece_at(move.from_square)
            if piece is None:
                continue
            kind = piece.piece_type
            capture = truth.piece_at(move.to_square) is not None
            rank = chess.square_rank(move.to_square) if white else 7 - chess.square_rank(move.to_square)
            allowed[uci] = ({"q": e[0], "gp": e[3], "gf": e[5] if len(e) > 5 else 0.0, "ga": e[6] if len(e) > 6 else 0.0},
                            {"queen": float(kind == chess.QUEEN), "rook": float(kind == chess.ROOK), "minor": float(kind in (chess.KNIGHT, chess.BISHOP)),
                             "king": float(kind == chess.KING), "pawn": float(kind == chess.PAWN), "capture": float(capture), "quiet": float(not capture),
                             "far": float(rank >= 4), "worth": VALUE[kind] / 100.0})
        if not allowed:
            continue
        cache = {}

        def look(uci):
            if uci not in cache:
                move = chess.Move.from_uci(uci)
                after = truth.copy(); after.push(move)
                king = after.king(white)
                gained = material(after, white) - material(truth, white)
                if king is None or after.is_attacked_by(not white, king):
                    cache[uci] = (gained - 1000, True)
                else:
                    best = 0
                    for reply in fow_moves(after):
                        nxt = after.copy(); nxt.push(reply)
                        their = nxt.king(not white)
                        if their is None or nxt.is_attacked_by(white, their):
                            continue
                        got = material(nxt, not white) - material(after, not white)
                        if got > best:
                            best = max(best, got - pywrap.capture_gain(nxt.fen()))
                    cache[uci] = (gained - best, False)
            return cache[uci]

        picks = []
        for _, term in RULES:
            m = max(allowed, key=lambda u: allowed[u][0]["q"] - term(*allowed[u]))
            net, king = look(m)
            picks.append((m, net, king))
        rows.append((abs(d["balance"]) <= 2 and not d["in_check"], picks))
    return rows


def stats(sample, k):
    n = max(1, len(sample))
    left = sum(r[1][k][1] <= -300 and not r[1][k][2] for r in sample)
    queen = sum(r[1][k][1] <= -800 and not r[1][k][2] for r in sample)
    won = sum(r[1][k][1] >= 300 for r in sample)
    king = sum(r[1][k][2] for r in sample)
    return 1000 * left / n, 1000 * queen / n, 1000 * won / n, 1000 * king / n


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(4) as pool:
        per_game = pool.map(one, games, chunksize=2)
    rows = [r for g in per_game for r in g]
    level = [r for r in rows if r[0]]
    print(f"== {games[0]['team']}: {len(games)} games, {len(rows)} decisions, {len(level)} at level material; per 1000 decisions")
    rng = random.Random(4)
    level_games = [[r for r in g if r[0]] for g in per_game]
    resamples = [[level_games[rng.randrange(len(level_games))] for _ in level_games] for _ in range(400)]
    resamples = [[r for g in pick for r in g] for pick in resamples]
    for k, (name, _) in enumerate(RULES):
        l, q, w, kg = stats(level, k)
        la, qa, wa, ka = stats(rows, k)
        changed = sum(r[1][k][0] != r[1][0][0] for r in rows) / max(1, len(rows))
        note = ""
        if k:
            net = sorted((stats(s, k)[2] - stats(s, k)[0]) - (stats(s, 0)[2] - stats(s, 0)[0]) for s in resamples)
            note = f" | level won-left against v9: {net[10]:+.1f} to {net[389]:+.1f} (better in {sum(x > 0 for x in net) / len(net):.0%})"
        print(f"   {name:30s} level: left {l:5.1f} (queen's worth {q:4.1f}) won {w:5.1f} king {kg:3.1f} | all: left {la:5.1f} ({qa:4.1f}) won {wa:5.1f} king {ka:3.1f} | changed {changed:5.1%}{note}")

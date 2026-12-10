"""grid-risk.py with a judge that cannot be fooled by the capture search: a pick "really leaves a piece" if the
king is left to be taken or some single reply wins 300 cp or more -- material the reply gains (a promotion
counted) less what the capture search then gives back, a reply that leaves its own king to be taken not
counted.  (The capture search by itself lets a king take a guarded piece and a pinned piece leave its king.)
Per weight on the belief's material at risk: picks that really leave a piece and picks that win one, per 1000,
at level material and over all decisions; an extra column for other root terms given as NAME=WEIGHT on the
table's columns is not here -- this file is about one term.
    PYTHONPATH=. python grid-clean.py SEAT.jsonl [WEIGHT,WEIGHT,...]
One-off analysis script, not repository code.
"""
import json, random, sys
from multiprocessing import Pool

import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
WEIGHTS = [float(w) for w in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 0.2, 0.45, 0.9, 1.5]


def one(game):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves

    def material(board, white):
        return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    def judge(board, move, white):
        after = board.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(board, white)
        if king is None or after.is_attacked_by(not white, king):
            return gained - 1000, after
        return gained - pywrap.capture_gain(after.fen()), after

    rows = []
    for d in game["decisions"]:
        if d["played"] not in d["table"] or d["chosen"] not in d["table"]:
            continue
        least = min(e[2] for e in d["table"].values())
        allowed = {m: e for m, e in d["table"].items() if e[2] <= least + 1e-9}
        truth = FowBoard(d["fen"])
        white = truth.turn
        cache = {}

        def look(uci):
            """(net centipawns of the move one reply ahead, king left to be taken)"""
            if uci not in cache:
                move = chess.Move.from_uci(uci)
                after = truth.copy(); after.push(move)
                king = after.king(white)
                gained = material(after, white) - material(truth, white)
                if king is None or after.is_attacked_by(not white, king):
                    cache[uci] = (gained - 1000, True)
                else:
                    replies = [judge(after, reply, not white)[0] for reply in fow_moves(after)]
                    cache[uci] = (gained - max([0] + replies), False)
            return cache[uci]

        picks = {}
        for weight in WEIGHTS:
            m = max(allowed, key=lambda u: allowed[u][0] - weight * allowed[u][3])
            net, king = look(m)
            picks[weight] = (m, net, king)
        net, king = look(d["played"])
        picks["played"] = (d["played"], net, king)
        rows.append({"level": abs(d["balance"]) <= 2 and not d["in_check"], "picks": picks, "played": d["played"]})
    return rows


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(3) as pool:
        per_game = pool.map(one, games, chunksize=2)
    rows = [r for g in per_game for r in g]
    print(f"== {games[0]['team']}: {len(games)} games, {len(rows)} decisions, {sum(r['level'] for r in rows)} at level material")

    def stats(sample, weight):
        n = max(1, len(sample))
        left = sum(r["picks"][weight][1] <= -300 and not r["picks"][weight][2] for r in sample)
        won = sum(r["picks"][weight][1] >= 300 for r in sample)
        king = sum(r["picks"][weight][2] for r in sample)
        return 1000 * left / n, 1000 * won / n, 1000 * king / n

    level = [r for r in rows if r["level"]]
    l, w, k = stats(level, "played")
    la, wa, ka = stats(rows, "played")
    print(f"   the moves really played: level leaves {l:5.1f}, wins {w:5.1f}, king {k:4.1f} | all leaves {la:5.1f}, wins {wa:5.1f}, king {ka:4.1f}")
    rng = random.Random(4)
    level_games = [[r for r in g if r["level"]] for g in per_game]
    for weight in WEIGHTS:
        level = [r for r in rows if r["level"]]
        l, w, k = stats(level, weight)
        la, wa, ka = stats(rows, weight)
        changed = sum(r["picks"][weight][0] != r["picks"][WEIGHTS[0]][0] for r in rows) / max(1, len(rows))
        note = ""
        if weight != WEIGHTS[0]:
            sims = []
            for _ in range(600):
                pick = [level_games[rng.randrange(len(level_games))] for _ in level_games]
                sample = [r for g in pick for r in g]
                a, b = stats(sample, weight), stats(sample, WEIGHTS[0])
                sims.append((a[0] - b[0], (a[1] - a[0]) - (b[1] - b[0])))
            lost = sorted(s[0] for s in sims); net = sorted(s[1] for s in sims)
            note = f" | level, against the first weight: left {lost[15]:+.1f} to {lost[584]:+.1f}; won minus left {net[15]:+.1f} to {net[584]:+.1f} (better in {sum(x > 0 for x in net) / len(net):.0%})"
        print(f"   weight {weight:4.2f}: level leaves {l:5.1f}, wins {w:5.1f}, king {k:4.1f} | all leaves {la:5.1f}, wins {wa:5.1f}, king {ka:4.1f} | changed {changed:.1%}{note}")

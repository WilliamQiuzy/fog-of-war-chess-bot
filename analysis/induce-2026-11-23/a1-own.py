"""What our own moves leave the opponent to get wrong.  For every decision of a seat replay (seat-replay.py
rows: the true position and the search's score of every move), and every move the king rule allows within
MARGIN of the best score, the induced-error model's expected points the opponent then gives away on the true
board (G), split into walking in / leaving a man attacked / the king, next to the network's own figure and
the clean one-reply judgement of the move itself, and the same expectation with a reply's cost taken from a
search of the true position.  Also what the real reply to the move played gave away.
    PYTHONPATH=. python a1-own.py SEAT.jsonl GAMES.jsonl MODEL.json OUT.jsonl [MARGIN]
One-off analysis code, not repository code."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

ROOT = Path.home() / "fow-sprint"
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
NET = None
DEPTH = 3


def one(job):
    global NET
    row, moves, model, margin = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    import induce
    if NET is None:
        NET = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    by_ply = {d["ply"]: d for d in row["decisions"]}

    def material(board, side):
        return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())

    def judge(truth, move, white):
        after = truth.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(truth, white)
        if king is None or after.is_attacked_by(not white, king):
            return gained - 1000
        best = 0
        for reply in fow_moves(after):
            nxt = after.copy(); nxt.push(reply)
            their = nxt.king(not white)
            if their is None or nxt.is_attacked_by(white, their):
                continue
            got = material(nxt, not white) - material(after, not white)
            if got > best:
                best = max(best, got - pywrap.capture_gain(nxt.fen()))
        return gained - best

    def induced(board, know, move, t):
        """(rows of the opponent's replies after `move`, the reply moves), or None if the game is over."""
        white = board.turn
        after = board.copy(stack=False); after.push(move)
        if after.king(True) is None or after.king(False) is None:
            return None
        views = {True: observation(after, True), False: observation(after, False)}
        then = know.push(board, move, after, t, views)
        recs = induce.replies(after, then, views[not white], fow_moves, t + 1)
        if len(recs) < 2:
            return None
        scores = pywrap.opp_scores(after.fen(), NET, [induce.opp_class(not white, r) for r, _ in recs])
        rows = np.asarray([[s] + r for s, (_, r) in zip(scores, recs)], dtype=np.float64)
        # what a flagged reply gives away by a search of the true position: my value after it (DEPTH plies)
        # above my value after their best reply (DEPTH + 1 plies from their side), capped at a queen
        searched = np.zeros(len(recs))
        try:
            floor = -pywrap.debug_search(after.fen(), DEPTH + 1, 16, 2, 1)[0]
            for k, (r, rec) in enumerate(recs):
                if rec[1] <= 0:
                    continue
                nxt = after.copy(stack=False); nxt.push(r)
                their = nxt.king(not white)
                value = 10000 if their is None or nxt.is_attacked_by(white, their) else pywrap.debug_search(nxt.fen(), DEPTH, 16, 2, 1)[0]
                searched[k] = min(max(0, value - floor), 950) / 100.0
        except pywrap.SearchError:
            pass
        return rows, [r for r, _ in recs], searched

    board = FowBoard()
    know = induce.Knowledge.start(board)
    out = []
    for t, uci in enumerate(moves):
        if board.king(True) is None or board.king(False) is None:
            break
        move = chess.Move.from_uci(uci)
        d = by_ply.get(t)
        if d is not None and d["table"] and d["chosen"] in d["table"]:
            assert board.fen() == d["fen"], (row["id"], t)
            white = board.turn
            table = d["table"]
            least = min(e[2] for e in table.values())
            allowed = {u: e for u, e in table.items() if e[2] <= least + 1e-9}
            best = max(e[0] for e in allowed.values())
            near = {u for u, e in allowed.items() if e[0] >= best - margin} | {d["chosen"], d["played"]}
            per = {}
            realised = None
            for u in near:
                if u not in table:
                    continue
                m = chess.Move.from_uci(u)
                got = induced(board, know, m, t)
                if got is None:
                    continue
                rows, replies, searched = got
                p, p_net, cost, kind = induce.probabilities(rows, model["scale"], model["weights"]), induce.probabilities(rows), induce.cost(rows), rows[:, 4]
                per[u] = [table[u][0], float((p * cost).sum()), float((p_net * cost).sum()), float((p * cost * (kind == 1)).sum()),
                          float((p * cost * (kind == 2)).sum()), float((p * cost * (rows[:, 11] > 0)).sum()), judge(board, m, white),
                          d["truth"].get(u, [None, None, None, None])[2], float((p * searched).sum()), float((p_net * searched).sum()),
                          float((p * searched * (kind == 1)).sum()), float((p * searched * (kind == 2)).sum())]
                if u == d["played"] and t + 1 < len(moves):
                    reply = chess.Move.from_uci(moves[t + 1])
                    for k, r in enumerate(replies):
                        if r.from_square == reply.from_square and r.to_square == reply.to_square:
                            realised = [float(cost[k]), int(kind[k]), int(rows[k, 5]), float(searched[k])]
            out.append({"ply": t, "balance": d["balance"], "in_check": d["in_check"], "chosen": d["chosen"], "played": d["played"], "moves": per, "realised": realised})
        after = board.copy(stack=False)
        after.push(move)
        if after.king(True) is None or after.king(False) is None:
            break
        know = know.push(board, move, after, t, {True: observation(after, True), False: observation(after, False)})
        board = after
    return {"id": row["id"], "opponent": row["opponent"], "decisions": out}


if __name__ == "__main__":
    seat, source, model, out = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4])
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    moves = {}
    for line in source.open():
        g = json.loads(line)
        moves[g["id"]] = g["moves"]
    jobs = [(row, moves[row["id"]], model, margin) for row in map(json.loads, seat.open()) if row["id"] in moves]
    print(len(jobs), "games", flush=True)
    with Pool(int(os.environ.get("WORKERS", 3))) as pool, out.open("w") as sink:
        for n, result in enumerate(pool.imap_unordered(one, jobs)):
            sink.write(json.dumps(result) + "\n")
            if n % 20 == 0:
                print(n, flush=True)

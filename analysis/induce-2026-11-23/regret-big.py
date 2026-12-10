"""The large regrets of regret.py looked at one by one: at each decision at level material that cost 0.3 or more
of value on the true board, what the best move was (a capture that wins material? of a man the mover could see
was free?), what the move played did, and what the material balance did over the next plies.
    PYTHONPATH=. python regret-big.py REGRET.jsonl SOURCE [THRESHOLD]      SOURCE: own, or an extract.py file
One-off analysis code."""
import glob, json, math, os, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
THRESHOLD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3


def squash(cp):
    return math.tanh(max(-3000.0, min(3000.0, cp)) / 600.0)


def one(job):
    game, moves = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    import induce
    wanted = {r[0]: r for r in game["rows"] if abs(r[2]) <= 2 and r[3] >= THRESHOLD}
    lead_at = {r[0]: r[2] for r in game["rows"]}
    out = []
    board = FowBoard()
    for t, uci in enumerate(moves):
        if board.king(True) is None or board.king(False) is None:
            break
        move = chess.Move.from_uci(uci)
        if t in wanted:
            row = wanted[t]
            white = board.turn
            view = observation(board, white)
            best, best_move = -2.0, None
            for r in fow_moves(board):
                after = board.copy(stack=False); after.push(r)
                if after.king(not white) is None:
                    value = 1.0
                else:
                    try:
                        value = squash(-pywrap.debug_search(after.fen(), 4, 16, 2, 1)[0])
                    except pywrap.SearchError:
                        continue
                if value > best:
                    best, best_move = value, r
            victim = board.piece_at(best_move.to_square)
            what = "quiet"
            detail = ""
            if victim is not None:
                if victim.piece_type == chess.KING:
                    what = "takes the king"
                else:
                    guards = list(board.attackers(not white, best_move.to_square))
                    seen_guards = [g for g in guards if view[g] != "?"]
                    capturer = board.piece_at(best_move.from_square)
                    net = induce.WORTH[victim.piece_type] - (induce.WORTH[capturer.piece_type] if guards else 0)
                    what = "capture winning 2+" if net >= 2 else "capture, other"
                    detail = "free" if not guards else ("guard in view" if seen_guards else "guard hidden")
            played_victim = board.piece_at(move.to_square)
            same_target = played_victim is not None and victim is not None and move.to_square == best_move.to_square
            later = {k: lead_at.get(t + k) for k in (2, 4, 6)}
            out.append({"team": bool(row[1]), "ply": t, "regret": row[3], "kind": row[5], "status": row[6], "best": what, "detail": detail,
                        "played_capture": played_victim is not None, "same_target": same_target, "lead": row[2], "later": later})
        board.push(move)
    return out


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    moves = {}
    if sys.argv[2] == "own":
        for path in glob.glob(str(ROOT / "data/ladder/games/*.json")):
            g = json.load(open(path))
            moves[g["id"]] = [f["move"] for f in g["frames"][1:]]
    else:
        for line in open(sys.argv[2]):
            g = json.loads(line)
            moves[g["id"]] = g["moves"]
    jobs = [(g, moves[g["id"]]) for g in games if g["id"] in moves]
    with Pool(int(os.environ.get("WORKERS", 2))) as pool:
        found = [x for part in pool.imap_unordered(one, jobs) for x in part]
    decisions = {True: 0, False: 0}
    for g in games:
        for r in g["rows"]:
            if abs(r[2]) <= 2:
                decisions[bool(r[1])] += 1
    KINDS = ("keeps its men", "walks in", "leaves a man attacked", "loses a man otherwise")
    for who in (True, False):
        rows = [x for x in found if x["team"] == who]
        n = max(1, decisions[who])
        print(f"{'the team' if who else 'its opponents'}: {len(rows)} decisions costing {THRESHOLD}+ in {n} at level material ({1000 * len(rows) / n:.1f} per 1000)")
        table = defaultdict(list)
        for x in rows:
            table[(KINDS[x["kind"]], x["best"] + (" (" + x["detail"] + ")" if x["detail"] else ""))].append(x)
        for key, xs in sorted(table.items(), key=lambda kv: -len(kv[1])):
            drop = [x["later"][2] - x["lead"] for x in xs if x["later"][2] is not None]
            drop4 = [x["later"][4] - x["lead"] for x in xs if x["later"][4] is not None]
            lost = sum(d <= -2 for d in drop4) / max(1, len(drop4))
            won = sum(d >= 2 for d in drop4) / max(1, len(drop4))
            print(f"   played: {key[0]:24s} best was: {key[1]:36s} {1000 * len(xs) / n:5.1f} per 1000 (regret {sum(x['regret'] for x in xs) / len(xs):.2f}); "
                  f"four plies on: mover 2+ points down in {lost:.0%}, 2+ up in {won:.0%}, mean change {sum(drop4) / max(1, len(drop4)):+.2f} (n={len(drop4)})")

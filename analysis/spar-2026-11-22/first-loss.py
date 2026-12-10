"""How the first piece goes: in each game, the first capture after which one side is three points or more up
(pawn 1, knight and bishop 3, rook 5, queen 9), and what the losing side's move just before it was by the clean
one-move judge of leaves.py: a piece left that another move kept (avoidable), a piece nothing kept (lost
earlier), or a move the judge sees no loss in (the loss took more than one reply).  Also who wins the game.
    PYTHONPATH=. python first-loss.py ladder VERSION | match MATCH_DIR [...]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def scan(job):
    moves, labels, result = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
    fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)

    def material(board, white):
        return sum(fp.VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    def judge(board, move, white):
        after = board.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(board, white)
        if king is None or after.is_attacked_by(not white, king):
            return gained - 1000
        return gained - pywrap.capture_gain(after.fen())

    def points(board):
        return sum(POINTS[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())

    truth = FowBoard()
    history = []   # (white to move, judge of the move played, best judge, piece moved, was a capture)
    for t, uci in enumerate(moves):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        try:
            played = judge(truth, move, white)
            best = max(judge(truth, m, white) for m in fow_moves(truth))
        except Exception:  # noqa: BLE001
            played = best = None
        piece = truth.piece_at(move.from_square)
        victim = truth.piece_at(move.to_square)
        before = points(truth)
        fen_before = truth.fen()
        history.append((white, played, best, piece.piece_type if piece else None, truth.piece_at(move.to_square) is not None))
        truth.push(move)
        lead = points(truth)
        if abs(lead) >= 3 and truth.king(True) is not None and truth.king(False) is not None:
            # the lead has to stand after the other side's best single reply, or it is a trade in progress
            try:
                reply = pywrap.capture_gain(truth.fen())
            except Exception:  # noqa: BLE001
                reply = 0
            ahead_white = lead > 0
            if (white == ahead_white) and reply >= 250:
                continue
            loser = labels[1] if ahead_white else labels[0]
            winner = labels[0] if ahead_white else labels[1]
            mine = [h for h in history[:-1] if h[0] != ahead_white]
            last = mine[-1] if mine else None
            if last is None or last[1] is None:
                how = "unknown"
            elif last[1] <= -300 and last[2] - last[1] >= 200:
                how = "left a piece another move kept"
            elif last[1] <= -300:
                how = "nothing kept it"
            else:
                how = "judge saw no loss in the last move"
            score = result if ahead_white else 1 - result
            return {"loser": loser, "winner": winner, "how": how, "ply": t, "piece": last[3] if last else None,
                    "capture": bool(last[4]) if last else False, "winner_score": score,
                    "before": before if ahead_white else -before, "victim": victim.piece_type if victim else None, "taker": history[-1][3],
                    "played": last[1] if last else None, "best": last[2] if last else None, "fen": fen_before, "move": uci, "moves": moves[max(0, t - 6):t + 1]}
    return {"loser": None, "winner": None, "how": "nobody", "ply": len(moves), "labels": labels, "result": result}


if __name__ == "__main__":
    jobs = []
    if sys.argv[1] == "ladder":
        rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
        for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
            g = json.loads(path.read_text())
            white = g["white"] == "Preface"
            if (g["whiteVersion"] if white else g["blackVersion"]) != int(sys.argv[2]):
                continue
            band = "1850+" if rating.get(g["black"] if white else g["white"], 0) >= 1850 else "below 1850"
            names = ("we against " + band, "they, rated " + band)
            jobs.append(([f["move"] for f in g["frames"][1:]], names if white else names[::-1], {"1-0": 1.0, "0-1": 0.0}.get(g["result"], 0.5)))
    else:
        for folder in sys.argv[2:]:
            for path in sorted(Path(folder).glob("pair*.json")):
                d = json.loads(path.read_text())
                if d.get("failedSide"):
                    continue
                names = (Path(folder).name + " A", Path(folder).name + " B")
                jobs.append(([f["move"] for f in d["frames"][1:]], names if d["white"] == "A" else names[::-1], {"1-0": 1.0, "0-1": 0.0}.get(d["result"], 0.5)))
    with Pool(3) as pool:
        rows = pool.map(scan, jobs, chunksize=4)
    print(f"{len(rows)} games; nobody ever a piece up in {sum(r['how'] == 'nobody' for r in rows)}")
    for loser in sorted({r["loser"] for r in rows if r["loser"]}):
        sub = [r for r in rows if r["loser"] == loser]
        print(f"   {loser} loses the first piece in {len(sub)} games (the side ahead then scores {sum(r['winner_score'] for r in sub) / len(sub):.0%}), median ply {sorted(r['ply'] for r in sub)[len(sub) // 2]}")
        for how, n in collections.Counter(r["how"] for r in sub).most_common():
            part = [r for r in sub if r["how"] == how]
            pieces = collections.Counter(chess.piece_name(r["piece"]) if r["piece"] else "?" for r in part)
            print(f"      {how:36s} {n:3d} ({n / len(sub):.0%}) | its last move was a capture in {sum(r['capture'] for r in part)} | moved: " + " ".join(f"{p} {c}" for p, c in pieces.most_common()))
            print("         lead before the capture:", sorted(collections.Counter(r["before"] for r in part).items()), "| taken:", collections.Counter(chess.piece_name(r["victim"]) if r["victim"] else "none" for r in part).most_common(), "| by:", collections.Counter(chess.piece_name(r["taker"]) if r["taker"] else "?" for r in part).most_common())
            print("         judge of the loser's last move:", sorted(collections.Counter((r["played"] // 100 * 100) if r["played"] is not None else None for r in part).items(), key=str))
    import os
    if os.environ.get("DUMP"):
        json.dump([r for r in rows if r["how"] == "judge saw no loss in the last move"], open(os.environ["DUMP"], "w"))

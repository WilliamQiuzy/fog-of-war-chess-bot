"""Avoidable piece losses by the one-move judge on the true board, for both sides of real games: a move that
leaves 300 cp or more to be won when another legal move would have kept 200 cp more (so a pawn about to
promote, or a piece already lost, does not count against whoever is to move), at level material.  Then: does
the other side's reply win material (its own judge +300 or more)?
    PYTHONPATH=. python leaves.py ladder VERSION            our ladder games, by opponent strength
    PYTHONPATH=. python leaves.py team TEAM.jsonl MIN_VERSION MIN_OPPONENT_RATING [MAX_GAMES]
    PYTHONPATH=. python leaves.py match MATCH_DIR [...]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"


def scan(job):
    moves, labels = job   # labels: (label of White's moves, label of Black's moves)
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
    fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
    truth = FowBoard()
    rows = []

    def material(board, white):
        return sum(fp.VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    def judge(board, move, white):
        """As first-piece.py's judge, with a promotion counted as what it adds."""
        after = board.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(board, white)
        if king is None or after.is_attacked_by(not white, king):
            return gained - 1000
        return gained - pywrap.capture_gain(after.fen())

    for t, uci in enumerate(moves):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        balance = sum(fp.VALUE[p.piece_type] // 100 * (1 if p.color == white else -1) for p in truth.piece_map().values() if p.piece_type != chess.KING)
        row = None
        if abs(balance) <= 2 and truth.king(True) is not None and truth.king(False) is not None:
            try:
                played = judge(truth, move, white)
                best = max(judge(truth, m, white) for m in fow_moves(truth))
                row = (played, best)
            except Exception:  # noqa: BLE001
                row = None
        rows.append((white, row))
        truth.push(move)
    c = collections.Counter()
    for t, (white, row) in enumerate(rows):
        if row is None:
            continue
        who = (labels[0] if white else labels[1]) + (" | ply <30" if t < 30 else " | ply 30-59" if t < 60 else " | ply 60-89" if t < 90 else " | ply 90+")
        played, best = row
        c[(who, "moves")] += 1
        # ... and only if the other side then has a move that wins 300 or more by the same judge: the capture
        # search behind it lets a king take a guarded piece and a pinned piece leave its king, the judge of
        # a single move does not.
        if played <= -300 and best - played >= 200 and t + 1 < len(rows) and rows[t + 1][1] is not None and (rows[t + 1][1][1] >= 300 or played <= -900):
            c[(who, "left")] += 1
            c[(who, "king")] += played <= -900
            c[(who, "answered")] += 1
            c[(who, "taken")] += rows[t + 1][1][0] >= 300
        c[(who, "won")] += played >= 300
    return c


if __name__ == "__main__":
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    jobs = []
    if sys.argv[1] == "ladder":
        for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
            g = json.loads(path.read_text())
            white = g["white"] == "Preface"
            if (g["whiteVersion"] if white else g["blackVersion"]) != int(sys.argv[2]):
                continue
            band = "1850+" if rating.get(g["black"] if white else g["white"], 0) >= 1850 else "below 1850"
            names = ("we against " + band, "they, rated " + band)
            jobs.append(([f["move"] for f in g["frames"][1:]], names if white else names[::-1]))
    elif sys.argv[1] == "team":
        games = []
        for line in open(sys.argv[2]):
            g = json.loads(line)
            other = g["black"] if g["side"] == "white" else g["white"]
            if g[g["side"] + "Version"] >= int(sys.argv[3]) and g["tc"] == [180.0, 2.0] and rating.get(other, 0.0) >= float(sys.argv[4]) and len(g["moves"]) >= 20:
                games.append(g)
        random.Random(7).shuffle(games)
        for g in games[:int(sys.argv[5]) if len(sys.argv) > 5 else 100000]:
            names = (g[g["side"]], f"{g[g['side']]}'s opponents")
            jobs.append((g["moves"], names if g["side"] == "white" else names[::-1]))
    else:
        for folder in sys.argv[2:]:
            for path in sorted(Path(folder).glob("pair*.json")):
                d = json.loads(path.read_text())
                if d.get("failedSide"):
                    continue
                names = (Path(folder).name + " A", Path(folder).name + " B")
                jobs.append(([f["move"] for f in d["frames"][1:]], names if d["white"] == "A" else names[::-1]))
    total = collections.Counter()
    with Pool(3) as pool:
        for c in pool.imap_unordered(scan, jobs, chunksize=4):
            total.update(c)
    print(f"{len(jobs)} games")
    for who in sorted({k[0] for k in total}):
        moves, left, answered, taken = total[(who, "moves")], total[(who, "left")], total[(who, "answered")], total[(who, "taken")]
        print(f"   {who:28s} leaves a piece avoidably {1000 * left / max(1, moves):5.1f} per 1000 level moves ({left} of {moves}; king {total[(who, 'king')]}); "
              f"the reply wins material after {taken} of {answered} ({taken / max(1, answered):.0%}); wins a piece itself {1000 * total[(who, 'won')] / max(1, moves):5.1f} per 1000")

"""The moves actually played in a local match, judged on the true board one move ahead (first-piece.py's judge):
per 1000 moves of each bot, how many leave a piece to be won (300 cp or more), how many win one, how many
leave the king to be taken -- at level material (within 2) and over all moves.
    PYTHONPATH=. python piece-rate.py MATCH_DIR [...]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"


def one(path):
    from sprint.starter_rules import FowBoard
    spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
    fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
    d = json.loads(Path(path).read_text())
    if d.get("failedSide"):
        return collections.Counter()
    a_white = d["white"] == "A"
    c = collections.Counter()
    truth = FowBoard()
    for t, frame in enumerate(d["frames"][1:]):
        white = t % 2 == 0
        who = "A" if white == a_white else "B"
        move = chess.Move.from_uci(frame["move"])
        balance = fp.balance(d["frames"][t]["board"], white)
        try:
            judged = fp.judge(truth, move, white)
        except Exception:  # noqa: BLE001
            truth.push(move); continue
        for scope in (("all",) + (("level",) if abs(balance) <= 2 else ())):
            c[(who, scope, "moves")] += 1
            c[(who, scope, "king")] += judged <= -900 and judged > -2000 and truth.piece_at(move.to_square) is None and False
            c[(who, scope, "lost")] += -900 >= judged or judged <= -300
            c[(who, scope, "won")] += judged >= 300
        truth.push(move)
    return c


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        paths = sorted(str(p) for p in Path(folder).glob("pair*.json"))
        total = collections.Counter()
        with Pool(3) as pool:
            for c in pool.imap_unordered(one, paths, chunksize=4):
                total.update(c)
        print(f"== {Path(folder).name}: {len(paths)} games")
        for who in ("A", "B"):
            parts = []
            for scope in ("level", "all"):
                n = max(1, total[(who, scope, "moves")])
                parts.append(f"{scope}: piece left to be won {1000 * total[(who, scope, 'lost')] / n:5.1f}, piece won {1000 * total[(who, scope, 'won')] / n:5.1f} per 1000 of {n} moves")
            print(f"   {who}: " + " | ".join(parts))

"""What each side sees in our ladder games (version 7 on, level material, the position before the side's opponent
moves): squares seen, enemy pieces seen, enemy sliders seen, and the share of the enemy sliders' quiet moves
that end on a square the side sees (after the move).
    PYTHONPATH=. python vision-own.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, fow_moves, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
SLIDER = (chess.BISHOP, chess.ROOK, chess.QUEEN)
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c = Counter()
for path in sorted(glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json"))):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    truth = FowBoard()
    for t, frame in enumerate(d["frames"][1:]):
        move = chess.Move.from_uci(frame["move"])
        white = t % 2 == 0   # the side to move; the watcher is the other side
        balance = sum((WORTH.get(p.piece_type, 1 if p.piece_type == chess.PAWN else 0)) * (1 if p.color else -1) for p in truth.piece_map().values())
        if t >= 12 and t % 3 == 0 and abs(balance) <= 1 and truth.king(True) is not None and truth.king(False) is not None:
            watcher = not white
            who = (f"we watching {bucket}") if watcher == we_white else f"{bucket} watching us"
            view = observation(truth, watcher)
            c[(who, "n")] += 1
            c[(who, "squares seen")] += sum(ch != "?" for ch in view)
            enemy = [(sq, p) for sq, p in truth.piece_map().items() if p.color == white]
            c[(who, "enemy pieces")] += len(enemy)
            c[(who, "enemy pieces seen")] += sum(view[sq] != "?" for sq, _ in enemy)
            sliders = [(sq, p) for sq, p in enemy if p.piece_type in SLIDER]
            c[(who, "enemy sliders")] += len(sliders)
            c[(who, "enemy sliders seen")] += sum(view[sq] != "?" for sq, _ in sliders)
            own = [(sq, p) for sq, p in truth.piece_map().items() if p.color == watcher and p.piece_type in WORTH]
            c[(who, "own pieces")] += len(own)
            for m in fow_moves(truth):
                p = truth.piece_at(m.from_square)
                if p is None or p.piece_type not in SLIDER or truth.piece_at(m.to_square) is not None:
                    continue
                after = truth.copy()
                after.push(m)
                c[(who, "slider moves")] += 1
                c[(who, "slider moves seen")] += observation(after, watcher)[m.to_square] != "?"
                c[(who, "slider moves far")] += abs(chess.square_rank(m.to_square) - chess.square_rank(m.from_square)) + abs(chess.square_file(m.to_square) - chess.square_file(m.from_square)) >= 3
        truth.push(move)
for who in sorted({k[0] for k in c}):
    n = c[(who, "n")]
    print(f"{who:26s} {n:4d} positions | squares seen {c[(who, 'squares seen')] / n:5.1f} | enemy pieces seen {c[(who, 'enemy pieces seen')] / max(1, c[(who, 'enemy pieces')]):.0%} | "
          f"enemy sliders {c[(who, 'enemy sliders')] / n:.2f}, seen {c[(who, 'enemy sliders seen')] / max(1, c[(who, 'enemy sliders')]):.0%} | "
          f"their quiet slider moves {c[(who, 'slider moves')] / n:5.1f} a position, ending on a seen square {c[(who, 'slider moves seen')] / max(1, c[(who, 'slider moves')]):.0%}")

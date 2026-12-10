"""Loose pieces: per move, how many of a side's knights, bishops, rooks and queens stand unguarded, and how many
stand outside its own first three ranks unguarded — we against the teams, our ladder games from version 7 on.
    PYTHONPATH=. python loose.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c = Counter()
for path in glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    truth = FowBoard()
    for t, frame in enumerate(d["frames"][1:]):
        move = chess.Move.from_uci(frame["move"])
        truth.push(move)
        if t < 12 or truth.king(True) is None or truth.king(False) is None:
            continue
        material = {side: sum(WORTH.get(p.piece_type, 1 if p.piece_type == chess.PAWN else 0) for p in truth.piece_map().values() if p.color == side) for side in (True, False)}
        if abs(material[True] - material[False]) > 1:
            continue
        for side in (True, False):
            who = (f"we against {bucket}") if side == we_white else f"{bucket} against us"
            c[(who, "positions")] += 1
            for sq, p in truth.piece_map().items():
                if p.color != side or p.piece_type not in WORTH:
                    continue
                c[(who, "pieces")] += 1
                rank = chess.square_rank(sq) if side else 7 - chess.square_rank(sq)
                guarded = truth.is_attacked_by(side, sq)
                c[(who, "unguarded")] += not guarded
                c[(who, "unguarded " + chess.piece_symbol(p.piece_type))] += not guarded
                c[(who, "n " + chess.piece_symbol(p.piece_type))] += 1
                c[(who, "forward")] += rank >= 3
                c[(who, "forward unguarded")] += rank >= 3 and not guarded
                c[(who, "attacked unguarded")] += (not guarded) and truth.is_attacked_by(not side, sq)
for who in sorted({k[0] for k in c}):
    n, p = c[(who, "positions")], c[(who, "pieces")]
    by = ", ".join(f"{s} {c[(who, 'unguarded ' + s)] / max(1, c[(who, 'n ' + s)]):.0%}" for s in "nbrq")
    print(f"{who:26s} {n:5d} level positions | pieces {p / n:.2f} | unguarded {c[(who, 'unguarded')] / n:.2f} a position ({c[(who, 'unguarded')] / p:.0%}; {by}) | "
          f"beyond the third rank {c[(who, 'forward')] / n:.2f}, unguarded there {c[(who, 'forward unguarded')] / n:.2f} | unguarded and attacked {1000 * c[(who, 'attacked unguarded')] / n:.0f} per 1000")

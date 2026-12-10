"""Hidden winning attacks in a local match, by side: at level material, how often one is open to the side to move
(a quiet move to a square the other side will not see that newly attacks a knight, bishop, rook or queen it
would win), how often it is played, and how often the piece is then moved away or taken.
    PYTHONPATH=. python exposure-match.py MATCH [MATCH ...]
"""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, fow_moves, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def hidden_attacks(board, white):
    out = {}
    for move in fow_moves(board):
        mover = board.piece_at(move.from_square)
        if mover is None or board.piece_at(move.to_square) is not None:
            continue
        after = board.copy()
        after.push(move)
        if after.king(not white) is None or after.piece_at(move.to_square) is None:
            continue
        if observation(after, not white)[move.to_square] != "?":
            continue
        for target in after.attacks(move.to_square):
            piece = after.piece_at(target)
            if piece is None or piece.color == white or piece.piece_type not in WORTH:
                continue
            if target in board.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                continue
            if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target):
                out[move] = ("long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short", target)
                break
    return out


def one(path):
    g = json.loads(Path(path).read_text())
    a_white = g["white"] == "A"
    moves = [chess.Move.from_uci(f["move"]) for f in g["frames"][1:]]
    c = Counter()
    truth = FowBoard()
    for t, move in enumerate(moves):
        white = t % 2 == 0
        who = "A" if white == a_white else "B"
        balance = sum((WORTH.get(p.piece_type, 1 if p.piece_type == chess.PAWN else 0)) * (1 if p.color else -1) for p in truth.piece_map().values())
        if t >= 6 and abs(balance) <= 1 and truth.king(True) is not None and truth.king(False) is not None:
            options = hidden_attacks(truth, white)
            c[(who, "moves")] += 1
            for reach in ("short", "long"):
                some = [m for m, (kind, _) in options.items() if kind == reach]
                c[(who, reach, "open")] += bool(some)
                if move in some and t + 2 < len(moves):
                    target = options[move][1]
                    c[(who, reach, "played")] += 1
                    away = moves[t + 1].from_square == target
                    c[(who, reach, "away")] += away
                    c[(who, reach, "taken")] += (not away) and moves[t + 2].to_square == target
        truth.push(move)
    points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == a_white)
    c["games"] += 1
    c["points"] += points
    return c


if __name__ == "__main__":
    for name in sys.argv[1:]:
        paths = sorted((Path.home() / "fow-sprint/runs/arena-solve" / name).glob("pair*-a?.json"))
        total = Counter()
        with Pool(3) as pool:
            for c in pool.imap_unordered(one, paths, chunksize=4):
                total.update(c)
        if not total["games"]:
            continue
        print(f"== {name}: {total['games']} games, A scores {total['points'] / total['games']:.1%}")
        for who, label in (("A", "open to A (B exposed)"), ("B", "open to B (A exposed)")):
            m = max(1, total[(who, "moves")])
            parts = []
            for reach in ("short", "long"):
                n = total[(who, reach, "played")]
                parts.append(f"{reach}: open in {total[(who, reach, 'open')] / m:.1%} of {m} level positions, played {n}, piece moved away {total[(who, reach, 'away')]}, taken {total[(who, reach, 'taken')]}")
            print(f"   {label}: " + " | ".join(parts))

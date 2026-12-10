"""How active are the pieces?  Per level-material move, for the side to move: enemy pieces it attacks, its own
pieces that are attacked, attacked ones without a guard, its pieces beyond the middle, squares it sees in the far
half, and how far its king has walked — for us and our opponents in our ladder games, and for strong teams in
games against strong teams.
    PYTHONPATH=. python activity.py SEAT-SAMPLE.json ACTIVE.json MIN_VERSION
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

UNIT = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[2]).read_text()).items()}
floor = int(sys.argv[3])
acc = defaultdict(lambda: defaultdict(float))


def walk(moves, labels):
    """labels: (white's group, black's group); a group of None is not counted."""
    truth = FowBoard()
    for t, uci in enumerate(moves):
        white = t % 2 == 0
        group = labels[0 if white else 1]
        if group is not None and t >= 10:
            fen = truth.fen()
            balance = sum(UNIT[c.lower()] * (1 if c.isupper() == white else -1) for c in fen.split()[0] if c.isalpha())
            if -1 <= balance <= 1:
                a = acc[group]
                a["n"] += 1
                view = observation(truth, white)
                for square, piece in truth.piece_map().items():
                    rank = chess.square_rank(square) if white else 7 - chess.square_rank(square)
                    if piece.color == white:
                        if piece.piece_type not in (chess.PAWN, chess.KING):
                            a["pieces"] += 1
                            a["forward"] += rank >= 4
                            a["home"] += rank == 0
                            if truth.is_attacked_by(not white, square):
                                a["attacked"] += 1
                                a["loose"] += not truth.is_attacked_by(white, square)
                        if piece.piece_type == chess.KING:
                            a["king_rank"] += rank
                    elif piece.piece_type not in (chess.PAWN, chess.KING):
                        a["their_pieces"] += 1
                        if truth.is_attacked_by(white, square):
                            a["attacks"] += 1
                            a["attacks_seen"] += view[(7 - chess.square_rank(square)) * 8 + chess.square_file(square)] != "?"
                    if piece.color != white and piece.piece_type == chess.KING:
                        a["king_attackers"] += len(truth.attackers(white, square)) > 0
                a["sees_far"] += sum(view[(7 - (r if white else 7 - r)) * 8 + f] != "?" for r in range(4, 8) for f in range(8))
                move = chess.Move.from_uci(uci)
                victim = truth.piece_at(move.to_square)
                a["captures"] += victim is not None and victim.color != white
                mover = truth.piece_at(move.from_square)
                a["queen_moves"] += mover is not None and mover.piece_type == chess.QUEEN
                a["pawn_moves"] += mover is not None and mover.piece_type == chess.PAWN
                a["king_moves"] += mover is not None and mover.piece_type == chess.KING
        truth.push(chess.Move.from_uci(uci))


for path in glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < floor:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    mine, theirs = f"WE against {bucket}", f"THEY ({bucket}) against us"
    walk([frame["move"] for frame in d["frames"][1:]], (mine, theirs) if we_white else (theirs, mine))
for entry in json.loads(Path(sys.argv[1]).read_text()):
    moves, white, team, opponent = entry[0], entry[1], entry[2], entry[3] if len(entry) > 3 else None
    r = rating.get(opponent, 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    walk(moves, (f"strong team against {bucket}", None) if white else (None, f"strong team against {bucket}"))
for group in sorted(acc):
    a = acc[group]; n = a["n"]
    print(f"{group:32s} {int(n):5d} moves | attacks {a['attacks'] / n:.2f} enemy pieces (sees {a['attacks_seen'] / max(1, a['attacks']):.0%} of them) | own pieces attacked {a['attacked'] / n:.2f}, unguarded {a['loose'] / n:.2f}"
          f" | pieces forward {a['forward'] / a['pieces']:.0%}, on the first rank {a['home'] / a['pieces']:.0%} | sees {a['sees_far'] / n:.1f} far squares | king rank {a['king_rank'] / n:.2f}"
          f" | per 1000: captures {1000 * a['captures'] / n:.0f}, queen moves {1000 * a['queen_moves'] / n:.0f}, pawn moves {1000 * a['pawn_moves'] / n:.0f}, king moves {1000 * a['king_moves'] / n:.0f}, attacks the king {1000 * a['king_attackers'] / n:.0f}")

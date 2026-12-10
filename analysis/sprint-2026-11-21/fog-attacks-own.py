"""When a strong team moves a piece so that it newly attacks an enemy piece from the fog, did it SEE the target,
REMEMBER it (saw it on that square since it last moved, or lost a piece to it there), or neither?
    PYTHONPATH=. python fog-attacks.py SEAT-SAMPLE.json
"""
import json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
import glob
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
sample = []
for path in glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    moves = [frame["move"] for frame in d["frames"][1:]]
    sample.append([moves, we_white, f"WE against {bucket}"])
    sample.append([moves, not we_white, f"THEY ({bucket}) against us"])
count, moves_seen = Counter(), Counter()
answered = Counter()


def seen_squares(board, white):
    view = observation(board, white)
    return {sq for sq in range(64) if view[sq] != "?"}


for entry in sample:
    moves, team_white, group = entry[0], entry[1], entry[2]
    truth = FowBoard()
    # known[c]: squares holding a piece of colour (not c) that side c has seen there since that piece last moved
    known = {True: set(), False: set()}
    for t, uci in enumerate(moves):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        for side in (True, False):
            known[side] |= {sq for sq in seen_squares(truth, side) if truth.piece_at(sq) is not None and truth.piece_at(sq).color != side}
        if white == team_white and t >= 6:
            moves_seen[group] += 1
            before_view = seen_squares(truth, white)
            mover = truth.piece_at(move.from_square)
            after = truth.copy()
            after.push(move)
            if mover is not None and after.piece_at(move.to_square) is not None:
                victims_view = seen_squares(after, not white)
                hidden = move.to_square not in victims_view          # the victim's side does not see the attacker
                for target in after.attacks(move.to_square):
                    piece = after.piece_at(target)
                    if piece is None or piece.color == white or piece.piece_type not in WORTH:
                        continue
                    if target in truth.attacks(move.from_square) and truth.piece_at(move.from_square).piece_type != chess.PAWN:
                        continue   # it attacked the piece already
                    guarded = after.is_attacked_by(not white, target)
                    wins = WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not guarded
                    if not wins:
                        continue
                    how = "sees it" if target in before_view else "remembers it" if target in known[white] else "neither"
                    key = (group, "from the fog" if hidden else "in the open", how)
                    count[key] += 1
                    # what happened: was the piece still there one move later and taken?
                    if t + 2 < len(moves):
                        reply = chess.Move.from_uci(moves[t + 1])
                        nxt = chess.Move.from_uci(moves[t + 2])
                        stayed = reply.from_square != target
                        answered[key + ("taken next move" if stayed and nxt.to_square == target else "left but not taken" if stayed else "moved away",)] += 1
        # the moved piece is no longer known where it stood; a captured square is known to the side that lost the piece
        mover_colour = white
        known[not mover_colour].discard(move.from_square)
        victim = truth.piece_at(move.to_square)
        truth.push(move)
        if victim is not None:
            known[not mover_colour].add(move.to_square)   # they saw their piece vanish there
        else:
            known[not mover_colour].discard(move.to_square)
        known[mover_colour].discard(move.to_square)
        for side in (True, False):   # forget squares whose piece is gone
            known[side] = {sq for sq in known[side] if truth.piece_at(sq) is not None and truth.piece_at(sq).color != side}
for group in sorted(moves_seen):
    fog = sum(n for key, n in count.items() if key[0] == group and key[1] == "from the fog")
    taken = sum(v for k, v in answered.items() if k[0] == group and k[1] == "from the fog" and k[3] == "taken next move")
    left = sum(v for k, v in answered.items() if k[0] == group and k[1] == "from the fog" and k[3] == "left but not taken")
    known = sum(n for key, n in count.items() if key[0] == group and key[1] == "from the fog" and key[2] == "remembers it")
    print(f"{group:30s} {moves_seen[group]:5d} moves | new winning attacks from the fog {1000 * fog / moves_seen[group]:5.1f} per 1000 (on a remembered piece {1000 * known / moves_seen[group]:5.1f}) | then: piece taken next move {taken}, left there but not taken {left}, of {fog}")

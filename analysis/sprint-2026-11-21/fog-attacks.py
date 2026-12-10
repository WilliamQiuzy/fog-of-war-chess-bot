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
sample = json.loads(Path(sys.argv[1]).read_text())
count, moves_seen = Counter(), 0
answered = Counter()


def seen_squares(board, white):
    view = observation(board, white)
    return {sq for sq in range(64) if view[sq] != "?"}


for entry in sample:
    moves, team_white = entry[0], entry[1]
    truth = FowBoard()
    # known[c]: squares holding a piece of colour (not c) that side c has seen there since that piece last moved
    known = {True: set(), False: set()}
    for t, uci in enumerate(moves):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        for side in (True, False):
            known[side] |= {sq for sq in seen_squares(truth, side) if truth.piece_at(sq) is not None and truth.piece_at(sq).color != side}
        if white == team_white and t >= 6:
            moves_seen += 1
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
                    key = ("from the fog" if hidden else "in the open", how)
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
print(f"{moves_seen} moves by strong teams")
for key, n in sorted(count.items()):
    outcomes = {k[2]: v for k, v in answered.items() if k[:2] == key}
    total = max(1, sum(outcomes.values()))
    print(f"   new winning attack {key[0]:13s} on a piece the mover {key[1]:13s}: {1000 * n / moves_seen:5.1f} per 1000 moves | " + ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(outcomes.items())))

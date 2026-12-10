"""Classify the large errors (Stockfish win-probability loss >= THRESH) of each side by material band and by
whether the refutation was in the mover's view.  Input: sfjudge.py output for our ladder games.

kinds:
  king          the move itself leaves the mover's king to be taken (game over)
  hang-seen     Stockfish's best reply captures a piece (knight or better) / promotes, with a piece the mover had
                in view before moving
  hang-unseen   the same with a piece outside the mover's view
  miss-capture  Stockfish's own best move here was a capture of a knight-or-better (always a piece in view), not played
  check-seen / check-unseen   best reply gives check (no capture) from a seen / unseen piece
  other
Usage: python sf_errors.py FILE.jsonl [THRESH=0.15]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import chess

import fastobs
from sfjudge_read import band, wp, BANDS
from sprint.starter_rules import FowBoard

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def classify(board: chess.Board, move: chess.Move, best_here: str | None, best_reply: str | None, view: str):
    mover = board.turn
    if best_here and best_here != move.uci():
        b = chess.Move.from_uci(best_here)
        victim = board.piece_at(b.to_square)
        if victim is not None and victim.color != mover and VAL[victim.piece_type] >= 3:
            # was the played move also a capture of at least that much?  then it is not a miss
            mine = board.piece_at(move.to_square)
            if mine is None or VAL[mine.piece_type] < VAL[victim.piece_type]:
                first = 'miss-capture'
            else:
                first = None
        else:
            first = None
    else:
        first = None
    after = board.copy(stack=False)
    after.push(move)
    if best_reply:
        r = chess.Move.from_uci(best_reply)
        seen = view[r.from_square] != '?'
        victim = after.piece_at(r.to_square)
        if (victim is not None and victim.color == mover and VAL[victim.piece_type] >= 3) or r.promotion:
            return 'hang-seen' if seen else 'hang-unseen'
        if after.gives_check(r) if r in after.pseudo_legal_moves else False:
            return first or ('check-seen' if seen else 'check-unseen')
    return first or 'other'


def main():
    path = sys.argv[1]
    thresh = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    counts = {True: defaultdict(Counter), False: defaultdict(Counter)}
    moves_n = {True: Counter(), False: Counter()}
    lost_points = {True: defaultdict(float), False: defaultdict(float)}
    examples = []
    for line in open(path):
        g = json.loads(line)
        cps, bests, mats, moves = g['cp'], g['best'], g['mat'], g['moves']
        board = FowBoard()
        n = len(moves)
        for i, uci in enumerate(moves):
            move = chess.Move.from_uci(uci)
            white = board.turn
            ours = white == g['we_white']
            mat = mats[i] if white else -mats[i]
            bd = band(mat)
            if cps[i] is not None:
                moves_n[ours][bd] += 1
                after = cps[i + 1] if i + 1 < n else None
                if after is None:
                    if i == n - 1 and g['reason'] == 'King capturable':
                        counts[ours][bd]['king'] += 1
                        lost_points[ours][bd] += wp(cps[i])
                else:
                    loss = wp(cps[i]) - (1.0 - wp(after))
                    if loss >= thresh:
                        view = fastobs.observation_fast(board, white)
                        kind = classify(board, move, bests[i], bests[i + 1], view)
                        counts[ours][bd][kind] += 1
                        lost_points[ours][bd] += loss
                        if ours and bd in ('ahead 2-4', 'ahead 5+') and len(examples) < 400:
                            examples.append((g['id'], i, uci, bests[i], bests[i + 1], kind, round(loss, 2), cps[i], -after, g['opp']))
            board.push(move)
    kinds = ['king', 'hang-seen', 'hang-unseen', 'miss-capture', 'check-seen', 'check-unseen', 'other']
    print(f"large errors (win-probability loss >= {thresh}) per 1000 moves, by the mover's material band")
    for bd in BANDS:
        for ours in (True, False):
            n = moves_n[ours][bd]
            c = counts[ours][bd]
            total = sum(c.values())
            cells = '  '.join(f"{k} {1000 * c[k] / max(1, n):5.1f}" for k in kinds)
            print(f"{bd:11s} {'US  ' if ours else 'THEM'} n={n:5d} total {1000 * total / max(1, n):6.1f} | {cells} | wp lost in them per 100 moves {100 * lost_points[ours][bd] / max(1, n):.2f}")
    json.dump(examples, open(path.replace('.jsonl', '.ahead-errors.json'), 'w'))
    print(Counter(e[5] for e in examples))


if __name__ == '__main__':
    main()

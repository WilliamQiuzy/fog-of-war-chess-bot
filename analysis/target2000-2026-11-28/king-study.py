#!/usr/bin/env python3
"""Why some teams are hardly ever checked from the fog: where their king stands, what they see around it, what the other side knows.

    PYTHONPATH=~/fow-sprint/repo python king-study.py [SINCE=2026-11-10] [MIN_RATING=1700] [FIRST_PLY=12] [LAST_PLY=80]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules.  Every
position from FIRST_PLY to LAST_PLY is looked at from the side that has just moved ("the
defender"; the other side is to move):

  checks open     moves of the other side's queen, rooks, bishops and knights that would attack
                  the defender's king (discovered checks and pawn checks are left out)
  hidden          of those, the ones landing on a square the defender does not see
  taken           the move then played is one of the hidden ones
  king seen       the other side sees the defender's king
  lines seen      share of the squares a queen or knight would check from that the defender sees
  king            on its back rank / has moved / stands on the g- or c-file side squares of a castled king

Per team as defender, with at least MIN_POSITIONS positions.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-10"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
FIRST = int(sys.argv[3]) if len(sys.argv) > 3 else 12
LAST = int(sys.argv[4]) if len(sys.argv) > 4 else 80
MIN_POSITIONS = 8000
CASTLED = {chess.G1, chess.H1, chess.C1, chess.B1, chess.G8, chess.H8, chess.C8, chess.B8}


def check_squares(board: chess.Board, king: int) -> tuple[int, int, int]:
    """Bitboards of the squares from which a bishop, a rook and a knight would attack `king` on this board."""
    occupied = board.occupied
    diagonal = chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied]
    straight = (chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied] |
                chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied])
    return diagonal, straight, chess.BB_KNIGHT_ATTACKS[king]


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    tally = defaultdict(lambda: defaultdict(float))
    games = 0
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] < SINCE or rating.get(g["white"], 0) < FLOOR or rating.get(g["black"], 0) < FLOOR:
                    continue
                moves = [chess.Move.from_uci(u) for u in g["moves"]]
                truth = FowBoard()
                games += 1
                king_moves = {True: 0, False: 0}
                for ply, move in enumerate(moves):
                    mover = truth.turn
                    if truth.piece_type_at(move.from_square) == chess.KING:
                        king_moves[mover] += 1
                    truth.push(move)
                    if not FIRST <= ply + 1 <= LAST:
                        continue
                    defender = mover                     # it has just moved; the other side is to move
                    king = truth.king(defender)
                    if king is None or truth.king(not defender) is None:
                        break
                    s = tally[g["white"] if defender else g["black"]]
                    mine = observation(truth, defender)
                    theirs = observation(truth, not defender)
                    diagonal, straight, knight = check_squares(truth, king)
                    own = truth.occupied_co[not defender]
                    hidden = seen = 0
                    hidden_targets = set()
                    for piece_type, squares in ((chess.BISHOP, diagonal), (chess.ROOK, straight), (chess.QUEEN, diagonal | straight),
                                                (chess.KNIGHT, knight)):
                        for origin in truth.pieces(piece_type, not defender):
                            if truth.attacks_mask(origin) & chess.BB_SQUARES[king]:
                                continue                  # it gives check already: nothing new to land on
                            for target in chess.scan_forward(truth.attacks_mask(origin) & squares & ~own):
                                if mine[target] == "?":
                                    hidden += 1
                                    hidden_targets.add((origin, target))
                                else:
                                    seen += 1
                    lines = diagonal | straight | knight
                    total = chess.popcount(lines)
                    watched = sum(mine[sq] != "?" for sq in chess.scan_forward(lines))
                    s["positions"] += 1
                    s["hidden"] += hidden
                    s["seen"] += seen
                    s["any_hidden"] += hidden > 0
                    s["king_seen"] += theirs[king] != "?"
                    s["lines"] += total
                    s["watched"] += watched
                    s["back_rank"] += chess.square_rank(king) == (0 if defender else 7)
                    s["castled"] += king in CASTLED
                    s["king_moved"] += king_moves[defender] > 0
                    s["king_moves"] += king_moves[defender]
                    if ply + 1 < len(moves):
                        reply = moves[ply + 1]
                        s["taken"] += (reply.from_square, reply.to_square) in hidden_targets
                        s["taken_seen_king"] += (reply.from_square, reply.to_square) in hidden_targets and theirs[king] != "?"
                        s["any_hidden_king_seen"] += hidden > 0 and theirs[king] != "?"
    print(f"{games} games since {SINCE} between {FLOOR:.0f}+ teams, plies {FIRST}-{LAST}; per team as the side whose king it is")
    print("team                 positions | hidden checks open: mean, any | taken when open | king seen by them | of the lines into the king it watches"
          " | king: back rank, castled squares, has moved, moves so far")
    for team in sorted((t for t in tally if tally[t]["positions"] >= MIN_POSITIONS), key=lambda t: -rating.get(t, 0)):
        s = tally[team]
        n = s["positions"]
        print(f"{team[:20]:20s} {int(n):8d}  |   {s['hidden'] / n:5.3f}   {s['any_hidden'] / n:5.1%}       |   {s['taken'] / max(s['any_hidden'], 1):5.1%}"
              f"        |   {s['king_seen'] / n:5.1%}         |   {s['watched'] / max(s['lines'], 1):5.1%} of {s['lines'] / n:4.1f}"
              f"                      |   {s['back_rank'] / n:5.1%}   {s['castled'] / n:5.1%}   {s['king_moved'] / n:5.1%}   {s['king_moves'] / n:4.2f}")


if __name__ == "__main__":
    main()

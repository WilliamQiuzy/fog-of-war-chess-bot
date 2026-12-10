"""What do the hidden checks a side faces look like?  (true boards; analysis only)

    python checks_faced.py archive <replays dir> <team id> <label> [games]
    python checks_faced.py files <A|B|team id> <label> <replay.json> [...]
"""
import glob
import gzip
import json
import sys
from collections import Counter

import chess

from sprint.starter_rules import FowBoard, observation

NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def scan(moves, white, tally):
    side = chess.WHITE if white else chess.BLACK
    board = FowBoard()
    for ply, uci in enumerate(moves):
        if board.turn == side:
            tally["moves"] += 1
            king = board.king(side)
            checkers = list(board.attackers(not side, king)) if king is not None else []
            if checkers:
                view = observation(board, side)
                hidden = all(view[s] == "?" for s in checkers)
                tally["checks_hidden" if hidden else "checks_visible"] += 1
                if hidden:
                    s = checkers[0]
                    rank = chess.square_rank(king) if white else 7 - chess.square_rank(king)
                    tally[f"by {NAMES[board.piece_type_at(s)]}"] += 1
                    tally[f"distance {min(chess.square_distance(s, king), 5)}{'+' if chess.square_distance(s, king) >= 5 else ''}"] += 1
                    tally[f"king rank {min(rank + 1, 4)}{'+' if rank >= 3 else ''}"] += 1
                    tally[f"phase {'opening (<30)' if ply < 30 else 'middle (30-69)' if ply < 70 else 'late (70+)'}"] += 1
                    line = "knight" if board.piece_type_at(s) == chess.KNIGHT else "pawn" if board.piece_type_at(s) == chess.PAWN else \
                        "file" if chess.square_file(s) == chess.square_file(king) else "rank" if chess.square_rank(s) == chess.square_rank(king) else "diagonal"
                    tally[f"along {line}"] += 1
                    # did the checker arrive with the last move, or did we walk the line open ourselves?
                    last = board.peek() if board.move_stack else None
                    tally["checker just moved" if last is not None and last.to_square == s else "line opened otherwise"] += 1
        board.push(chess.Move.from_uci(uci))


def main():
    mode = sys.argv[1]
    tally, games = Counter(), 0
    if mode == "archive":
        folder, team, label = sys.argv[2], sys.argv[3], sys.argv[4]
        limit = int(sys.argv[5]) if len(sys.argv) > 5 else 300
        for path in sorted(glob.glob(folder + "/compact-*.jsonl.gz")):
            with gzip.open(path, "rt") as lines:
                for line in lines:
                    record = json.loads(line)
                    if games < limit and team in (record.get("whitePlayerId"), record.get("blackPlayerId")) and record.get("moves"):
                        scan(record["moves"], record["whitePlayerId"] == team, tally)
                        games += 1
            if games >= limit:
                break
    else:
        who, label = sys.argv[2], sys.argv[3]
        for path in sys.argv[4:]:
            replay = json.load(open(path))
            white = replay["white"] == who if who in ("A", "B") else replay.get("whitePlayerId") == who
            scan([f["move"] for f in replay["frames"][1:]], white, tally)
            games += 1
    m, h = max(tally["moves"], 1), max(tally["checks_hidden"], 1)
    print(f"== {label}: {games} games, hidden checks faced {1000 * tally['checks_hidden'] / m:.1f} per 1000 moves ({tally['checks_hidden']}), visible {1000 * tally['checks_visible'] / m:.1f}")
    for prefix in ("by ", "along ", "distance ", "king rank ", "phase ", "checker just moved", "line opened"):
        parts = sorted((k, v) for k, v in tally.items() if k.startswith(prefix))
        print("   " + "  ".join(f"{k}: {1000 * v / m:.1f} ({v / h:.0%})" for k, v in parts))


if __name__ == "__main__":
    main()

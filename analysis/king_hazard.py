"""Per-move chance of losing the king, split by how: for ladder teams (archive) and for our own replays.

    python king_hazard.py archive <replays dir> <team id> <label> [games]
    python king_hazard.py files <A|B|team id> <label> <replay.json> [...]
"""
import glob
import gzip
import json
import sys

import chess

from sprint.arena.metrics import SideStats, replay_stats
from sprint.starter_rules import FowBoard, observation


def frames_from_moves(moves):
    board = FowBoard()
    frames = [{"white": observation(board, True), "black": observation(board, False), "move": None}]
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
        frames.append({"white": observation(board, True), "black": observation(board, False), "move": uci})
    return frames


def main():
    mode = sys.argv[1]
    total, games, points = SideStats(), 0, 0.0
    if mode == "archive":
        folder, team, label = sys.argv[2], sys.argv[3], sys.argv[4]
        limit = int(sys.argv[5]) if len(sys.argv) > 5 else 300
        for path in sorted(glob.glob(folder + "/compact-*.jsonl.gz")):
            with gzip.open(path, "rt") as lines:
                for line in lines:
                    record = json.loads(line)
                    if games >= limit or team not in (record.get("whitePlayerId"), record.get("blackPlayerId")) or not record.get("moves"):
                        continue
                    white = record["whitePlayerId"] == team
                    total += replay_stats({"frames": frames_from_moves(record["moves"])})["white" if white else "black"]
                    games += 1
                    points += 0.5 if record["result"] == "1/2-1/2" else float((record["result"] == "1-0") == white)
            if games >= limit:
                break
    else:
        who, label = sys.argv[2], sys.argv[3]
        for path in sys.argv[4:]:
            replay = json.load(open(path))
            if replay["result"] not in ("1-0", "0-1", "1/2-1/2"):
                continue
            white = replay["white"] == who if who in ("A", "B") else replay.get("whitePlayerId") == who
            total += replay_stats(replay)["white" if white else "black"]
            games += 1
            points += 0.5 if replay["result"] == "1/2-1/2" else float((replay["result"] == "1-0") == white)
    m = max(total.moves, 1)
    per = lambda n: 1000 * n / m
    lost = total.walked_in + total.failed_hidden + total.failed_visible
    print(f"{label:22s} games {games:4d} score {points / max(games, 1):.3f} | per 1000 own moves: king lost {per(lost):5.2f} = "
          f"walked in {per(total.walked_in):4.2f} + hidden check {per(total.failed_hidden):4.2f} + visible check {per(total.failed_visible):4.2f} | "
          f"hidden checks faced {per(total.in_check_hidden):5.1f} (failed {total.failed_hidden / max(total.in_check_hidden, 1):.0%}) "
          f"visible faced {per(total.in_check_visible):5.1f} (failed {total.failed_visible / max(total.in_check_visible, 1):.0%})")


if __name__ == "__main__":
    main()

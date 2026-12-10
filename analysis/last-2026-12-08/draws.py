"""Our drawn ladder games (v12..v14): who we drew with, the material balance at the end, and who was shuffling.

    PYTHONPATH=~/fow-sprint/repo python draws.py REPLAYS LEADERBOARD LISTING...

Moves only.  Scratch for the last-days look at cheap points (2026-12-08).
"""
import collections
import json
import sys
from pathlib import Path

import chess

from sprint.data.replay_store import _shard_paths, iter_shard_records

US = "<team-player-id>"
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
replays, board_file, listings = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), sys.argv[3:]
table = json.loads(board_file.read_text())
table = next(value for value in table.values() if isinstance(value, list)) if isinstance(table, dict) else table
rating = {row["id"]: row.get("rating") or 0 for row in table}
listed = {}
for name in listings:
    for game in json.loads(Path(name).expanduser().read_text()):
        listed[game["id"]] = game
moves = {}
for shard in _shard_paths(replays, "compact"):
    for record in iter_shard_records(shard):
        if record.get("id") in listed:
            moves[record["id"]] = record["moves"]
print(len(listed), "games listed,", len(moves), "with moves")
count = collections.Counter()
rows = []
for key, game in listed.items():
    white = game["whitePlayerId"] == US
    version = game["whiteVersion"] if white else game["blackVersion"]
    result = game["result"]
    points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == white)
    count[(version, game["reason"], points)] += 1
    if points != 0.5 or key not in moves:
        continue
    board = chess.Board()
    for uci in moves[key]:
        move = chess.Move.from_uci(uci)
        if move not in board.pseudo_legal_moves:
            break
        board.push(move)
    colour = chess.WHITE if white else chess.BLACK
    balance = sum(WORTH[piece.piece_type] * (1 if piece.color == colour else -1) for piece in board.piece_map().values())
    ours = moves[key][(0 if white else 1)::2][-6:]
    theirs = moves[key][(1 if white else 0)::2][-6:]
    opponent = game["blackPlayerId"] if white else game["whitePlayerId"]
    rows.append((version, "W" if white else "B", round(rating.get(opponent, 0)), game["black"] if white else game["white"],
                 game["reason"], len(moves[key]), balance, " ".join(ours), "|", " ".join(theirs), key))
for item in sorted(count.items(), key=lambda item: (item[0][0], -item[1])):
    print(item)
for row in sorted(rows):
    print(*row)
ahead = [row for row in rows if row[6] >= 2]
print(len(rows), "draws;", len(ahead), "with us 2+ pawns of material ahead at the end;", sum(row[2] < 1800 for row in ahead), "of those against teams under 1800;",
      sum(row[6] <= -2 for row in rows), "with us 2+ behind")

"""How far other opponents stay on the new table: archived games in which Black played the stored game's moves.

    PYTHONPATH=DIR python e5_hits.py REPLAYS DIR/sprint/bot/prepared.json

For every archived game that opens ... e7e5 as Black's first move: Black's turns are walked with the package's
own keys for as long as the key is in the table and the game's move is the table's.  Printed: by opponent
(Knight Vision or not) how many table moves were reached, i.e. how long a game against someone else would have
been played from the table had we sat there.  Scratch (2026-12-09).
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import chess

from sprint.bot.search_bot import trail_after, trail_at, trail_start
from sprint.starter_rules import FowBoard, observation

replays, table = Path(sys.argv[1]).expanduser(), json.loads(Path(sys.argv[2]).read_text())
depth = collections.defaultdict(collections.Counter)
example = {}
seen = set()
for shard in sorted(replays.glob("compact-*.jsonl.gz")):
    try:
        with gzip.open(shard, "rt") as lines:
            for line in lines:
                record = json.loads(line)
                moves = record.get("moves", [])
                if record.get("id") in seen or len(moves) < 4 or moves[1] != "e7e5" or record.get("createdAt", "") < "2026-11-25":
                    continue
                seen.add(record["id"])
                board, trail, followed = FowBoard(), trail_start(chess.BLACK), 0
                for uci in moves:
                    if board.turn == chess.BLACK:
                        key = trail_at(trail, observation(board, chess.BLACK))
                        entry = table.get(key.hex())
                        if entry is None or entry.get("move") != uci:
                            break
                        followed += 1
                        trail = trail_after(key, uci)
                    board.push(chess.Move.from_uci(uci))
                who = "Knight Vision" if record.get("whitePlayerId") == "knight-vision" else "others"
                depth[who][followed] += 1
                if who == "others" and followed >= 5:
                    example.setdefault(followed, []).append((record["id"], record.get("white"), record.get("black"), record["result"], len(moves)))
    except (EOFError, OSError, ValueError):
        continue
for who, counts in depth.items():
    print(who, sum(counts.values()), "games; table moves followed:", sorted(counts.items()))
for followed in sorted(example):
    print(followed, example[followed][:6])

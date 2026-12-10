"""Knight Vision's listed games: does it repeat its move when its whole history recurs, and the tree of its games.

    PYTHONPATH=~/fow-sprint/repo python kv_tree.py REPLAYS LISTING... [--tree COLOUR PREFIX_MOVES...]

Determinism: a decision's key is the mover's colour, every view it was shown and every move it played (as in
repeat-2026-11-23/hist-build.py).  --tree white c7c6 d7d5: Knight Vision as White, the games in which the other
side's own moves begin with the given moves; printed as a tree of the other side's moves with Knight Vision's
replies, games and the other side's points.  Scratch (2026-12-08).
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import chess

from sprint.data.replay_store import _shard_paths, iter_shard_records
from sprint.starter_rules import FowBoard, observation

KV = "knight-vision"
args = sys.argv[1:]
tree = None
if "--tree" in args:
    at = args.index("--tree")
    tree, args = args[at + 1:], args[:at]
replays, listings = Path(args[0]).expanduser(), args[1:]
listed = {}
for name in listings:
    for game in json.loads(Path(name).expanduser().read_text()):
        listed[game["id"]] = game
games = {}
for shard in _shard_paths(replays, "compact"):
    for record in iter_shard_records(shard):
        if record.get("id") in listed and record.get("result") in ("1-0", "0-1", "1/2-1/2"):
            games[record["id"]] = record


def keys(moves):
    """Per ply the mover's information-state key."""
    board = FowBoard()
    state = {True: b"white", False: b"black"}
    out = []
    for uci in moves:
        if board.king(True) is None or board.king(False) is None:
            break
        for side in (True, False):
            state[side] = hashlib.blake2b(state[side] + observation(board, side).encode(), digest_size=16).digest()
        mover = board.turn
        out.append(state[mover])
        state[mover] = hashlib.blake2b(state[mover] + uci.encode(), digest_size=16).digest()
        board.push(chess.Move.from_uci(uci))
    return out


if tree is None:
    seen = collections.defaultdict(list)  # (colour, key) -> [(ply, move)]
    for record in games.values():
        white = record["whitePlayerId"] == KV
        for ply, key in enumerate(keys(record["moves"])):
            if (ply % 2 == 0) == white:
                seen[(white, key)].append((ply, record["moves"][ply]))
    print(len(games), "games with moves of", len(listed), "listed")
    for white in (True, False):
        for low, high in ((0, 2), (2, 8), (8, 20), (20, 40), (40, 80), (80, 400)):
            total = recur = same_pairs = pairs = modal = 0
            for (colour, _), rows in seen.items():
                if colour != white or not low <= rows[0][0] < high:
                    continue
                total += len(rows)
                if len(rows) >= 2:
                    recur += len(rows)
                    count = collections.Counter(move for _, move in rows)
                    modal += count.most_common(1)[0][1]
                    pairs += len(rows) * (len(rows) - 1) // 2
                    same_pairs += sum(n * (n - 1) // 2 for n in count.values())
            if total:
                print(f"{'White' if white else 'Black'} ply {low:3d}-{high:3d}: {total:6d} decisions, {recur:5d} in a history seen 2+ times,"
                      f" same move in {same_pairs / max(pairs, 1):.3f} of pairs, modal share {modal / max(recur, 1):.3f}")
    for white in (True, False):
        first = collections.Counter(record["moves"][0 if white else 1] for record in games.values()
                                    if (record["whitePlayerId"] == KV) == white and len(record["moves"]) > 1)
        print("first move as", "White" if white else "Black", first.most_common(8))
else:
    white = tree[0].lower().startswith("w")
    prefix = tree[1:]
    depth = 9
    rows = []
    for record in games.values():
        if (record["whitePlayerId"] == KV) != white:
            continue
        moves = record["moves"]
        theirs = moves[(1 if white else 0)::2]
        if theirs[:len(prefix)] != prefix:
            continue
        points = 0.5 if record["result"] == "1/2-1/2" else float((record["result"] == "1-0") != white)
        other = record["black" if white else "white"]
        rows.append((moves, points, other, record["id"]))
    print(len(rows), "games;", sum(row[1] for row in rows), "points for the other side")
    node = collections.defaultdict(lambda: [0, 0.0, collections.Counter()])
    for moves, points, other, _ in rows:
        for cut in range(2, min(len(moves), 2 * depth) + 1, 2):
            entry = node[tuple(moves[:cut])]
            entry[0] += 1; entry[1] += points; entry[2][other] += 1
    for line, (count, points, who) in sorted(node.items()):
        if count >= 2 or len(line) <= 2 * len(prefix) + 2:
            print(f"{'  ' * (len(line) // 2 - 1)}{line[-2]} {line[-1]}  n={count} other side {points}/{count}  {dict(who.most_common(3))}")

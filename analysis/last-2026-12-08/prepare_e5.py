#!/usr/bin/env python3
"""Add to a package's prepared table the game that beats Knight Vision v37 as Black, behind a first-move-time window.

    PYTHONPATH=DIR python prepare_e5.py REPLAYS DIR/sprint/bot/prepared.json      (DIR: the unpacked, patched package)

The table is rewritten in place: every entry it has is kept, these are added.

- Black's first move (one key: our view is the same whatever White played): ``{"move": "e7e5", "wait": WAIT}``.
  It plays only when the bot sat idle for WAIT seconds before its first turn, which is Knight Vision's pace
  (its first move took 0.18–0.44 s in 347 of 348 games since 12-03; of our 331 Black games since then 24 fall
  in the window: Knight Vision 11, Magnus RLsen 7, three other teams 6).  Outside the window nothing changes.
- Our moves 2 to the end of the 87-ply game duck has won against it 13 times of 13 (1.d4 e5 2.dxe5 d6 3.Nf3 Nc6
  4.exd6 Bxd6 5.e4 Nge7 …; Knight Vision's replies were the same every time, from its second move on), each
  keyed by our whole history, so only a game that is that game from our seat follows it.  Moves only: the belief
  stays the engine's own.

Keys come from the package's own functions and rules.  Scratch for the last days (2026-12-09).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import chess

from sprint.bot.search_bot import trail_after, trail_at, trail_start
from sprint.starter_rules import FowBoard, observation

KNIGHT_VISION = "knight-vision"
OPENING = "d2d4 e7e5 d4e5 d7d6 g1f3 b8c6 e5d6 f8d6 e2e4 g8e7".split()  # the stored game begins so
PLIES = 87
COPIES = 10  # at least this many identical games in the archive, all won by Black
WAIT = [0.15, 0.60]  # seconds idle before our first turn: Knight Vision's first move (0.18–0.44) plus the arena's switching


def records(replays: Path):
    """Every readable game of the archive's compact shards."""
    for shard in sorted(replays.glob("compact-*.jsonl.gz")):
        try:
            with gzip.open(shard, "rt") as lines:
                for line in lines:
                    yield json.loads(line)
        except (EOFError, OSError, ValueError):  # a shard still being written ends early
            continue


def black_turns(moves: list[str]):
    """(own move number, key, board before the move, move) for each of Black's turns of the game."""
    board, trail, number = FowBoard(), trail_start(chess.BLACK), 0
    for uci in moves:
        if board.turn == chess.BLACK:
            number += 1
            key = trail_at(trail, observation(board, chess.BLACK))
            trail = trail_after(key, uci)
            yield number, key.hex(), board.copy(), uci
        board.push(chess.Move.from_uci(uci))


def main() -> int:
    replays, path = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    games = {}
    for record in records(replays):
        if (record.get("whitePlayerId") == KNIGHT_VISION and record.get("whiteVersion") == 37
                and record.get("moves", [])[:len(OPENING)] == OPENING and len(record["moves"]) == PLIES):
            games[record["id"]] = record
    lines = {tuple(record["moves"]) for record in games.values()}
    lost = [record["id"] for record in games.values() if record["result"] != "0-1"]
    if len(lines) != 1 or len(games) < COPIES or lost:
        raise SystemExit(f"expected {COPIES}+ copies of one game, all won by Black: {len(games)} games, {len(lines)} lines, not won {lost}")
    moves = list(lines.pop())
    table = json.loads(path.read_text())
    before = len(table)
    for number, key, board, uci in black_turns(moves):
        if chess.Move.from_uci(uci) not in board.legal_moves:
            raise SystemExit(f"move {number} {uci} is not a move of the stored game")
        entry = {"move": uci, "wait": WAIT} if number == 1 else {"move": uci}
        if key in table:
            raise SystemExit(f"the table has the key of move {number} already: {table[key]}")
        table[key] = entry
    path.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    print(f"{path}: {before} -> {len(table)} entries; the game: {len(games)} copies ({min(r['createdAt'][:10] for r in games.values())}"
          f" to {max(r['createdAt'][:10] for r in games.values())}), Black's teams {sorted({str(r.get('black')) for r in games.values()})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

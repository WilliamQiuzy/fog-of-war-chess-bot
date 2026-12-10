#!/usr/bin/env python3
"""Add White's prepared moves to the live v15 table (sprint/bot/prepared.json): a table-only change for v16.

    PYTHONPATH=DIR python build_prepared.py GAMES.pkl OUT.json     (DIR: the unpacked live v15 package)

GAMES.pkl is {id: game} with "moves", "white", "black", "whiteVersion", "blackVersion", "result".  The keys are
the package's own (trail_start / trail_at / trail_after) on the package's own rules; an entry is {"move": uci}.
The entries the table already has are kept as they are; a new key that is already there stops the run.

What goes in (ladder games of 2026-12-02..08, record: README.md here):
  1. White's first move d2d4.  v2-v11 played it (866 games, 63-67%); since the adviser (v12) the bot plays
     1.e4 and scores 37% against 1...c5 (35 games).  It is also the way into 2.
  2. Knight Vision v37 as Black, which repeats itself: after 1.d4 it answers 1...c5 nine times in ten and the
     game goes 2.d5 e6 3.Nc3 exd5 4.Nxd5 Nf6 5.Bg5, where White scored 33.5 of 36 (duck, Farsight, Ex
     Republics, Magnus RLsen, Greek Gift).  Ply by ply, among the games that have followed the table so far:
     the prefix's move, then the move with the best score for White in that state, if it is MIN_SCORE or more.
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

import chess

from sprint.bot.search_bot import PREPARED_FILE, trail_after, trail_at, trail_start
from sprint.starter_rules import FowBoard, observation

TARGET, TARGET_VERSION = "Knight Vision", 37
PREFIX = "d2d4 c7c5 d4d5 e7e6 b1c3 e6d5 c3d5 g8f6 c1g5".split()
MIN_SCORE = 0.75  # of the games that reached a state and played the move: below it the line ends there
POINTS = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


def white_keys(moves: list[str]) -> dict[int, str]:
    """{ply at which White is to move: the key of that turn}, for a game in which White played these moves."""
    board, trail, found = FowBoard(), trail_start(chess.WHITE), {}
    for ply, uci in enumerate(moves):
        if board.turn == chess.WHITE:
            key = trail_at(trail, observation(board, chess.WHITE))
            trail = trail_after(key, uci)
            found[ply] = key.hex()
        board.push(chess.Move.from_uci(uci))
    return found


def main() -> int:
    games, out = pickle.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2])
    table = json.loads(PREPARED_FILE.read_text())
    before = len(table)
    start = trail_at(trail_start(chess.WHITE), observation(FowBoard(), chess.WHITE)).hex()
    new: dict[str, str] = {start: PREFIX[0]}
    pool = []
    for game in games.values():
        moves = game.get("moves") or []
        if (game.get("black") == TARGET and game.get("blackVersion") == TARGET_VERSION and moves[:1] == PREFIX[:1]
                and game.get("result") in POINTS):
            pool.append((moves, white_keys(moves), POINTS[game["result"]]))
    alive, ply = pool, 0
    while alive:
        stats = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
        for moves, found, points in alive:
            cell = stats[found[ply]][moves[ply]]
            cell[0] += 1
            cell[1] += points
        chosen = {}
        for key, by_move in stats.items():
            if ply < len(PREFIX):
                move = PREFIX[ply] if PREFIX[ply] in by_move else None
            else:
                move = max(by_move, key=lambda uci: (by_move[uci][1] / by_move[uci][0], by_move[uci][0]))
                if by_move[move][1] / by_move[move][0] < MIN_SCORE:
                    print(f"  the line ends at ply {ply}: {dict(by_move)}")
                    move = None
            if move is not None:
                chosen[key] = move
                if new.setdefault(key, move) != move:
                    raise SystemExit(f"two moves for one key at ply {ply}")
        alive = [row for row in alive if chosen.get(row[1][ply]) == row[0][ply]]
        if alive and (ply <= 2 * len(PREFIX) or ply % 20 == 0):
            print(f"  ply {ply}: {len(alive)} games follow the table, White {sum(row[2] for row in alive)} points, {len(chosen)} states")
        alive = [row for row in alive if ply + 2 < len(row[0])]
        ply += 2
    for key, move in new.items():
        if key in table:
            raise SystemExit(f"the table already has {key}: {table[key]}")
        table[key] = {"move": move}
    whole = [moves for moves, found, _ in pool if all(new.get(found[at]) == moves[at] for at in found)]
    print(f"  {len(whole)} of {len(pool)} games after 1.d4 are in the table from the first move to the last:"
          f" {dict(collections.Counter(len(moves) for moves in whole))} (plies: games)")
    out.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    print(f"{out}: {len(table)} entries ({before} as before, {len(new)} new moves for White)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

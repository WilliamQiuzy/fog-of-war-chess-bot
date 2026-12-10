#!/usr/bin/env python3
"""Build lines.json for the v15 package: prepared moves keyed by the history of our own views at our turns.

    build_lines.py PACKAGE_DIR GAMES.pkl OUT.json

PACKAGE_DIR is an unpacked bot package (its starter/referee.py gives the views exactly as the arena sends them).
GAMES.pkl is {id: game} with "moves", "white", "black", "whiteVersion", "blackVersion", "result".

What goes in (all measured on ladder games of 2026-12-02..08, see the session's report):
  1. White's first move d2d4 (v2-v11 played it: 866 games, 64-67%; the adviser's 1.e4 scores 37% against 1...c5).
  2. Against Knight Vision v37 as Black, which is deterministic after the opening: after 1.d4 c5 2.d5 e6 3.Nc3
     exd5 4.Nxd5 Nf6 5.Bg5 White scored 15.5 of 16 (duck, Farsight, Magnus RLsen); every White move of the
     winning games, by the views White had.
  3. Against Knight Vision as White our own line was lost four times identically; where it first goes wrong on
     the true board (move 18) the prepared move is played instead.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pickle
import sys
from pathlib import Path

import chess

KEY_LENGTH = 20
TARGET, TARGET_VERSION = "Knight Vision", 37
WHITE_PREFIX = "d2d4 c7c5 d4d5 e7e6 b1c3 e6d5 c3d5 g8f6 c1g5".split()
OWN_BLACK_GAME, OWN_BLACK_PLY, OWN_BLACK_MOVE = "9m9ib8xx", 31, "f6g4"
MIN_SCORE = 0.75  # of the games that reached a state and played the move: below it the line ends there


def rules(package: Path):
    sys.path.insert(0, str(package / "starter"))
    sys.dont_write_bytecode = True
    import referee  # noqa: PLC0415 - the package's own copy
    return referee.FowBoard, referee.observation


def views(moves: list[str], side: chess.Color, FowBoard, observation) -> list[str]:
    """Our view of the board after 0, 1, 2, ... plies."""
    board = FowBoard()
    seen = [observation(board, side)]
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
        seen.append(observation(board, side))
    return seen


def keys(seen: list[str], side: chess.Color) -> dict[int, str]:
    """{ply at which we are to move: key of our views at our turns up to it}."""
    history, found = hashlib.sha1(), {}
    for ply in range(0 if side == chess.WHITE else 1, len(seen), 2):
        history.update(seen[ply].encode())
        found[ply] = history.hexdigest()[:KEY_LENGTH]
    return found


def main() -> int:
    package, games_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    FowBoard, observation = rules(package)
    games = pickle.loads(games_path.read_bytes())
    lines: dict[str, str] = {}
    notes: list[str] = []

    # 1. White's first move.
    start = keys(views([], chess.WHITE, FowBoard, observation), chess.WHITE)[0]
    lines[start] = "d2d4"

    # 2. Knight Vision as Black.  Ply by ply, among the games that have followed the table so far: the prefix's
    #    move, then the move with the best score for White in this state, if that is MIN_SCORE or more.
    pool = []
    for game in games.values():
        if game.get("black") != TARGET or game.get("blackVersion") != TARGET_VERSION or not game.get("moves"):
            continue
        if game["moves"][0] != WHITE_PREFIX[0]:
            continue
        points = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}.get(game["result"])
        if points is None:
            continue
        moves = game["moves"]
        pool.append((moves, keys(views(moves, chess.WHITE, FowBoard, observation), chess.WHITE), points))
    alive, ply, report = pool, 0, []
    while alive:
        stats: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
        for moves, found, points in alive:
            if ply < len(moves):
                cell = stats[found[ply]][moves[ply]]
                cell[0] += 1
                cell[1] += points
        chosen = {}
        for key, by_move in stats.items():
            if ply < len(WHITE_PREFIX):
                move = WHITE_PREFIX[ply]
                if move not in by_move:
                    continue
            else:
                move = max(by_move, key=lambda m: (by_move[m][1] / by_move[m][0], by_move[m][0]))
                if by_move[move][1] / by_move[move][0] < MIN_SCORE:
                    notes.append(f"line ends at ply {ply}: {dict(by_move)}")
                    continue
            chosen[key] = move
            if key != start:
                lines[key] = move
        alive = [(moves, found, points) for moves, found, points in alive
                 if ply < len(moves) and chosen.get(found[ply]) == moves[ply]]
        if alive:
            report.append((ply, len(alive), sum(points for _, _, points in alive), len(chosen)))
        ply += 2
    for ply, count, points, states in report:
        if ply <= 2 * len(WHITE_PREFIX) or ply % 10 == 0:
            notes.append(f"ply {ply}: {count} games follow the table, White {points} points, {states} states")
    notes.append(f"Knight Vision as Black: {len(lines) - 1} states from {len(pool)} games after 1.d4")

    # 3. Knight Vision as White: our own lost line, one prepared move.
    game = games[OWN_BLACK_GAME]
    moves = game["moves"]
    found = keys(views(moves, chess.BLACK, FowBoard, observation), chess.BLACK)
    board = FowBoard()
    for uci in moves[:OWN_BLACK_PLY]:
        board.push(chess.Move.from_uci(uci))
    if chess.Move.from_uci(OWN_BLACK_MOVE) not in list(board.generate_pseudo_legal_moves()):
        raise SystemExit(f"{OWN_BLACK_MOVE} is not a move at ply {OWN_BLACK_PLY} of {OWN_BLACK_GAME}")
    lines[found[OWN_BLACK_PLY]] = OWN_BLACK_MOVE
    notes.append(f"Knight Vision as White: ply {OWN_BLACK_PLY} of {OWN_BLACK_GAME}: {moves[OWN_BLACK_PLY]} -> {OWN_BLACK_MOVE}")

    out.write_text(json.dumps(dict(sorted(lines.items())), indent=0, separators=(",", ":")) + "\n")
    print(f"{len(lines)} states -> {out}")
    for note in notes:
        print(" ", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

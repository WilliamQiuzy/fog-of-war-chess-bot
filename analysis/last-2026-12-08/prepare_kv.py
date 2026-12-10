#!/usr/bin/env python3
"""Write the prepared table for v15 from our own archived games against Knight Vision v37.

    PYTHONPATH=DIR python prepare_kv.py REPLAYS OUT.json      (DIR: the unpacked, patched package)

Black (games tdd58cnh = uo6ed6ah = 9m9ib8xx move for move, and cf9yydbh, the same to ply 39): Knight Vision's
1.d4 2.e4 3.exd5 4.Bd3 5.Qe2 6.g4 against our set-up.  From our 7th move (the g4 pawn is in view: no one else
plays this) to the 15th the stored move is played.  At the 16th Knight Vision has just made a mistake: the table
gives the true position and 16...Nxg4 (Stockfish +0.5; the stored 16...Rfc8 -0.6, and with the position the
search chose now one, now the other).  Should the stored games still go on, the true position is given at
every later turn of both (we lost the queen on b2 to the bishop gone back to c1 at move 20 or 25).

White (5jn5v7lp, rpxuwb9j, fx7e7ywk): 1.e4 c5 2.Nc3 e5 3.Nf3 and then 4.d4 cxd4, where the c3 knight goes for a
pawn (we played 5.Bc4 or 5.Nxd4; Stockfish: 5.Nd5 and -0.7 to -0.9 instead of -2 to -4).  At our 5th move the
pawn that took on d4 beside the pawn on e5 is Knight Vision's alone; the view is the same after its 3...Nc6
(two games) and 3...Be7 (one), so the table gives both positions with those weights and leaves the move to the
search.  (The better cure, 4.Bc4, would change a turn that other teams' ...e5 at move 2 reach too: not done.)

Keys come from the package's own functions and the package's rules.  Scratch for the last days (2026-12-08).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import chess

from sprint.bot.search_bot import trail_after, trail_at, trail_start
from sprint.starter_rules import FowBoard, observation

US = "<team-player-id>"
BLACK_LINES = ("tdd58cnh", "cf9yydbh")  # the game played three times, and the one that left it at ply 39
BLACK_PLAY = range(7, 16)  # own moves played from the stored game
BLACK_TURN, BLACK_MOVE = 16, "f6g4"  # Stockfish on the true board: +0.5, the stored 16...Rfc8 -0.6; with the position
BLACK_KNOWN = range(17, 40)  # own moves at which the true position is given, should the stored game go on
WHITE_LINES = ("5jn5v7lp", "rpxuwb9j", "fx7e7ywk")
WHITE_TURN = 5  # the own move at which the positions are given
WHITE_WEIGHTS = [8.0, 5.0]  # Knight Vision's 3...Nc6 and 3...Be7 after 1.e4 c5 2.Nc3 e5 3.Nf3 in its last 600 games: all 13
WHITE_OPENING = ["e2e4", "b1c3", "g1f3", "d2d4"]


def records(replays: Path):
    """Every readable game of the archive's compact shards (the package has no reader of its own)."""
    for shard in sorted(replays.glob("compact-*.jsonl.gz")):
        try:
            with gzip.open(shard, "rt") as lines:
                for line in lines:
                    yield json.loads(line)
        except (EOFError, OSError, ValueError):  # a shard still being written ends early
            continue


def turns(record: dict):
    """(own move number, key, board before the move, stored move, trail after it) for each of our turns."""
    side = chess.WHITE if record["whitePlayerId"] == US else chess.BLACK
    board, trail, number = FowBoard(), trail_start(side), 0
    for uci in record["moves"]:
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            return
        if board.turn == side:
            number += 1
            key = trail_at(trail, observation(board, side))
            trail = trail_after(key, uci)
            yield number, key.hex(), board.copy(), uci
        board.push(chess.Move.from_uci(uci))


def main() -> int:
    replays, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    wanted = set(BLACK_LINES) | set(WHITE_LINES)
    games = {record["id"]: record for record in records(replays) if record.get("id") in wanted}
    missing = wanted - set(games)
    if missing:
        raise SystemExit(f"not in the archive: {sorted(missing)}")
    table: dict[str, dict] = {}

    def put(key: str, entry: dict) -> None:
        if key in table and table[key] != entry:
            raise SystemExit(f"two entries for one key: {table[key]} and {entry}")
        table[key] = entry

    for name in BLACK_LINES:
        for number, key, board, uci in turns(games[name]):
            if number in BLACK_PLAY:
                put(key, {"move": uci})
            elif number == BLACK_TURN:  # the way out of the stored game, with the position
                if chess.Move.from_uci(BLACK_MOVE) not in board.legal_moves:
                    raise SystemExit(f"{BLACK_MOVE} is not a move in {name}")
                put(key, {"move": BLACK_MOVE, "fens": [board.fen()]})
            elif number in BLACK_KNOWN:
                put(key, {"fens": [board.fen()]})
    seen: dict[str, dict[str, int]] = {}
    for name in WHITE_LINES:
        rows = list(turns(games[name]))
        if [row[3] for row in rows[:WHITE_TURN - 1]] != WHITE_OPENING:
            raise SystemExit(f"{name} does not open {WHITE_OPENING}")
        number, key, board, _ = rows[WHITE_TURN - 1]
        if board.piece_at(chess.D4) != chess.Piece(chess.PAWN, chess.BLACK) or board.piece_at(chess.E5) != chess.Piece(chess.PAWN, chess.BLACK):
            raise SystemExit(f"{name}: no black pawns on d4 and e5 at move {WHITE_TURN}")
        count = seen.setdefault(key, {})
        count[board.fen()] = count.get(board.fen(), 0) + 1
    for key, count in seen.items():
        fens = sorted(count, key=count.get, reverse=True)
        if len(fens) != 2 or " w " not in fens[0] or "2n5" not in fens[0]:
            raise SystemExit(f"expected the 3...Nc6 and the 3...Be7 position, the knight's first: {fens}")
        put(key, {"fens": fens, "weights": WHITE_WEIGHTS})
    out.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    moves = sum("move" in entry for entry in table.values())
    print(f"{out}: {len(table)} entries, {moves} with a move, {len(table) - moves} with positions"
          f" ({sum(len(entry.get('fens', [])) > 1 for entry in table.values())} of them with more than one)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

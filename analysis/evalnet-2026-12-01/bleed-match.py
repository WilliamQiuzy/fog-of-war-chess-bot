#!/usr/bin/env python3
"""What bot A loses in a local match, by how the game stood (after target2000-2026-11-28/bleed.py, which does our ladder games).

    python bleed-match.py MATCH_DIR [...]

Every capture of one of A's knights, bishops, rooks or queens by B.  The band is A's material lead
before A's own move that came before the capture (ahead 3+, level within 2, behind 3+).  Per band
and kind of event -- A moved there quietly and was taken, A was taken where it stood, A took there
and was taken back -- events per 100 of A's moves, their mean cost (the piece, less what A's move
had just taken there, less what A took back) and the points that makes per 100 moves.
One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
KINDS = ("moved there quietly, taken", "taken where it stood", "took there, taken back")


def lead(board: str, white: bool) -> int:
    return sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.lower() in VALUE)


def band_of(balance: int) -> str:
    return "ahead 3+" if balance >= 3 else "behind 3+" if balance <= -3 else "level"


def read(folder: Path) -> None:
    moves = defaultdict(int)
    events = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("pair*.json")):
        try:
            game = json.loads(path.read_text())
        except ValueError:
            continue
        white = path.stem.endswith("-aw")
        frames = game["frames"]
        for t in range(1, len(frames)):
            before = frames[t - 1]["board"]
            if (t % 2 == 1) == white:  # A's move led to frame t
                moves[band_of(lead(before, white))] += 1
                continue
            if t < 2:
                continue
            target = chess.parse_square(frames[t]["move"][2:4])
            victim = before[target]
            if victim in "-?" or victim.isupper() != white or VALUE[victim.lower()] < 3:
                continue
            earlier = frames[t - 2]["board"]
            walked = chess.parse_square(frames[t - 1]["move"][2:4]) == target
            took = VALUE[earlier[target].lower()] if walked and earlier[target] not in "-?" else 0
            taker = before[chess.parse_square(frames[t]["move"][0:2])]
            retaken = t + 1 < len(frames) and chess.parse_square(frames[t + 1]["move"][2:4]) == target
            cost = VALUE[victim.lower()] - took - (VALUE[taker.lower()] if retaken and taker not in "-?" else 0)
            kind = KINDS[2] if walked and took > 0 else KINDS[0] if walked else KINDS[1]
            events[band_of(lead(earlier, white))][kind].append((cost, VALUE[victim.lower()]))
    print(folder.name)
    for band in ("ahead 3+", "level", "behind 3+"):
        if not moves[band]:
            continue
        total = sum(cost for rows in events[band].values() for cost, _ in rows)
        line = f"  {band:9s} {moves[band]:6d} moves, {100 * total / moves[band]:+6.2f} points per 100 moves:"
        for kind in KINDS:
            rows = events[band][kind]
            if rows:
                line += (f"  [{kind}: {100 * len(rows) / moves[band]:.2f} x {sum(c for c, _ in rows) / len(rows):+.2f} = "
                         f"{100 * sum(c for c, _ in rows) / moves[band]:+.2f}, piece worth {sum(v for _, v in rows) / len(rows):.1f}]")
        print(line)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())

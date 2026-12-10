#!/usr/bin/env python3
"""What our captures with a heavier piece are worth, by how the game stood.

    python heavy-captures.py ladder [VERSION=10]     our ladder games of that version
    python heavy-captures.py MATCH_DIR [...]         bot A of a local match

Every capture by our queen or rook of a piece worth less than itself (and, for comparison, every
other capture of ours): how often the capturing piece is taken on that square at once, and the
mean net material of the event (what we took, less our piece if it is taken, plus what we then
take back).  Bands: our material lead before the move (ahead 3+, level within 2, behind 3+).
One-off analysis script.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def lead(board: str, white: bool) -> int:
    return sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.lower() in VALUE)


def band_of(balance: int) -> str:
    return "ahead 3+" if balance >= 3 else "behind 3+" if balance <= -3 else "level"


def games(arguments: list[str]):
    if arguments[0] == "ladder":
        version = int(arguments[1]) if len(arguments) > 1 else 10
        for path in glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")):
            game = json.loads(Path(path).read_text())
            white = game["white"] == "Preface"
            if (game["whiteVersion"] if white else game["blackVersion"]) == version:
                yield game["frames"], white
    else:
        for folder in arguments:
            for path in sorted(Path(folder).expanduser().glob("pair*.json")):
                try:
                    yield json.loads(path.read_text())["frames"], path.stem.endswith("-aw")
                except ValueError:
                    continue


def main(arguments: list[str]) -> None:
    rows = defaultdict(list)  # (band, kind) -> (taken back, net)
    moves = defaultdict(int)
    for frames, white in games(arguments):
        for t in range(1, len(frames)):
            if (t % 2 == 1) != white:
                continue  # not our move
            before = frames[t - 1]["board"]
            band = band_of(lead(before, white))
            moves[band] += 1
            move = frames[t]["move"]
            origin, target = chess.parse_square(move[0:2]), chess.parse_square(move[2:4])
            victim, mover = before[target], before[origin]
            if victim in "-?" or mover in "-?" or victim.lower() == "k":
                continue
            mine, theirs = VALUE[mover.lower()], VALUE[victim.lower()]
            lost = t + 1 < len(frames) and chess.parse_square(frames[t + 1]["move"][2:4]) == target
            taker = frames[t]["board"][chess.parse_square(frames[t + 1]["move"][0:2])] if lost else "-"
            retake = lost and t + 2 < len(frames) and chess.parse_square(frames[t + 2]["move"][2:4]) == target
            net = theirs - (mine if lost else 0) + (VALUE.get(taker.lower(), 0) if retake else 0)
            kind = ("queen takes less" if mover.lower() == "q" and theirs < 9 else "rook takes less" if mover.lower() == "r" and theirs < 5
                    else "queen takes queen" if mover.lower() == "q" else "other captures")
            rows[(band, kind)].append((lost, net, theirs))
    for band in ("ahead 3+", "level", "behind 3+"):
        print(f"{band}: {moves[band]} of our moves")
        for kind in ("queen takes less", "rook takes less", "queen takes queen", "other captures"):
            data = rows[(band, kind)]
            if not data:
                continue
            n = len(data)
            bad = [d for d in data if d[0]]
            print(f"   {kind:18s} {100 * n / moves[band]:5.2f} per 100 moves, takes {sum(d[2] for d in data) / n:.1f} on average; the piece is taken at once in {len(bad) / n:5.1%}; "
                  f"mean net {sum(d[1] for d in data) / n:+.2f} -> {100 * sum(d[1] for d in data) / moves[band]:+6.2f} points per 100 moves "
                  f"(when taken: {sum(d[1] for d in bad) / max(len(bad), 1):+.2f}; when not: {sum(d[1] for d in data if not d[0]) / max(n - len(bad), 1):+.2f})")


if __name__ == "__main__":
    main(sys.argv[1:])

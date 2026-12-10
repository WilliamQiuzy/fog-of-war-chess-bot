#!/usr/bin/env python3
"""Do we face more hidden checks than our opponents give to everyone else at the same material?

    PYTHONPATH=~/fow-sprint/repo python check-givers.py [SINCE=2026-11-15] [MIN_RATING=1700] [FIRST_PLY=12]

Archive games between teams rated MIN_RATING or more give, per team as the checking side, its
hidden checks per 100 of its plies in each band of the OTHER side's settled material (see
king-bands.py for the band and for what a hidden check is).  Our version-10 ladder games are then
set against that: for the opponents we met, the checks we should have faced had we been an average
1700+ team of the archive, and the checks we did face.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-15"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
FIRST = int(sys.argv[3]) if len(sys.argv) > 3 else 12
VALUE = ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
BANDS = ("behind 2+", "level", "ahead 2+")
MIN_PLIES = 300


def balance(board: chess.Board) -> int:
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))) for kind, value in VALUE)


def band(own: int) -> str:
    return BANDS[0] if own <= -2 else BANDS[2] if own >= 2 else BANDS[1]


def replay(ucis: list[str]):
    """(mover, band of the side that does not move, hidden check) for every ply from FIRST on."""
    truth = FowBoard()
    settled = quiet = 0
    for ply, uci in enumerate(ucis):
        move = chess.Move.from_uci(uci)
        mover = truth.turn
        own = -settled if mover else settled
        capture = truth.is_capture(move)
        truth.push(move)
        quiet = 0 if capture else quiet + 1
        king = truth.king(not mover)
        if king is None or truth.king(mover) is None:
            return
        if ply + 1 >= FIRST:
            attackers = truth.attackers(mover, king)
            hidden = False
            if attackers:
                view = observation(truth, not mover)
                hidden = all(view[sq] == "?" for sq in attackers)
            yield mover, band(own), hidden
        if quiet >= 2:
            settled = balance(truth)


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    give = defaultdict(lambda: defaultdict(lambda: [0, 0]))          # team -> band of the other side -> [plies, hidden checks]
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] < SINCE or rating.get(g["white"], 0) < FLOOR or rating.get(g["black"], 0) < FLOOR:
                    continue
                if "Preface" in (g["white"], g["black"]):
                    continue
                for mover, name, hidden in replay(g["moves"]):
                    cell = give[g["white"] if mover else g["black"]][name]
                    cell[0] += 1
                    cell[1] += hidden
    ours = defaultdict(lambda: defaultdict(lambda: [0, 0]))          # opponent -> our band -> [its plies, hidden checks on us]
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        other = g["black"] if white else g["white"]
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(other, 0) < FLOOR:
            continue
        for mover, name, hidden in replay([frame["move"] for frame in g["frames"][1:]]):
            if mover != white:
                cell = ours[other][name]
                cell[0] += 1
                cell[1] += hidden
    print(f"hidden checks on us (version 10, ladder) against what the same opponents gave other {FLOOR:.0f}+ teams since {SINCE}, by our settled material")
    print("band         opponents   their plies   faced   expected   ratio   | per 100 plies: we, the others")
    for name in BANDS:
        plies = faced = expected = 0.0
        teams = 0
        for other, cells in ours.items():
            mine, theirs = cells[name], give[other][name]
            if theirs[0] < MIN_PLIES or not mine[0]:
                continue
            teams += 1
            plies += mine[0]
            faced += mine[1]
            expected += mine[0] * theirs[1] / theirs[0]
        print(f"{name:10s}   {teams:6d}     {int(plies):8d}     {int(faced):5d}    {expected:6.1f}    {faced / max(expected, 1e-9):5.2f}   |  {100 * faced / max(plies, 1):5.2f}  {100 * expected / max(plies, 1):5.2f}")
    print("\nthe opponents that checked us most when we were ahead (their plies against us, checks, what they give others per 100 plies)")
    rows = sorted(((cells["ahead 2+"][1], other) for other, cells in ours.items()), reverse=True)[:12]
    for checks, other in rows:
        mine, theirs = ours[other]["ahead 2+"], give[other]["ahead 2+"]
        print(f"  {other[:22]:22s} {mine[0]:5d} plies  {checks:3d} checks = {100 * checks / max(mine[0], 1):5.2f} per 100   | to others {100 * theirs[1] / max(theirs[0], 1):5.2f} ({theirs[0]} plies)")


if __name__ == "__main__":
    main()

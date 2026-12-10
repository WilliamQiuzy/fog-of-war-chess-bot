#!/usr/bin/env python3
"""How a lead is lost: in the games bot A led by a piece and lost, what took the balance from its peak to zero.

    python lead-decline.py MATCH_DIR [...]

From the ply of A's best lead to the first ply at which the balance is zero or worse, every change
of the balance is put down to its cause: B takes an A piece that A had just moved there with a
capture ("A took, B took back": the cost is the piece less what A's capture had brought, booked
on B's move), that A had just moved there quietly, or that stood there; B takes a pawn; B promotes;
and what A wins meanwhile (other captures of A's, negative cost).  Totals in points per game and
as shares of the decline, split by the A piece lost.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
NAME = {"p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen"}


def read(folder: Path) -> None:
    cost = Counter()
    games = 0
    declines = []
    for path in sorted(folder.glob("pair*.json")):
        try:
            game = json.loads(path.read_text())
        except ValueError:
            continue
        white = path.stem.endswith("-aw")
        if game["result"] == "1/2-1/2" or (game["result"] == "1-0") == white:
            continue
        frames, sign = game["frames"], 1 if white else -1
        leads = [sign * sum(VALUE[c.lower()] * (1 if c.isupper() else -1) for c in f["board"] if c.lower() in VALUE) for f in frames]
        at = next((ply for ply in range(len(leads) - 2) if abs(leads[ply]) >= 3 and leads[ply] * leads[ply + 2] > 0 and abs(leads[ply + 2]) >= 3), None)
        if at is None or leads[at] < 0:
            continue
        peak = max(range(at, len(leads)), key=lambda ply: leads[ply])
        end = next((ply for ply in range(peak, len(leads)) if leads[ply] <= 0), len(leads) - 1)
        games += 1
        declines.append(leads[peak] - leads[end])
        for t in range(peak + 1, end + 1):
            change = leads[t] - leads[t - 1]
            if change == 0:
                continue
            a_moved = (t % 2 == 1) == white
            move = frames[t]["move"]
            target = chess.parse_square(move[2:4])
            before = frames[t - 1]["board"]
            if a_moved:
                # booked now as a gain; if B takes back on the same square next ply, that event nets it
                cost["A wins material (captures, promotions)"] -= change
                continue
            victim = before[target]
            if len(move) > 4 and victim in "-?":
                cost["B promotes"] -= change
                continue
            if victim in "-?":
                cost["B takes en passant or other"] -= change
                continue
            piece = NAME.get(victim.lower(), "pawn")
            if piece == "pawn":
                cost["B takes a pawn"] -= change
                continue
            walked = t >= 2 and chess.parse_square(frames[t - 1]["move"][2:4]) == target
            took = walked and frames[t - 2]["board"][target] not in "-?"
            kind = "A took there, B took back" if took else "A moved there quietly, B took" if walked else "B took it where it stood"
            cost[f"{kind}: {piece}"] -= change
    total = sum(declines)
    print(f"{folder.name}: {games} games led and lost; from the best lead to zero the balance falls {total / max(games, 1):.1f} points a game")
    for cause, points in sorted(cost.items(), key=lambda item: -item[1]):
        print(f"   {points / max(games, 1):+6.2f} a game  {points / max(total, 1):+6.1%}  {cause}")
    groups = Counter()
    for cause, points in cost.items():
        groups[cause.split(":")[0]] += points
    print("   by kind: " + "; ".join(f"{k} {v / max(games, 1):+.2f}" for k, v in sorted(groups.items(), key=lambda item: -item[1])))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())

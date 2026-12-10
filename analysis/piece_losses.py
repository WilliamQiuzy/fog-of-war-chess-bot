#!/usr/bin/env python3
"""How does a side lose its pieces?  For every knight, bishop, rook or queen it loses without getting
as much back on the next move: did it move the piece onto the square or leave it there, and could it
see the piece that took it?

    python piece_losses.py SIDE replay.json ...      SIDE: A or B (local arena) or a team id (ladder)

One-off analysis, not repository code.
"""
import json
import sys
from collections import Counter
from pathlib import Path

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def square(name: str) -> int:
    return (ord(name[0]) - 97) + 8 * (int(name[1]) - 1)


def events(replay: dict, side_name: str):
    white = replay["white"] == side_name if side_name in ("A", "B") else replay.get("whitePlayerId") == side_name
    ours = "white" if white else "black"
    mine = str.isupper if white else str.islower
    frames = replay["frames"]
    plies = len(frames) - 1
    for t in range(1, plies):
        if (t % 2 == 0) == white:
            continue  # our own move
        move = frames[t + 1]["move"]
        source, target = square(move[:2]), square(move[2:4])
        victim = frames[t]["board"][target]
        if victim in "-." or not mine(victim) or VALUE[victim.lower()] < 3:
            continue
        back = 0
        if t + 2 <= plies:
            reply = frames[t + 2]["move"]
            taken = frames[t + 1]["board"][square(reply[2:4])]
            if taken not in "-." and not mine(taken):
                back = VALUE[taken.lower()]
        moved_there = square(frames[t]["move"][2:4]) == target
        if moved_there:  # what the piece took on its way in counts too
            taken = frames[t - 1]["board"][target]
            if taken not in "-." and not mine(taken):
                back += VALUE[taken.lower()]
        if VALUE[victim.lower()] - back < 2:
            continue
        attacker = frames[t]["board"][source].lower()
        seen_before = frames[t - 1][ours][source] != "?"   # when we chose our last move
        was_there = frames[t - 1]["board"][source] == frames[t]["board"][source]
        yield {"ply": t, "victim": victim.lower(), "attacker": attacker, "moved_there": moved_there,
               "seen": seen_before and was_there, "net": VALUE[victim.lower()] - back}


def main() -> None:
    side = sys.argv[1]
    kinds, points, games, moves, first = Counter(), Counter(), 0, 0, Counter()
    for path in sys.argv[2:]:
        replay = json.loads(Path(path).read_text())
        games += 1
        moves += (len(replay["frames"]) - 1) // 2
        seen_first = False
        for event in events(replay, side):
            kind = ("moved it into " if event["moved_there"] else "left it to ") + ("a piece it saw" if event["seen"] else "a piece it did not see")
            kinds[kind] += 1
            points[kind] += event["net"]
            if not seen_first:
                first[kind] += 1
                seen_first = True
    total = sum(kinds.values())
    print(f"{games} games, {moves} own moves, {total} piece losses = {1000 * total / max(moves, 1):.1f} per 1000 moves, "
          f"{sum(points.values())} points = {1000 * sum(points.values()) / max(moves, 1):.0f} per 1000 moves")
    for kind, count in kinds.most_common():
        print(f"   {kind:38s} {count:5d} ({count / max(total, 1):.0%})  points {points[kind]:5d}   first loss of the game {first[kind]}")


if __name__ == "__main__":
    main()

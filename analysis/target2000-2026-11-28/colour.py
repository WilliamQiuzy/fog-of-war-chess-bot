#!/usr/bin/env python3
"""The live version's ladder games split by our colour: openings, who wins the first piece and when.

    colour.py GAMES_DIR SUMMARY.json VERSION [OWN_RATING]

Scores are given next to what a team of OWN_RATING would expect against the same opponents
(their present ratings from SUMMARY), so lines met by different opponents can be compared.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

VALUES = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9}
LEAD = 2  # points of material that count as "a piece up" once held for two plies
TEAM = "Preface"


def expected(own: float, other: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((other - own) / 400.0))


def balance(board: str) -> int:
    """White's material less Black's."""
    total = 0
    for piece in board:
        value = VALUES.get(piece.lower())
        if value:
            total += value if piece.isupper() else -value
    return total


def first_lead(frames: list[dict]) -> tuple[int, int] | None:
    """(ply, sign) of the first material lead of LEAD points that still stands two plies on."""
    balances = [balance(frame["board"]) for frame in frames]
    for ply, value in enumerate(balances):
        if abs(value) >= LEAD and ply + 2 < len(balances) and balances[ply + 2] * value > 0 and abs(balances[ply + 2]) >= LEAD:
            return ply, 1 if value > 0 else -1
    return None


def show(title: str, groups: dict, minimum: int) -> None:
    print(f"\n-- {title}")
    rows = []
    for key, games in groups.items():
        if len(games) < minimum:
            continue
        points = sum(game["points"] for game in games)
        need = sum(game["expect"] for game in games)
        error = math.sqrt(sum((game["points"] - points / len(games)) ** 2 for game in games)) / len(games)
        rows.append((len(games), key, points / len(games), need / len(games), (points - need) / len(games), error))
    for count, key, score, need, over, error in sorted(rows, reverse=True):
        print(f"{str(key):34s} n={count:4d}  score {score:5.3f}  expected {need:5.3f}  over {over:+6.3f} +- {error:5.3f}")


def main() -> int:
    folder, summary, version = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])
    own = float(sys.argv[4]) if len(sys.argv) > 4 else 1900.0
    rating = {row["id"]: row["opponent_rating"] for row in summary["games"]}
    games = []
    for path in sorted(folder.glob("*.json")):
        replay = json.loads(path.read_text())
        white = replay["white"] == TEAM
        colour = "white" if white else "black"
        if replay.get(f"{colour}Version") != version or not rating.get(replay["id"]):
            continue
        frames = replay["frames"]
        moves = [frame["move"] for frame in frames[1:]]
        ours, theirs = moves[(0 if white else 1)::2], moves[(1 if white else 0)::2]
        result = replay["result"]
        points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == white)
        lead = first_lead(frames)
        games.append({
            "id": replay["id"], "colour": colour, "points": points, "expect": expected(own, rating[replay["id"]]),
            "ours": ours, "theirs": theirs, "plies": len(moves), "opponent": replay["black" if white else "white"],
            "lead": None if lead is None else (lead[0], "we" if (lead[1] > 0) == white else "they"),
            "reason": replay["reason"],
        })
    print(f"{len(games)} games of version {version}; expectations for a {own:.0f} team")
    for colour in ("white", "black"):
        part = [game for game in games if game["colour"] == colour]
        print(f"\n================ we are {colour}: {len(part)} games, score {sum(g['points'] for g in part) / len(part):.3f}, "
              f"expected {sum(g['expect'] for g in part) / len(part):.3f}")
        for depth, minimum in ((1, 8), (2, 12), (3, 12)):
            groups = defaultdict(list)
            for game in part:
                groups[" ".join(game["ours"][:depth])].append(game)
            show(f"our first {depth} move(s)", groups, minimum)
        groups = defaultdict(list)
        for game in part:
            groups[" ".join(game["theirs"][:2])].append(game)
        show("their first 2 moves", groups, 12)
        groups = defaultdict(list)
        for game in part:
            groups["nobody" if game["lead"] is None else game["lead"][1] + " first"].append(game)
        show("who is first a piece up (2+ points held two plies)", groups, 1)
        print("\n-- when the first lead comes (ply bands): we / they")
        for low, high in ((0, 12), (12, 20), (20, 30), (30, 40), (40, 60), (60, 90), (90, 999)):
            we = sum(1 for g in part if g["lead"] and g["lead"][1] == "we" and low <= g["lead"][0] < high)
            they = sum(1 for g in part if g["lead"] and g["lead"][1] == "they" and low <= g["lead"][0] < high)
            print(f"ply {low:3d}-{high:3d}: we {we:3d} ({100 * we / len(part):4.1f}%)  they {they:3d} ({100 * they / len(part):4.1f}%)")
        lost = sorted(game["plies"] for game in part if game["points"] == 0.0)
        if lost:
            print(f"lost games: {len(lost)}, plies quartiles {lost[len(lost) // 4]} / {lost[len(lost) // 2]} / {lost[3 * len(lost) // 4]}; "
                  f"lost by ply 40: {sum(p <= 40 for p in lost)}, by ply 60: {sum(p <= 60 for p in lost)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

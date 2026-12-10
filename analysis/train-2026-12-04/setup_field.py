#!/usr/bin/env python3
"""Black's set-ups across the field: what each scores against expectation, and how often a bishop on f5 is lost at once.

    PYTHONPATH=~/fow-sprint/repo python setup_field.py REPLAYS LEADERBOARD [SINCE=2026-11-25] [MIN_RATING=1700]

Archive games between teams rated MIN_RATING or more (today's ratings), ours left out.  Black's set-up is read
from its first five moves:

  bishop out   ...d5 and ...Bf5 (the bishop leaves before ...e6)
  triangle     ...c6, ...d5, ...e6 with the bishop at home
  d5 e6        ...d5 and ...e6 without ...c6, the bishop at home
  other

Per set-up: games, Black's score, what today's ratings expect, the difference with its standard error; for
"bishop out" how often White's next move takes the bishop and Black does not take back.  One-off analysis
script: moves and results only.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from sprint.data.replay_store import _shard_paths, iter_shard_records

ME = "<team-player-id>"
POINTS = {"0-1": 1.0, "1/2-1/2": 0.5, "1-0": 0.0}


def setup_of(black: list[str]) -> str:
    first = black[:5]
    if "d7d5" in first and "c8f5" in first and ("e7e6" not in first or first.index("c8f5") < first.index("e7e6")):
        return "bishop out"
    if all(move in first for move in ("c7c6", "d7d5", "e7e6")) and not any(move.startswith("c8") for move in first):
        return "triangle"
    if "d7d5" in first and "e7e6" in first and "c7c6" not in first and not any(move.startswith("c8") for move in first):
        return "d5 e6"
    return "other"


def main() -> None:
    replays, leaderboard = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    since = sys.argv[3] if len(sys.argv) > 3 else "2026-11-25"
    floor = float(sys.argv[4]) if len(sys.argv) > 4 else 1700.0
    players = {p["id"]: p for p in json.loads(leaderboard.read_text())["players"]}
    rating = {key: float(p["rating"] or 0) for key, p in players.items()}
    rows, seen = [], set()
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            white, black = record.get("whitePlayerId"), record.get("blackPlayerId")
            if (record.get("id") in seen or ME in (white, black) or str(record.get("createdAt")) < since or record.get("result") not in POINTS
                    or rating.get(white, 0) < floor or rating.get(black, 0) < floor):
                continue
            seen.add(record["id"])
            moves = record["moves"]
            kind = setup_of(moves[1::2])
            lost = False
            if kind == "bishop out":
                at = moves.index("c8f5")
                lost = at + 2 < len(moves) and moves[at + 1][2:4] == "f5" and moves[at + 2][2:4] != "f5"
            expect = 1 / (1 + 10 ** ((rating[white] - rating[black]) / 400))
            rows.append(dict(kind=kind, lost=lost, points=POINTS[record["result"]], expect=expect, day=str(record["createdAt"])[:10],
                             black=players[black]["name"], white=players[white]["name"]))
    print(f"{len(rows)} games since {since} between teams rated {floor:.0f}+, ours left out")
    for kind in ("bishop out", "triangle", "d5 e6", "other"):
        pick = [r for r in rows if r["kind"] == kind]
        if not pick:
            continue
        n = len(pick)
        gap = [r["points"] - r["expect"] for r in pick]
        mean = sum(gap) / n
        se = math.sqrt(sum((g - mean) ** 2 for g in gap) / max(1, n - 1) / n)
        teams = defaultdict(int)
        for r in pick:
            teams[r["black"]] += 1
        most = ", ".join(f"{team} {count}" for team, count in sorted(teams.items(), key=lambda item: -item[1])[:5])
        print(f"  {kind:10s} {n:5d} games | Black scores {sum(r['points'] for r in pick) / n:5.1%}, expected {sum(r['expect'] for r in pick) / n:5.1%},"
              f" difference {mean:+5.1%} +-{se:4.1%} | {len(teams)} teams as Black: {most}")
    out = [r for r in rows if r["kind"] == "bishop out"]
    lost = [r for r in out if r["lost"]]
    print(f"bishop out: taken on f5 at once and not taken back in {len(lost)} of {len(out)} games = {len(lost) / max(1, len(out)):.1%};"
          f" Black scores {sum(r['points'] for r in lost) / max(1, len(lost)):.0%} there (expected {sum(r['expect'] for r in lost) / max(1, len(lost)):.0%})")
    takers = defaultdict(lambda: [0, 0])
    for r in out:
        takers[r["white"]][0] += 1
        takers[r["white"]][1] += r["lost"]
    print("  White teams that take it most (taken of games against a bishop out):",
          ", ".join(f"{team} {hit}/{n}" for team, (n, hit) in sorted(takers.items(), key=lambda item: -item[1][1])[:8] if hit))
    days = defaultdict(lambda: [0, 0])
    for r in out:
        days[r["day"]][0] += 1
        days[r["day"]][1] += r["lost"]
    print("  by day:", ", ".join(f"{day[5:]} {hit}/{n}" for day, (n, hit) in sorted(days.items())))


if __name__ == "__main__":
    main()

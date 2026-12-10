#!/usr/bin/env python3
"""Our ladder games of one version: score by colour, White's score by Black's first reply, every Knight Vision game.

    read_version.py VERSION [CACHE_DIR]

Public endpoints only, one request a second; replays are cached in CACHE_DIR (default ./replays-vVERSION) so a
second run asks only for the new games.  Performance is the rating at which the opponents' current ratings
would give the score we made.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

HOST = "https://6s890.lids.mit.edu"
TEAM = "Preface"
POINTS = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}


def get(path: str):
    for attempt in range(6):
        try:
            request = urllib.request.Request(HOST + path, headers={"User-Agent": "replay-reader/1.0"})
            with urllib.request.urlopen(request, timeout=30) as reply:
                data = json.load(reply)
            if isinstance(data, dict) and "busy" in str(data.get("error", "")):
                raise RuntimeError(data["error"])
            return data
        except Exception as error:  # noqa: BLE001 - the server is the course's: wait and ask again
            print(f"  retry {attempt}: {error!r}"[:100], file=sys.stderr)
            time.sleep(10 + 10 * attempt)
        finally:
            time.sleep(1.05)
    raise SystemExit(f"no answer for {path}")


def performance(rows: list[tuple[float, float]]) -> float:
    """rows: (opponent rating, our points).  The rating whose expected total is our total (bisection)."""
    total = sum(points for _, points in rows)
    if not rows or total <= 0 or total >= len(rows):
        return float("nan")
    low, high = 0.0, 4000.0
    for _ in range(60):
        middle = (low + high) / 2
        expected = sum(1 / (1 + 10 ** ((rating - middle) / 400)) for rating, _ in rows)
        low, high = (middle, high) if expected < total else (low, middle)
    return (low + high) / 2


def main() -> int:
    version = int(sys.argv[1])
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name(f"replays-v{version}")
    cache.mkdir(exist_ok=True)
    board = get("/api/leaderboard")
    teams = next(value for value in board.values() if isinstance(value, list))
    rating = {team["name"]: team.get("rating") or 1500.0 for team in teams}
    me = next(team for team in teams if team["name"] == TEAM)
    print(f"{TEAM}: {me['rating']:.1f}, place {sorted(rating.values(), reverse=True).index(me['rating']) + 1} of {len(teams)},"
          f" active v{me.get('activeVersion')}, its record {me.get('activeRecord')}")
    games, cursor = [], None
    while True:
        page = get(f"/api/games?limit=50&sort=played&order=desc&player={me['id']}" + (f"&cursor={cursor}" if cursor else ""))
        rows = page.get("games") or next(value for value in page.values() if isinstance(value, list))
        ours = [row for row in rows if (row["whiteVersion"] if row["white"] == TEAM else row["blackVersion"]) == version]
        games += ours
        cursor = page.get("nextCursor")
        if not cursor or len(ours) < len(rows):
            break
    games = [game for game in games if game["result"] in POINTS]
    by_colour, by_reply, perf = collections.defaultdict(lambda: [0, 0.0]), collections.defaultdict(lambda: [0, 0.0]), []
    special = []
    for game in sorted(games, key=lambda row: row["createdAt"]):
        white = game["white"] == TEAM
        other = game["black"] if white else game["white"]
        points = POINTS[game["result"]][0 if white else 1]
        by_colour["White" if white else "Black"][0] += 1
        by_colour["White" if white else "Black"][1] += points
        perf.append((rating.get(other, 1500.0), points))
        if white or other == "Knight Vision":
            path = cache / f"{game['id']}.json"
            if not path.exists():
                replay = get(f"/api/games/{game['id']}")
                path.write_text(json.dumps([frame.get("move") for frame in replay["frames"] if frame.get("move")]))
            moves = json.loads(path.read_text())
            if white:
                key = " ".join(moves[:2])
                by_reply[key][0] += 1
                by_reply[key][1] += points
            if other == "Knight Vision":
                special.append(f"  {game['createdAt'][:16]} {'White' if white else 'Black'} {game['result']} {game['plies']} plies"
                               f" {game['id']}: {' '.join(moves[:14])}")
    total = sum(points for _, points in perf)
    print(f"v{version}: {len(perf)} games, {total} points ({100 * total / max(1, len(perf)):.1f}%), performance {performance(perf):.0f},"
          f" opponents {sum(r for r, _ in perf) / max(1, len(perf)):.0f} on average")
    for colour, (count, points) in sorted(by_colour.items()):
        print(f"  {colour}: {points} of {count}")
    print("  White by the first two plies:")
    for key, (count, points) in sorted(by_reply.items(), key=lambda item: -item[1][0]):
        print(f"    {key}: {points} of {count}")
    print(f"  against Knight Vision: {len(special)} games")
    print("\n".join(special))
    return 0


if __name__ == "__main__":
    sys.exit(main())

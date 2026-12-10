#!/usr/bin/env python3
"""Latest games of a few teams' current versions from the arena's public endpoints, throttled.

    field-fetch.py OUT_DIR PER_TEAM TEAM [TEAM ...]
"""
import json, sys, time, urllib.error, urllib.request
from pathlib import Path

BASE = "https://6s890.lids.mit.edu/api"
PAUSE = 1.0  # seconds between requests: it is the course's server


def get(url):
    for wait in (0, 15, 45, 90):  # a busy server gets time, then the error stands
        time.sleep(PAUSE + wait)
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504):
                raise
            last = error
    raise last


out, per_team, teams = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
players = {p["name"]: p for p in get(f"{BASE}/leaderboard")["players"]}
for team in teams:
    player = players[team]
    folder = out / team.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    kept, cursor = [], None
    for _ in range(4):  # at most 200 list rows a team
        page = get(f"{BASE}/games?limit=50&sort=played&order=desc&player={player['id']}" + (f"&cursor={cursor}" if cursor else ""))
        for game in page["games"]:
            side = "white" if game["whitePlayerId"] == player["id"] else "black"
            if game[f"{side}Version"] == player["activeVersion"]:
                kept.append(game)
        cursor = page.get("nextCursor")
        if len(kept) >= per_team or not cursor:
            break
    kept = kept[:per_team]
    (folder / "index.json").write_text(json.dumps(kept))
    fetched = 0
    for game in kept:
        path = folder / f"{game['id']}.json"
        if not path.exists():
            path.write_text(json.dumps(get(f"{BASE}/games/{game['id']}")))
            fetched += 1
    print(f"{team}: v{player['activeVersion']}, {len(kept)} games kept, {fetched} fetched", flush=True)

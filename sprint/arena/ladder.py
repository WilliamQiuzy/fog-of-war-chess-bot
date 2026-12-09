#!/usr/bin/env python3
"""Our team's games on the course ladder: fetch the new replays and summarise them.

    python -m sprint.arena.ladder --team Preface --out ~/fow-sprint/data/ladder

Only the arena's public endpoints are used (leaderboard, game list, replays), at
a couple of requests per second.  Replays are kept under ``OUT/games`` so a game
is downloaded once.  The summary says how we score against stronger and weaker
teams, with which colour and version, and how the lost games ended.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from sprint.arena.metrics import replay_stats
from sprint.data.fetch_replays import ArenaClient, FetchError, TokenBucket

LOG = logging.getLogger("ladder")
PAGE = 50
REQUESTS_PER_SECOND = 2.0
RATING_BANDS = ((1900.0, "1900+"), (1700.0, "1700-1899"), (float("-inf"), "below 1700"))
ENDINGS = (("walked_in", "walked into an attack"), ("failed_hidden", "failed to escape a hidden check"),
           ("failed_visible", "failed to escape a visible check"))


def describe(replay: dict[str, Any], team_id: str, ratings: dict[str, float]) -> dict[str, Any]:
    """One finished game from our side: opponent, score, and how it ended."""
    ours_white = replay["whitePlayerId"] == team_id
    colour, other = ("white", "black") if ours_white else ("black", "white")
    result = replay["result"]
    points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == ours_white)
    frames = replay["frames"]
    index = 0 if ours_white else 1
    increment = float((replay.get("timeControl") or {}).get("incrementSeconds") or 0.0)
    own_plies = [ply for ply in range(len(frames) - 1) if ply % 2 == index]
    used = sum(frames[ply]["clocks"][index] + increment - frames[ply + 1]["clocks"][index] for ply in own_plies)
    return {
        "id": replay["id"], "created": replay.get("createdAt"), "colour": colour, "points": points,
        "opponent": replay[other], "opponent_rating": ratings.get(replay[f"{other}PlayerId"]),
        "version": replay.get(f"{colour}Version"), "plies": len(frames) - 1,
        "ending": _ending(replay, colour, other, points),
        "seconds_per_move": round(used / max(1, len(own_plies)), 2),
    }


def _ending(replay: dict[str, Any], colour: str, other: str, points: float) -> str:
    reason = replay["reason"]
    if reason != "King capturable" or points == 0.5:
        return reason if points != 1.0 else f"opponent: {reason}"
    loser = colour if points == 0.0 else other
    stats = replay_stats(replay)[loser]
    for field, text in ENDINGS:
        if getattr(stats, field):
            return text if points == 0.0 else f"opponent {text}"
    return reason


def _tally(rows: list[dict[str, Any]], key: Any) -> dict[Any, dict[str, float]]:
    groups: dict[Any, dict[str, float]] = {}
    for row in rows:
        group = groups.setdefault(key(row), {"games": 0, "points": 0.0})
        group["games"] += 1
        group["points"] += row["points"]
    return groups


def _band(rating: float | None) -> str:
    if rating is None:
        return "unrated"
    return next(name for floor, name in RATING_BANDS if rating >= floor)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals and the breakdowns that say where points are lost."""
    points = sum(row["points"] for row in rows)
    endings: dict[str, int] = {}
    for row in rows:
        if row["points"] == 0.0:
            endings[row["ending"]] = endings.get(row["ending"], 0) + 1
    return {
        "games": len(rows), "points": points, "score": points / max(1, len(rows)),
        "by_version": _tally(rows, lambda row: row["version"]),
        "by_colour": _tally(rows, lambda row: row["colour"]),
        "by_opponent_rating": _tally(rows, lambda row: _band(row["opponent_rating"])),
        "by_opponent": _tally(rows, lambda row: row["opponent"]),
        "losses_by_ending": endings,
        "mean_plies": round(sum(row["plies"] for row in rows) / max(1, len(rows)), 1),
        "seconds_per_move": round(sum(row["seconds_per_move"] for row in rows) / max(1, len(rows)), 2),
    }


def finished_games(client: ArenaClient, team_id: str) -> list[dict[str, Any]]:
    """Every finished game of the team from the arena's list, newest first."""
    games: list[dict[str, Any]] = []
    cursor = None
    while True:
        path = f"/api/games?limit={PAGE}&sort=played&order=desc&player={team_id}"
        page = client.get_json(path + (f"&cursor={cursor}" if cursor else ""))
        games.extend(game for game in page.get("games") or [] if game.get("result"))
        cursor = page.get("nextCursor")
        if not cursor or not page.get("games"):
            return games


def sync(client: ArenaClient, team_id: str, folder: Path) -> list[dict[str, Any]]:
    """Download the replays not yet on disk; return every stored replay of the team."""
    folder.mkdir(parents=True, exist_ok=True)
    for game in finished_games(client, team_id):
        target = folder / f"{game['id']}.json"
        if target.exists():
            continue
        try:
            replay = client.get_json(f"/api/games/{game['id']}")
        except FetchError as error:
            LOG.warning("replay %s: %s", game["id"], error)
            continue
        target.write_text(json.dumps(replay) + "\n")
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", default="Preface")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = ArenaClient(TokenBucket(REQUESTS_PER_SECOND))
    try:
        board = client.get_json("/api/leaderboard")
        team = next((player for player in board["players"] if player["name"] == args.team), None)
        if team is None:
            LOG.error("no team called %r on the leaderboard", args.team)
            return 2
        ratings = {player["id"]: float(player["rating"]) for player in board["players"] if player.get("rating")}
        replays = sync(client, team["id"], args.out.expanduser() / "games")
    finally:
        client.close()
    rows = sorted((describe(replay, team["id"], ratings) for replay in replays), key=lambda row: row["created"] or "")
    rated = sorted(ratings.values(), reverse=True)
    place = 1 + sum(value > team["rating"] for value in rated) if team.get("rating") else None
    summary = {"team": args.team, "rating": team.get("rating"), "place": place, "rated_teams": len(rated),
               "active_version": team.get("activeVersion"), **summarize(rows)}
    (args.out.expanduser() / "summary.json").write_text(json.dumps({"summary": summary, "games": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

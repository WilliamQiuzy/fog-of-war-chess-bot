"""Fitting rows from the box's own matches, to add to the ladder rows of the tuned evaluation.

Every saved game of the named matches becomes rows exactly like an archived ladder game's
(sprint.data.build_positions.encode_game), under made-up team ids with made-up ratings:
"sp-strong" for a bot with the tuned evaluation, "sp-live" for the v2 bot, "sp-misty" for Misty.
Writes OUT/pos-9NNNN.npz (COPIES of one shard, the cheap way of weighting it), links the ladder
shards next to them, and writes teams and leaderboard files that know the made-up teams.
    PYTHONPATH=. python selfplay-positions.py OUT COPIES MATCH...
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path.home()
RATINGS = {"sp-strong": 2100.0, "sp-live": 1650.0, "sp-misty": 1750.0}

def side_ids(match: str) -> tuple[str, str]:
    """Made-up team ids of bots A and B in a match, by its name."""
    if match.startswith("misty-"):
        return "sp-strong", "sp-misty"
    if "-live" in match:
        return "sp-strong", "sp-live"
    return "sp-strong", "sp-strong"

def one_match(job):
    match, teams = job
    from sprint.data import build_positions
    from sprint.search import pywrap
    width = 2 * len(pywrap.eval_layout())
    a, b = side_ids(match)
    games = []
    for path in sorted((HOME / "fow/runs/arena" / match).glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        if game.get("result") not in ("1-0", "0-1", "1/2-1/2") or len(game["frames"]) < 12:
            continue
        white, black = (a, b) if game["white"] == "A" else (b, a)
        record = {"id": f"{match}/{path.name}", "moves": [frame["move"] for frame in game["frames"][1:]],
                  "result": game["result"], "whitePlayerId": white, "blackPlayerId": black}
        try:
            games.append(build_positions.encode_game(record, teams, width))
        except (ValueError, KeyError):
            continue
    return games

if __name__ == "__main__":
    out, copies, matches = Path(sys.argv[1]).expanduser(), int(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    teams = json.loads((HOME / "fow/data/dataset/teams.json").read_text())
    for name in RATINGS:
        teams.setdefault(name, len(teams))
    board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
    board["players"] = [p for p in board["players"] if p.get("id") not in RATINGS] + [{"id": name, "name": name, "rating": rating} for name, rating in RATINGS.items()]
    (out / "teams.json").write_text(json.dumps(teams))
    (out / "leaderboard.json").write_text(json.dumps(board))
    with ProcessPoolExecutor(max_workers=24) as pool:
        games = [game for match_games in pool.map(one_match, [(m, teams) for m in matches]) for game in match_games]
    from sprint.search import pywrap
    arrays = {key: np.concatenate([game[key] for game in games]) for key in games[0]}
    arrays["features"] = np.asarray(pywrap.eval_layout())
    arrays["positions_version"] = np.asarray(1)
    for copy in range(copies):
        np.savez_compressed(out / f"tmp-{copy}.npz", **arrays)
        os.replace(out / f"tmp-{copy}.npz", out / f"pos-9{copy:04d}.npz")
    linked = 0
    for shard in sorted((HOME / "fow/data/positions-f58").glob("pos-*.npz")):
        target = out / shard.name
        if not target.exists():
            target.symlink_to(shard); linked += 1
    print(f"{len(games)} games, {len(arrays['ply'])} rows, {copies} copies; {linked} ladder shards linked into {out}")

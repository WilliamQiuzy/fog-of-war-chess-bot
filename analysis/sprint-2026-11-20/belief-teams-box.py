"""Belief quality against each strong ladder team separately, for belief settings on the command line.

Up to PER_TEAM archived games against every team rated MIN_RATING or more (never the two teams that fill
the newest shards playing each other) are replayed from the other side's seat; scored as in
belief-ladder.py: the search weight on the true position, and how often it is gone.
    FOW_ROOT=~/fow-sprint PYTHONPATH=. python belief-teams.py PER_TEAM MIN_RATING LABEL [guide.NAME=VALUE | NAME=VALUE]...
The sample is cached next to the script so that every setting sees the same games.
"""
import io, json, math, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))

def one_game(job):
    moves, white, team, guidance, options = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / f"runs/eval-v{os.environ.get('EVAL', '1')}/eval.json")
    options = dict(options)
    size = int(options.pop("max_particles", 60000))
    opponent = pywrap.read_opponent_net(os.environ["OPPNET"]) if os.environ.get("OPPNET") else None
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), guidance=guidance, options=options,
                          eval_weights=weights, max_particles=size, opponent_net=opponent)
    if os.environ.get("OPPTEAMS") and player.engine is not None:   # a team-aware network: told the team (ORACLE=1) or not
        import numpy as np
        saved = np.load(os.environ["OPPTEAMS"])
        board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
        rated = {str(p.get("name")): float(p["rating"]) for p in board["players"] if p.get("rating") is not None}
        index = saved["table"].shape[0] - 1   # the row for a team that is not named
        if os.environ.get("ORACLE") == "1" and team in rated:
            near = np.abs(saved["ratings"] - np.float32(rated[team]))
            if near.min() < 1e-2:
                index = int(near.argmin())
        player.engine.set_opponent_context(saved["table"][index])
    truth = FowBoard()
    rows = []
    for t in range(len(moves) + 1):
        player.observe(observation(truth, white))
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            player._clock, player._outputs = 120.0, None
            player._update_belief(120.0)
            if player.engine is None:
                break
            stored = player.engine.weight_of(truth.fen())
            truth_weight = 0.0
            if stored > 0:
                keys = [key for key, _ in player.engine.particles()]
                search = player.engine.search_weights()
                total = sum(search)
                placement, rest = truth.board_fen(), truth.fen().split()[1:3]
                for key, weight in zip(keys, search):
                    fen = key_to_fen(key).split()
                    if fen[0] == placement and fen[1:3] == rest:
                        truth_weight += weight / total
            rows.append((team, player.engine.particle_count(), truth_weight))
            player.record(played)
        truth.push(played)
    return rows

def sample(per_team: int, floor: float):
    cache = Path(__file__).with_name(f"belief-teams-sample-{per_team}-{int(floor)}.json")
    if cache.exists():
        return json.loads(cache.read_text())
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    strong = {team for team, value in rating.items() if value >= floor}
    taken = defaultdict(list)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            white, black = record.get("whitePlayerId"), record.get("blackPlayerId")
            if white in strong and black in strong and {names[white], names[black]} == {"Strongly Invisible", "Instructors"}:
                continue
            for team, seat_white in ((black, True), (white, False)):
                if team in strong and len(taken[team]) < per_team:
                    taken[team].append((record["moves"], seat_white, names[team]))
        if all(len(taken[team]) >= per_team for team in strong):
            break
    jobs = [job for team in taken for job in taken[team]]
    cache.write_text(json.dumps(jobs))
    return jobs

if __name__ == "__main__":
    per_team, floor, label, settings = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4:]
    guidance = {item.split("=")[0][6:]: float(item.split("=")[1]) for item in settings if item.startswith("guide.")}
    options = {item.split("=")[0]: float(item.split("=")[1]) for item in settings if not item.startswith("guide.")}
    jobs = [(moves, white, team, guidance, options) for moves, white, team in sample(per_team, floor)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=2) for row in game]
    by = defaultdict(list)
    for team, particles, weight in rows:
        by[team].append(weight)
    score = lambda ws: sum(math.log(max(w, 1e-6)) for w in ws) / len(ws)
    gone = lambda ws: sum(w <= 0 for w in ws) / len(ws)
    everything = [w for ws in by.values() for w in ws]
    out = {"label": label, "all": score(everything), "gone": gone(everything), "teams": {team: score(ws) for team, ws in by.items()}}
    tail = lambda limit: sum(w < limit for w in everything) / len(everything)
    out["below_0.001"], out["below_0.01"] = tail(0.001), tail(0.01)
    print(f"{label:34s} {len(jobs)} games, {len(everything)} moves | log truth weight {out['all']:7.3f} | truth gone {out['gone']:5.1%} | weight below 0.1% {tail(0.001):5.1%}, below 1% {tail(0.01):5.1%} | by team: " +
          ", ".join(f"{team[:14]} {value:.2f}" for team, value in sorted(out["teams"].items())))
    with open(Path(__file__).with_name("belief-teams-results.jsonl"), "a") as handle:
        handle.write(json.dumps(out) + "\n")

"""Is "my king is attacked right now" calibrated on ladder games?

Replays games through the candidate's belief and compares, at every own move, the belief's mass on
in-check particles (stored weights), the mass the search would use (after the network's corrections)
and the network's own number with the truth.
    FOW_ROOT=~/fow-sprint PYTHONPATH=. python check-ladder.py archive GAMES MIN_RATING   (seat facing strong teams)
    FOW_ROOT=~/fow-sprint PYTHONPATH=. python check-ladder.py own FOLDER TEAM            (a team's own saved games)
"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
BINS = [0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.01]

def one_game(job):
    moves, white = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    from sprint.search import pywrap
    options = {item.split("=")[0]: float(item.split("=")[1]) for item in os.environ.get("OPTS", "").split(",") if "=" in item}
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), max_particles=60000, options=options,
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v1/eval.json"))
    truth = FowBoard()
    rows = []
    for t in range(len(moves) + 1):
        view = observation(truth, white)
        player.observe(view)
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            player._clock, player._outputs = 120.0, None
            player._update_belief(120.0)
            if player.engine is None:
                break
            king = truth.king(white)
            attackers = list(truth.attackers(not white, king)) if king is not None else []
            hidden = bool(attackers) and all(view[a] == "?" for a in attackers)
            particles = player.engine.particles()
            search = player.engine.search_weights()
            stored_total = sum(w for _, w in particles) or 1.0
            search_total = sum(search) or 1.0
            stored = used = 0.0
            for (key, weight), s in zip(particles[:4000], search[:4000]):
                board = chess.Board(key_to_fen(key))
                k = board.king(white)
                if k is not None and board.is_attacked_by(not white, k):
                    stored += weight
                    used += s
            covered_stored = sum(w for _, w in particles[:4000]) or 1.0
            covered_search = sum(search[:4000]) or 1.0
            outputs = player._outputs or {}
            net = float(outputs["check"]) if "check" in outputs else -1.0
            rows.append((stored / covered_stored, used / covered_search, net, bool(attackers), hidden, len(particles)))
            player.record(played)
        truth.push(played)
    return rows

def archive(games: int, floor: float):
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    jobs = []
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            white, black = rating.get(record.get("whitePlayerId"), 0), rating.get(record.get("blackPlayerId"), 0)
            if black >= floor:
                jobs.append((record["moves"], True))
            elif white >= floor:
                jobs.append((record["moves"], False))
            if len(jobs) >= games:
                return jobs
    return jobs

def own(folder: Path, team: str):
    jobs = []
    for path in sorted(folder.glob("*.json")):
        game = json.loads(path.read_text())
        jobs.append(([frame["move"] for frame in game["frames"][1:]], game["white"] == team))
    return jobs

if __name__ == "__main__":
    jobs = archive(int(sys.argv[2]), float(sys.argv[3])) if sys.argv[1] == "archive" else own(Path(sys.argv[2]).expanduser(), sys.argv[3])
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=2) for row in game]
    n = len(rows)
    print(f"{' '.join(sys.argv[1:])}: {n} moves from {len(jobs)} games; king attacked in {sum(r[3] for r in rows) / n:.1%} (unseen attacker {sum(r[4] for r in rows) / n:.1%})")
    for title, col in (("the belief's own mass", 0), ("the mass the search uses", 1), ("the network's number", 2)):
        print(f"  by {title}:")
        for i in range(len(BINS) - 1):
            g = [r for r in rows if BINS[i] <= r[col] < BINS[i + 1]]
            if len(g) >= 15:
                print(f"     {BINS[i]:5.3f}-{BINS[i + 1]:4.2f}: {len(g):6d} moves | said {sum(r[col] for r in g) / len(g):6.1%} | attacked {sum(r[3] for r in g) / len(g):6.1%} | by an unseen piece {sum(r[4] for r in g) / len(g):6.1%}")

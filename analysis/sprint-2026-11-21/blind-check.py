"""What the `blind` root term does in our own ladder games: replayed through the bot with our real moves, at
each of our turns how large the term is, how often it changes the choice, and what the changed choices are.
    PYTHONPATH=. python blind-check.py GAMES_DIR ACTIVE.json LIMIT NAME=VALUE,...
"""
import glob, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}


def one_game(job):
    path, scale, extra = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation
    d = json.loads(Path(path).read_text())
    white = d["white"] == "Preface"
    moves = [frame["move"] for frame in d["frames"][1:]]
    torch.set_num_threads(1)
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, budget_scale=scale, log=log,
                          options={**BASE, **{k: v for k, v in extra.items() if k != "eval"}},
                          eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{int(extra.get('eval', 1))}/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]))
    truth = FowBoard()
    rows = []
    strength = float(extra.get("blind", 0.0))
    for t, uci in enumerate(moves[:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            move = player.choose(100.0)
            line = [text for text in log.getvalue().splitlines() if text.startswith("{")]
            stats = json.loads(line[-1]) if line else {}
            log.seek(0); log.truncate()
            decision = player.engine.last_decision() if player.engine is not None else {}
            top = [e for e in decision.get("top", []) if e.get("f")]
            if top and "b" in top[0]:
                with_term = max(top, key=lambda e: e["q"])
                without = max(top, key=lambda e: e["q"] + strength * e["b"])
                rows.append({"id": d["id"], "ply": t, "fen": truth.fen(), "move": move.uci(), "played": uci, "b": with_term["b"],
                             "largest": max(e["b"] for e in top), "changed": with_term["m"] != without["m"], "without": without["m"],
                             "b_without": without["b"], "seconds": (stats.get("ms") or 0) / 1000.0, "nodes": stats.get("nodes"), "budget": stats.get("budget")})
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games, active, limit = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    extra = dict((item.split("=")[0], float(item.split("=")[1])) for item in sys.argv[4].split(",") if "=" in item)
    rating = {k: v[1] for k, v in json.loads(active.read_text()).items()}
    paths = []
    for path in sorted(glob.glob(str(Path(games) / "*.json"))):
        d = json.loads(Path(path).read_text())
        other = d["black"] if d["white"] == "Preface" else d["white"]
        if rating.get(other, 1500.0) >= 1900:
            paths.append(path)
    jobs = [(path, float(os.environ.get("SCALE", 0.45)), extra) for path in paths[:limit]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 12))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    n = len(rows)
    print(f"{len(jobs)} games, {n} of our moves | the term is above 0.005 for some move in {sum(r['largest'] > 0.005 for r in rows) / n:.0%}, above 0.02 in {sum(r['largest'] > 0.02 for r in rows) / n:.0%} | "
          f"mean of the largest {sum(r['largest'] for r in rows) / n:.4f} | the choice changes in {sum(r['changed'] for r in rows) / n:.1%} | mean seconds {sum(r['seconds'] or 0 for r in rows) / n:.2f}")
    for r in [r for r in rows if r["changed"]][:25]:
        print(f"   {r['id']} ply {r['ply']}: {r['without']} (term {r['b_without']:.3f}) -> {r['move']} (term {r['b']:.3f}) | played then {r['played']} | {r['fen']}")

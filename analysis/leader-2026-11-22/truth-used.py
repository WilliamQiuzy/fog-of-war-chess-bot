"""When a depth is cut short and the decision stands on the particles it finished (heaviest first): is the true
position among them?  Replays our ladder games through v10 at match-like time; at each of our turns the size of
the belief, how many particles the decision used, and the true position's rank by weight in the belief.
For beliefs that fit the search set (no thinning) the used particles are exactly the heaviest `used`.
    PYTHONPATH=. python truth-used.py TEAM.jsonl GAMES [SCALE]
One-off analysis script, not repository code.
"""
import io, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}


def one(job):
    game, scale = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import board_key
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    white = game["side"] == "white"
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=log,
                          budget_scale=scale, options=V9, eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")), guidance={"weight_strength": 0.0})
    truth = FowBoard()
    rows = []
    for t, uci in enumerate(game["moves"][:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            player.choose(100.0)
            if player.engine is None:
                break
            lines = [text for text in log.getvalue().splitlines() if text.startswith("{")]
            stats = json.loads(lines[-1]) if lines else {}
            log.seek(0); log.truncate()
            decision = player.engine.last_decision()
            particles = player.engine.particles()
            key = board_key(truth)
            total = sum(w for _, w in particles)
            mine = next((w for k, w in particles if k == key), 0.0)
            rank = sum(w > mine for _, w in particles) if mine > 0 else None
            rows.append({"n": len(particles), "used": decision.get("used"), "searched": decision.get("searched"), "depth": decision.get("depth"),
                         "started": decision.get("started"), "rank": rank, "weight": mine / total if total else 0.0})
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    random.Random(13).shuffle(games)
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    jobs = [(g, scale) for g in games[:int(sys.argv[2])]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool:
        rows = [r for g in pool.map(one, jobs) for r in g]
    print(f"{len(jobs)} games, {len(rows)} decisions")
    for label, lo, hi in (("up to 20", 1, 20), ("21-200", 21, 200), ("201-2000", 201, 2000), ("over 2000", 2001, 10**9)):
        sub = [r for r in rows if lo <= r["n"] <= hi]
        if not sub:
            continue
        cut = [r for r in sub if r["used"] is not None and r["searched"] and r["used"] < r["searched"]]
        line = f"   belief {label:10s}: {len(sub):5d} decisions ({len(sub) / len(rows):.0%}); a cut depth decides in {len(cut) / len(sub):.0%}"
        if cut:
            share = sum(r["used"] / r["searched"] for r in cut) / len(cut)
            line += f", on {share:.0%} of the search set on average"
            exact = [r for r in cut if r["n"] <= 2000 and r["rank"] is not None]
            if exact:
                inside = sum(r["rank"] < r["used"] for r in exact)
                line += f"; the true position is among the particles used in {inside} of {len(exact)} ({inside / len(exact):.0%})"
            thinned = [r for r in cut if r["n"] > 2000]
            if thinned:
                line += f"; median weight of the true position {sorted(r['weight'] for r in thinned)[len(thinned) // 2]:.4%}, median rank {sorted((r['rank'] if r['rank'] is not None else 10**9) for r in thinned)[len(thinned) // 2]}"
        print(line)

"""Is the belief too sure of itself?  Replays our ladder games through v9's belief and, at each of our turns,
scores the weight of the true position after raising every particle's weight to a power t and renormalising:
log(w_true^t / sum_i w_i^t).  t = 1 is the belief as it is, t = 0 every particle alike.  A calibrated belief
scores best at t = 1; one that is overconfident scores best below it.
    PYTHONPATH=. python temper.py TEAM.jsonl GAMES MIN_VERSION [OUT.json]
One-off analysis script, not repository code.
"""
import io, json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
POWERS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]


def one(game):
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import board_key
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    white = game["side"] == "white"
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(),
                          budget_scale=0.05, options=V9, eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    truth = FowBoard()
    rows = []
    for t, uci in enumerate(game["moves"][:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            player.choose(100.0)
            if player.engine is None:
                break
            particles = player.engine.particles()
            key = board_key(truth)
            total = sum(w for _, w in particles)
            mine = next((w for k, w in particles if k == key), 0.0)
            if total > 0 and len(particles) > 1:
                row = {"ply": t, "n": len(particles), "found": mine > 0}
                if mine > 0:
                    row["scores"] = [p * math.log(mine / total) - math.log(sum((w / total) ** p for _, w in particles if w > 0)) for p in POWERS]
                rows.append(row)
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    games = [g for g in games if g[g["side"] + "Version"] >= int(sys.argv[3])]
    random.Random(9).shuffle(games)
    games = games[:int(sys.argv[2])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool:
        rows = [r for g in pool.map(one, games) for r in g]
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps(rows))
    found = [r for r in rows if r["found"]]
    print(f"{len(games)} games, {len(rows)} decisions with more than one particle; the true position is in the belief at {len(found)} ({len(found) / max(1, len(rows)):.1%})")
    for bucket, test in (("all", lambda r: True), ("under 100 particles", lambda r: r["n"] < 100), ("100-1999", lambda r: 100 <= r["n"] < 2000), ("2000 and more", lambda r: r["n"] >= 2000)):
        sub = [r for r in found if test(r)]
        if not sub:
            continue
        means = [sum(r["scores"][k] for r in sub) / len(sub) for k in range(len(POWERS))]
        best = max(range(len(POWERS)), key=lambda k: means[k])
        print(f"   {bucket:20s} ({len(sub):5d}): " + "  ".join(f"t={p:.1f}: {m:+.3f}" for p, m in zip(POWERS, means)) + f"   best t = {POWERS[best]:.1f}")

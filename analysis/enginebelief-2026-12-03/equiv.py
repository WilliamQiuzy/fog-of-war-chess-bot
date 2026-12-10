"""Does a packaged bot choose as another one does?  Run inside an unpacked package (cwd and PYTHONPATH = its folder):
replays ladder games through the package's own HybridPlayer at a fixed depth and seed, one line per decision.

    python equiv.py OUT.jsonl GAME.json [GAME.json ...]
"""
import io, json, sys
from pathlib import Path

import chess

sys.path.insert(0, ".")
from sprint.bot.hybrid_bot import HybridPlayer
from sprint.bot.model_io import load_net
from sprint.bot.search_bot import load_eval_weights, load_opponent_net

OPTIONS = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
           "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
           "prior_threads": 1, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
           "unaware": 0.3, "max_depth": 2}
model = load_net(Path("model.pt"))
weights = load_eval_weights(Path("eval.json"), "equiv")
opponent = load_opponent_net(Path("opp.bin"), "equiv")
out = open(sys.argv[1], "w")
for path in sys.argv[2:]:
    game = json.loads(Path(path).read_text())
    white = game["white"] == "Preface"
    side, frames = "white" if white else "black", game["frames"]
    log = io.StringIO()
    player = HybridPlayer(white, model, seed=7, threads=1, log=log, budget_scale=1.0, options=dict(OPTIONS), variety=6,
                          guidance={"weight_strength": 0.0}, eval_weights=weights, opponent_net=opponent, repertoire="slav")
    for t, frame in enumerate(frames):
        if t + 1 >= len(frames) or player.engine is None:
            break
        player.observe(frame[side])
        if (t % 2 == 0) != white:
            continue
        pick = player.choose(frame["clocks"][0 if white else 1]).uci()
        decision = player.engine.last_decision()
        top = [[e["m"], round(e["v"], 6), round(e.get("l", 0.0), 6)] for e in decision.get("top", [])[:6]]
        out.write(json.dumps({"id": Path(path).stem, "ply": t, "pick": pick, "depth": decision.get("depth"), "particles": len(player.engine.particles()), "top": top}) + "\n")
        player.record(chess.Move.from_uci(frames[t + 1]["move"]))
    problems = [line for line in log.getvalue().splitlines() if "problem" in line]
    out.write(json.dumps({"id": Path(path).stem, "problems": problems[:3], "fallbacks": getattr(player, "fallbacks", None)}) + "\n")
out.close()

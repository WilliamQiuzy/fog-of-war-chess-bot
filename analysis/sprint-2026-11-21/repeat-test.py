"""Our drawn ladder games: at our last moves, does v9 with `repetition_draw` still repeat?
    PYTHONPATH=. OPPNET=... python repeat-test.py SHARE GAME_ID...
"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path.home() / "fow-sprint"
V9 = {"risk_rule": 2, "risk_strength": 1, "loss_tolerance": 0, "prior_bonus": 0.15, "aversion": 3, "tt_megabytes": 64, "null_reduction": 2,
      "late_reduction": 1, "belief_particles": 40000, "prior_eval_strength": 0.75, "prior_floor": 0.05, "prior_check_weight": 0.4,
      "partial_second": 1, "prior_threads": 2, "time_share": 0.05, "time_base": 1.2, "time_cap": 12, "unaware": 0.3, "deepen_fraction": 0.15}
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9}


def one(job):
    game_id, share = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    game = json.loads((ROOT / "data/ladder/games" / f"{game_id}.json").read_text())
    white = game["white"] == "Preface"
    side = "white" if white else "black"
    frames = game["frames"]
    moves = [f["move"] for f in frames[1:]]
    torch.set_num_threads(1)
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(),
                          options={**V9, "repetition_draw": share, "repetition_draw_from": float(os.environ.get("FROM", 0.0)), "aversion": float(os.environ.get("AVERSION", 3))}, eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]))
    own = [t for t in range(len(moves)) if (t % 2 == 0) == white]
    watch = set(own[-4:])
    out = []
    for t in range(len(moves)):
        player.observe(frames[t][side])
        if (t % 2 == 0) == white:
            clock = frames[t]["clocks"][0 if white else 1]
            if t in watch:
                move = player.choose(clock)
                top = {e["m"]: e for e in player.engine.last_decision()["top"]}
                mine, theirs = top[move.uci()], top.get(moves[t])
                out.append(f"ply {t}: game {moves[t]}" + (f" (seen before {theirs['r']}x, value {theirs['v']:+.2f})" if theirs else "") +
                           f" -> now {move.uci()} (seen before {mine['r']}x, value {mine['v']:+.2f})")
            else:
                player._clock, player._outputs = clock, None
                player._update_belief(clock)
            player.record(chess.Move.from_uci(moves[t]))
    b = frames[-1]["board"]
    balance = sum(VALUE.get(c.lower(), 0) * (1 if c.isupper() == white else -1) for c in b)
    return f"{game_id} vs {(game['black'] if white else game['white'])[:16]} (final material {balance:+d}), repetition_draw={share}: " + " | ".join(out)


if __name__ == "__main__":
    jobs = [(g, s) for g in sys.argv[2:] for s in (0.0, float(sys.argv[1]))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)

"""Where the true position goes missing: not in the belief at all, or in the belief but not in the set the search
looks at — by the size of the belief.  Same sample and replay as belief-teams.py.
    PYTHONPATH=. python belief-where.py PER_TEAM MIN_RATING [NAME=VALUE]...
"""
import importlib.util, io, json, math, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("belief_teams", HERE / "belief-teams.py")
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
ROOT = bt.ROOT

def one_game(job):
    moves, white, team, options = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / f"runs/eval-v{os.environ.get('EVAL', '1')}/eval.json")
    options = dict(options)
    size = int(options.pop("max_particles", 40000))
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), options=options, eval_weights=weights, max_particles=size)
    truth = FowBoard()
    rows = []
    lost_at = None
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
            count = player.engine.particle_count()
            stored = player.engine.weight_of(truth.fen())
            in_set = 0.0
            if stored > 0:
                keys = [key for key, _ in player.engine.particles()]
                search = player.engine.search_weights()
                total = sum(search)
                placement, rest = truth.board_fen(), truth.fen().split()[1:3]
                for key, weight in zip(keys, search):
                    fen = key_to_fen(key).split()
                    if fen[0] == placement and fen[1:3] == rest:
                        in_set += weight / total
            elif lost_at is None:
                lost_at = (t, count)
            if stored > 0:
                lost_at = None
            rows.append((count, stored > 0, in_set, lost_at is not None and lost_at[0] == t, len(moves) - t))
            player.record(played)
        truth.push(played)
    return rows

if __name__ == "__main__":
    per_team, floor = int(sys.argv[1]), float(sys.argv[2])
    options = {item.split("=")[0]: float(item.split("=")[1]) for item in sys.argv[3:]}
    jobs = [(moves, white, team, options) for moves, white, team in bt.sample(per_team, floor)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 40))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=2) for row in game]
    n = len(rows)
    print(f"{n} moves | truth not in the belief {sum(not r[1] for r in rows) / n:.1%} | in the belief but not in the search set {sum(r[1] and r[2] <= 0 for r in rows) / n:.1%}")
    for low, high in ((1, 200), (200, 2000), (2000, 10000), (10000, 39999), (39999, 10 ** 9)):
        g = [r for r in rows if low <= r[0] < high]
        if not g:
            continue
        inside = [r[2] for r in g if r[2] > 0]
        print(f"  belief {low:6d}-{min(high, 99999):6d}: {len(g):6d} moves ({len(g) / n:4.0%}) | not in the belief {sum(not r[1] for r in g) / len(g):6.1%} | in it, not in the search set {sum(r[1] and r[2] <= 0 for r in g) / len(g):6.1%}"
              f" | first lost here {sum(r[3] for r in g):4d} | median search weight when there {sorted(inside)[len(inside) // 2] if inside else 0:.4f}")
    lost = [r for r in rows if r[3]]
    print(f"  the truth first leaves the belief {len(lost)} times in {len(jobs)} games; belief size at that moment: " +
          ", ".join(f"{label} {sum(low <= r[0] < high for r in lost)}" for label, low, high in (("<200", 0, 200), ("200-2000", 200, 2000), ("2000-10000", 2000, 10000), ("10000-39999", 10000, 39999), ("at the cap", 39999, 10 ** 9))))

"""How concentrated is a large belief?  Share of the weight on its heaviest 256 / 1024 / 4096 particles, by belief size,
replaying seats with the learned opponent model.   FOW_ROOT=... OPPNET=... python weight-share.py SAMPLE.json GAMES"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess, torch
ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
def one(job):
    moves, white, team = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, log=io.StringIO(),
                          options={"belief_particles": 40000, "prior_floor": 0.05, "prior_threads": 1},
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]))
    truth = FowBoard(); rows = []
    for t in range(len(moves)):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            player._clock, player._outputs = 120.0, None
            player._update_belief(120.0)
            if player.engine is None:
                break
            weights = sorted((w for _, w in player.engine.particles()), reverse=True)
            total = sum(weights)
            if len(weights) >= 2000:
                rows.append((len(weights), sum(weights[:256]) / total, sum(weights[:1024]) / total, sum(weights[:4096]) / total))
            player.record(played)
        truth.push(played)
    return rows
if __name__ == "__main__":
    jobs = [tuple(j) for j in json.loads(Path(sys.argv[1]).read_text())][:int(sys.argv[2])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 8))) as pool:
        rows = [r for game in pool.map(one, jobs) for r in game]
    q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))]
    for low, high in ((2000, 10000), (10000, 39999), (39999, 10 ** 9)):
        g = [r for r in rows if low <= r[0] < high]
        if g:
            print(f"belief {low:6d}-{min(high, 99999):6d}: {len(g):5d} moves | weight on the heaviest 256: median {q([r[1] for r in g], .5):5.1%}, lowest tenth {q([r[1] for r in g], .1):5.1%} | 1024: {q([r[2] for r in g], .5):5.1%}, {q([r[2] for r in g], .1):5.1%} | 4096: {q([r[3] for r in g], .5):5.1%}, {q([r[3] for r in g], .1):5.1%}")

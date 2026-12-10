"""Replay one seat position of seat-detail and show the whole decision.
    PYTHONPATH=. python seat-replay.py SAMPLE.json SCALE "FEN" NAME=VALUE,... [NAME=VALUE,...]
"""
import io, json, os, sys
from pathlib import Path
import chess
import torch
from sprint.bot.hybrid_bot import HybridPlayer
from sprint.bot.model_io import load_net
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, observation
ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}
sample, scale, fen = json.loads(Path(sys.argv[1]).read_text()), float(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1)
for moves, white, team in sample:
    truth = FowBoard(); hit = None
    for t, uci in enumerate(moves):
        if (t % 2 == 0) == white and truth.fen() == fen:
            hit = t; break
        truth.push(chess.Move.from_uci(uci))
    if hit is None:
        continue
    for label in sys.argv[4:]:
        extra = dict((item.split("=")[0], float(item.split("=")[1])) for item in label.split(",") if "=" in item)
        player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, budget_scale=scale, log=io.StringIO(),
                              options={**BASE, **{k: v for k, v in extra.items() if k != "eval"}},
                              eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{int(extra.get('eval', 1))}/eval.json"))
        truth = FowBoard()
        for t in range(hit + 1):
            player.observe(observation(truth, white))
            if t == hit:
                break
            played = chess.Move.from_uci(moves[t])
            if (t % 2 == 0) == white:
                player.choose(100.0)
                player.record(played)
            truth.push(played)
        move = player.choose(100.0)
        d = player.engine.last_decision()
        stats = json.loads(player.log.getvalue().splitlines()[-1])
        print(f"{team} ply {hit} [{label[-60:]}]: chooses {move.uci()}; the team played {moves[hit]} | depth {stats['depth']} used {stats['used']} of {stats['particles']} | value {stats['value']} p_loss {stats['p_loss']} min_p_loss {stats.get('min_p_loss')}")
        for e in sorted(d["top"], key=lambda e: -e.get("q", e["v"]))[:7]:
            print(f"    {e['m']:6s} score {e.get('q', 0):+.3f} value {e['v']:+.3f} | king loss: particles {e['l']:.4f} net {e['o']:.4f} used {e['c']:.4f} | hidden check {e['h']:.3f} prior {e['p']:.2f} contender {e['f']}")
        other = next((e for e in d["top"] if e["m"] == moves[hit]), None)
        if other:
            print(f"    team's {other['m']:6s} score {other.get('q', 0):+.3f} value {other['v']:+.3f} | king loss: particles {other['l']:.4f} net {other['o']:.4f} used {other['c']:.4f} contender {other['f']}")
    break

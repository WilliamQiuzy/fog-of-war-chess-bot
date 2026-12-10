"""Replay one saved ladder game through the bot's belief up to a ply and show what it thinks there.
    PYTHONPATH=. python replay-decision.py GAME.json TEAM PLY [NAME=VALUE ...]     (PLY: the ply at which TEAM is to move)
"""
import io, json, os, sys
from pathlib import Path
import chess
import torch
from sprint.bot.hybrid_bot import HybridPlayer
from sprint.bot.model_io import load_net
from sprint.search import pywrap
from sprint.search.testkit import key_to_fen

ROOT = Path.home() / "fow-sprint"
V7 = {"risk_rule": 2, "risk_strength": 1, "loss_tolerance": 0, "prior_bonus": 0.15, "aversion": 2, "tt_megabytes": 64, "null_reduction": 2,
      "late_reduction": 1, "belief_particles": 40000, "prior_eval_strength": 0.75, "prior_floor": 0.05, "prior_check_weight": 0.4,
      "partial_second": 1, "prior_threads": 4, "time_share": 0.05, "time_base": 1.2, "time_cap": 12}
game = json.loads(Path(sys.argv[1]).read_text())
team, target = sys.argv[2], int(sys.argv[3])
extra = {item.split("=")[0]: float(item.split("=")[1]) for item in sys.argv[4:]}
seed = int(extra.pop("seed", 1))
scale = extra.pop("scale", 1.0)
eval_name = f"eval-v{int(extra.pop('eval', 1))}"
white = game["white"] == team
side = "white" if white else "black"
torch.set_num_threads(2)
player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=seed, threads=2, log=io.StringIO(), budget_scale=scale,
                      options={**V7, **extra}, eval_weights=pywrap.read_eval_weights(ROOT / f"runs/{eval_name}/eval.json"),
                      opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]) if os.environ.get("OPPNET") else None)
WATCH = []
frames = game["frames"]
for t, frame in enumerate(frames):
    player.observe(frame[side])
    if t == target:
        break
    if (t % 2 == 0) == white:
        clock = frame["clocks"][0 if white else 1]
        player._clock, player._outputs = clock, None
        player._update_belief(clock)
        player.record(chess.Move.from_uci(frames[t + 1]["move"]))
frame = frames[target]
clock = frame["clocks"][0 if white else 1]
move = player.choose(clock)
decision = player.engine.last_decision()
stats = json.loads(player.log.getvalue().splitlines()[-1])
print(f"ply {target}, clock {clock:.0f}s: played in the game {frames[target + 1]['move']}; now chooses {move.uci()} | depth {stats['depth']} particles {stats['particles']} used {stats['used']} ms {stats['ms']:.0f}")
print("true board | our view")
for rank in range(7, -1, -1):
    print("   ", frame["board"][rank * 8:rank * 8 + 8], "  ", frame[side][rank * 8:rank * 8 + 8])
top = sorted(decision["top"], key=lambda e: -e.get("q", e["v"]))
for entry in top[:8]:
    print(f"   {entry['m']:6s} score {entry.get('q', 0):+.3f} value {entry['v']:+.3f} p_loss {entry['l']:.3f} net-risk {entry['o']:.3f} prior {entry['p']:.2f} repeats {entry['r']}")
played = next((e for e in decision["top"] if e["m"] == frames[target + 1]["move"]), None)
if played:
    print(f"   the move played: {played['m']} score {played.get('q', 0):+.3f} value {played['v']:+.3f} p_loss {played['l']:.3f}")

from sprint.search.testkit import key_to_fen
import collections
weights = player.engine.search_weights()
total = sum(weights)
truth_placement = None
import chess as _c
board_now = frames[target]["board"]
on = collections.Counter()
attacked = 0.0
share = 0.0
for (key, _), weight in zip(player.engine.particles(), weights):
    fen = key_to_fen(key)
    b = _c.Board(fen)
    placement = "".join((b.piece_at(sq).symbol() if b.piece_at(sq) else "-") for sq in range(64))
    if placement == board_now:
        share += weight / total
    for sq in WATCH:
        piece = b.piece_at(sq)
        if piece is not None and piece.color != (not white) == False:
            pass
    for sq, piece in b.piece_map().items():
        if piece.color != white and piece.piece_type != _c.PAWN:
            on[(piece.symbol(), _c.square_name(sq))] += weight / total
    queen = [sq for sq, piece in b.piece_map().items() if piece.color == white and piece.piece_type == _c.QUEEN]
    if queen and b.is_attacked_by(not white, queen[0]):
        attacked += weight / total
print(f"weight on the true placement {share:.4f} | weight in which our queen is attacked {attacked:.3f}")
print("where the belief puts the enemy pieces:", ", ".join(f"{sym}{sq} {w:.2f}" for (sym, sq), w in on.most_common(24)))

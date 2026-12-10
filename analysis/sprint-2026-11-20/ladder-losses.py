"""Our ladder losses of one version: the move after which the first piece was lost for good, and what the bot
would play there under other settings.
    PYTHONPATH=. python ladder-losses.py VERSION "label:NAME=VALUE,..." ...
"""
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess
import torch

ROOT = Path.home() / "fow-sprint"
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
NETS = {1: "opp-a", 2: "opp-q"}
V7 = {"risk_rule": 2, "risk_strength": 1, "loss_tolerance": 0, "prior_bonus": 0.15, "aversion": 2, "tt_megabytes": 64, "null_reduction": 2,
      "late_reduction": 1, "belief_particles": 40000, "prior_eval_strength": 0.75, "prior_floor": 0.05, "prior_check_weight": 0.4,
      "partial_second": 1, "prior_threads": 2, "time_share": 0.05, "time_base": 1.2, "time_cap": 12}

def balance(board, white):
    return sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.isalpha())

def turning_point(game, white):
    """Ply of our move after which the balance fell by a piece or more and never came back."""
    frames = game["frames"]
    offset = 0 if white else 1
    for t in range(offset, len(frames) - 3, 2):
        before = balance(frames[t]["board"], white)
        after = balance(frames[t + 2]["board"], white)       # after our move and their reply
        later = min(balance(f["board"], white) for f in frames[t + 2:t + 7])
        if after <= before - 3 and later <= before - 3 and before >= -2:
            return t
    return None

def one(job):
    path, settings = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard
    torch.set_num_threads(1)
    game = json.loads(Path(path).read_text())
    white = game["white"] == "Preface"
    target = turning_point(game, white)
    name = f"{Path(path).stem} vs {(game['black'] if white else game['white'])[:16]} as {'W' if white else 'B'}"
    if target is None:
        return name, None, []
    side = "white" if white else "black"
    frames = game["frames"]
    truth = FowBoard()
    for f in frames[1:target + 1]:
        truth.push(chess.Move.from_uci(f["move"]))
    out = []
    for label, extra in settings:
        extra = dict(extra)
        scale = extra.pop("scale", 1.0)
        eval_name = f"eval-v{int(extra.pop('eval', 1))}"
        net = NETS.get(int(extra.pop("net", 0)))   # net=1: the learned opponent model opp-a, net=2: the distilled opp-q
        player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(), budget_scale=scale,
                              options={**V7, **extra}, eval_weights=pywrap.read_eval_weights(ROOT / f"runs/{eval_name}/eval.json"),
                              opponent_net=pywrap.read_opponent_net(ROOT / "runs" / net / "opp.bin") if net else None)
        for t, frame in enumerate(frames):
            player.observe(frame[side])
            if t == target:
                break
            if (t % 2 == 0) == white:
                clock = frame["clocks"][0 if white else 1]
                player._clock, player._outputs = clock, None
                player._update_belief(clock)
                player.record(chess.Move.from_uci(frames[t + 1]["move"]))
        move = player.choose(frames[target]["clocks"][0 if white else 1])
        stats = json.loads(player.log.getvalue().splitlines()[-1])
        after = truth.copy(); after.push(move)
        king = after.king(white)
        lost = king is None or after.is_attacked_by(not white, king)
        victim = truth.piece_at(move.to_square)
        took = {1: 100, 2: 320, 3: 330, 4: 500, 5: 950}.get(victim.piece_type, 0) if victim is not None else 0
        net = -1000 if lost else took - pywrap.capture_gain(after.fen())
        out.append((label, move.uci(), stats.get("depth"), stats.get("used"), stats.get("particles"), net))
    played = frames[target + 1]["move"]
    return name, (target, played, balance(frames[target]["board"], white)), out

if __name__ == "__main__":
    version = int(sys.argv[1])
    settings = []
    for item in sys.argv[2:]:
        label, _, rest = item.partition(":")
        settings.append((label, {kv.split("=")[0]: float(kv.split("=")[1]) for kv in rest.split(",") if "=" in kv}))
    jobs = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) == version and g["result"] == ("0-1" if white else "1-0"):
            jobs.append((str(path), settings))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, turn, rows in pool.map(one, jobs):
            if turn is None:
                print(f"{name}: no single move after which a piece was lost for good")
                continue
            print(f"{name}: ply {turn[0]}, balance {turn[2]:+d}, played {turn[1]}")
            for label, move, depth, used, particles, net in rows:
                print(f"     {label:26s} -> {move:6s} {'(same)' if move == turn[1] else '      '} depth {depth} on {used} of {particles} particles | true net of that move {net:+5d} cp")

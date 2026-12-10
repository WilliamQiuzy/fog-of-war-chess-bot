"""What kind of piece do we lose that strong teams do not?  One setting of our bot in strong teams' seats (the
sample of seat-material.py), with every position kept: the true position, what the team and our bot played, and
what our search thought of both moves.
    PYTHONPATH=. python seat-detail.py SAMPLE.json SCALE OUT.json NAME=VALUE[,NAME=VALUE]
"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
KEPT = ("depth", "particles", "used", "value", "p_loss", "ms")

def one_game(job):
    moves, white, team, scale, extra, opponent = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, budget_scale=scale, log=log,
                          options={**BASE, **{k: v for k, v in extra.items() if k != "eval"}},
                          eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{int(extra.get('eval', 1))}/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]) if os.environ.get("OPPNET") else None)
    if os.environ.get("OPPTEAMS") and player.engine is not None:
        # A team-aware network: told who sits opposite (ORACLE=1; the sample then carries the opponent's name as a
        # fourth entry, see seat-opponents.py) or told nothing.
        import numpy as np
        saved = np.load(os.environ["OPPTEAMS"])
        index = saved["table"].shape[0] - 1
        if os.environ.get("ORACLE") == "1" and opponent is not None:
            board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
            rated = {str(p.get("name")): float(p["rating"]) for p in board["players"] if p.get("rating") is not None}
            if opponent in rated:
                near = np.abs(saved["ratings"] - np.float32(rated[opponent]))
                if near.min() < 1e-2:
                    index = int(near.argmin())
        player.engine.set_opponent_context(saved["table"][index])
    truth = FowBoard()

    def judge(move):
        victim = truth.piece_at(move.to_square)
        took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
        after = truth.copy()
        after.push(move)
        king = after.king(white)
        if king is None or after.is_attacked_by(not white, king):
            return True, took - 1000
        return False, took - pywrap.capture_gain(after.fen())

    def sound(move):
        """As judge, but a capture that leaves the capturer's own king to be taken is no capture (a king cannot take
        a guarded piece, a pinned piece cannot take at all), and a promotion counts as the material it makes."""
        victim = truth.piece_at(move.to_square)
        took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
        if move.promotion:
            took += VALUE[move.promotion] - 100
        after = truth.copy()
        after.push(move)
        king = after.king(white)
        if king is None or after.is_attacked_by(not white, king):
            return True, took - 1000
        worst = 0
        for reply in fow_moves(after):
            target = after.piece_at(reply.to_square)
            if target is None or target.color != white:
                continue
            nxt = after.copy()
            nxt.push(reply)
            theirs = nxt.king(not white)
            if theirs is None or nxt.is_attacked_by(white, theirs):
                continue   # I take the king
            worst = max(worst, VALUE[target.piece_type] - pywrap.capture_gain(nxt.fen()))
        return False, took - worst

    rows = []
    for t in range(len(moves) + 1):
        view = observation(truth, white)
        player.observe(view)
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            best = max(judge(move)[1] for move in fow_moves(truth))
            best2 = max(sound(move)[1] for move in fow_moves(truth))
            move = player.choose(100.0)
            line = [text for text in log.getvalue().splitlines() if text.startswith("{")]
            stats = json.loads(line[-1]) if line else {}
            top = {entry["m"]: entry for entry in stats.get("top", [])}
            held = player.engine is not None and player.engine.weight_of(truth.fen()) > 0   # the true position is one of the particles
            share = 0.0   # of the search's weight that is on positions with the true placement
            if held:
                from sprint.search.testkit import key_to_fen
                placement, rest = truth.board_fen(), truth.fen().split()[1:3]
                weights = player.engine.search_weights()
                total = sum(weights)
                for (key, _), weight in zip(player.engine.particles(), weights):
                    fen = key_to_fen(key).split()
                    if fen[0] == placement and fen[1:3] == rest:
                        share += weight / total
            rows.append({"team": team, "ply": t, "fen": truth.fen(), "view": view, "best": best, "played": played.uci(), "theirs": judge(played),
                         "move": move.uci(), "ours": judge(move), "best2": best2, "theirs2": sound(played), "ours2": sound(move), "stats": {k: stats.get(k) for k in KEPT}, "held": held, "share": share,
                         "mine": top.get(move.uci()), "other": top.get(played.uci()), "listed": len(top)})
            log.seek(0); log.truncate()
            player.record(played)
        truth.push(played)
    return rows

if __name__ == "__main__":
    sample, scale, out = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    extra = dict((item.split("=")[0], float(item.split("=")[1])) for item in sys.argv[4].split(",") if "=" in item)
    jobs = [(entry[0], entry[1], entry[2], scale, extra, entry[3] if len(entry) > 3 else None) for entry in json.loads(sample.read_text())]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 24))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    out.write_text(json.dumps({"setting": sys.argv[4], "rows": rows}))
    n = len(rows)
    lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
    print(f"{n} positions | avoidable piece loss per 1000: team {1000 * sum(lose(r['theirs'], r['best']) for r in rows) / n:.1f}, ours {1000 * sum(lose(r['ours'], r['best']) for r in rows) / n:.1f}"
          f" | king: team {1000 * sum(r['theirs'][0] for r in rows) / n:.1f}, ours {1000 * sum(r['ours'][0] for r in rows) / n:.1f}")

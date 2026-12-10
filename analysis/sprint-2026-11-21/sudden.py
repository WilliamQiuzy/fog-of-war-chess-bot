"""Our king lost from level material: what did v9's belief know at the last move?
    PYTHONPATH=. OPPNET=... python sudden.py GAME_ID...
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


def one(game_id):
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard
    game = json.loads((ROOT / "data/ladder/games" / f"{game_id}.json").read_text())
    white = game["white"] == "Preface"
    side = "white" if white else "black"
    frames = game["frames"]
    moves = [f["move"] for f in frames[1:]]
    # our last move: the last ply at which we were to move
    target = len(moves) - 1 if ((len(moves) - 1) % 2 == 0) == white else len(moves) - 2
    torch.set_num_threads(1)
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(), options=dict(V9),
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]))
    truth = FowBoard()
    for t in range(target + 1):
        player.observe(frames[t][side])
        if t == target:
            break
        if (t % 2 == 0) == white:
            clock = frames[t]["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            player.record(chess.Move.from_uci(moves[t]))
        truth.push(chess.Move.from_uci(moves[t]))
    clock = frames[target]["clocks"][0 if white else 1]
    move = player.choose(clock)
    decision = player.engine.last_decision()
    stats = json.loads(player.log.getvalue().splitlines()[-1])
    king = truth.king(white)
    checkers = [chess.square_name(s) + truth.piece_at(s).symbol() for s in truth.attackers(not white, king)] if king is not None else []
    weights = player.engine.search_weights()
    total = sum(weights) or 1.0
    share = in_check = with_checker = 0.0
    placement = truth.board_fen()
    for (key, _), weight in zip(player.engine.particles(), weights):
        board = chess.Board(key_to_fen(key))
        if board.board_fen() == placement:
            share += weight / total
        k = board.king(white)
        if k is not None and board.is_attacked_by(not white, k):
            in_check += weight / total
        if checkers and all(board.piece_at(chess.parse_square(c[:2])) == truth.piece_at(chess.parse_square(c[:2])) for c in checkers):
            with_checker += weight / total
    top = {e["m"]: e for e in decision["top"]}
    played = moves[target]

    def fatal(uci):   # does the move leave our king to be taken, in truth?
        after = truth.copy()
        after.push(chess.Move.from_uci(uci))
        k = after.king(white)
        return k is None or after.is_attacked_by(not white, k)

    safe = [m for m in top if not fatal(m)]
    best_safe = max(safe, key=lambda m: top[m].get("q", top[m]["v"])) if safe else None
    return (f"{game_id} vs {(game['black'] if white else game['white'])[:16]:16s} ply {target}: in check by {checkers or 'nothing'} | belief: in check {in_check:.3f}, the checker(s) there {with_checker:.3f}, truth {share:.4f}, particles {stats['particles']}"
            f" | in the game {played} (p_loss {top.get(played, {}).get('l', float('nan')):.3f}); v9 now {move.uci()} (p_loss {top[move.uci()]['l']:.3f}, value {top[move.uci()]['v']:+.2f}, {'FATAL' if fatal(move.uci()) else 'safe'})"
            f" | safe moves listed {len(safe)}/{len(top)}" + (f", best safe {best_safe} p_loss {top[best_safe]['l']:.3f} value {top[best_safe]['v']:+.2f}" if best_safe else ""))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(one, sys.argv[1:]):
            print(line, flush=True)

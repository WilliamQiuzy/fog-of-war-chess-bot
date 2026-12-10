"""Does the bot answer a threat it cannot see?  A benchmark from our own ladder games.

An event: the opponent's move put a piece where we do not see it, from where it newly attacks a knight, bishop,
rook or queen of ours that it would win (worth more than the attacker, or unguarded).  The game is replayed
through the bot up to that point and the bot chooses; the move is judged on the true position as in
seat-detail.py (sound judge): answered if it does not lose 300 or more to the best capturing reply.
    PYTHONPATH=. python threat-bench.py GAMES_DIR ACTIVE.json OUT.json NAME=VALUE[,NAME=VALUE]
Environment: OPPNET, OPPMEMORY (the network is told exactly what the opponent remembered), WORKERS, SCALE.
"""
import glob, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def one_game(job):
    path, scale, extra = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    d = json.loads(Path(path).read_text())
    white = d["white"] == "Preface"
    opponent = d["black"] if white else d["white"]
    moves = [frame["move"] for frame in d["frames"][1:]]

    # first pass: where are the events?
    truth = FowBoard()
    events = {}
    for t, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        if (t % 2 == 0) != white:   # the opponent moves
            mover = truth.piece_at(move.from_square)
            after = truth.copy()
            after.push(move)
            attacker = after.piece_at(move.to_square)
            view = observation(after, white)
            hidden = view[move.to_square] == "?"
            if mover is not None and attacker is not None and hidden and after.king(white) is not None and t + 1 < len(moves):
                for target in after.attacks(move.to_square):
                    piece = after.piece_at(target)
                    if piece is None or piece.color != white or piece.piece_type not in WORTH:
                        continue
                    if mover.piece_type != chess.PAWN and target in truth.attacks(move.from_square):
                        continue
                    if WORTH[piece.piece_type] > WORTH.get(attacker.piece_type, 1) or not after.is_attacked_by(white, target):
                        events[t + 1] = {"target": chess.square_name(target), "piece": piece.symbol().lower(), "by": attacker.symbol().lower() + chess.square_name(move.to_square)}
                        break
        truth.push(move)
    if not events:
        return []

    torch.set_num_threads(1)
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, budget_scale=scale, log=log,
                          options={**BASE, **{k: v for k, v in extra.items() if k != "eval"}},
                          eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{int(extra.get('eval', 1))}/eval.json"),
                          opponent_net=pywrap.read_opponent_net(os.environ["OPPNET"]) if os.environ.get("OPPNET") else None)
    memory_table = memory_rows = None
    if os.environ.get("OPPMEMORY"):
        memory_table = pywrap.read_opponent_memory(os.environ["OPPMEMORY"])
        memory_rows = pywrap.game_tokens(moves, memory=True)["memory"]
    truth = FowBoard()

    def sound(move):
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
                continue
            worst = max(worst, VALUE[target.piece_type] - pywrap.capture_gain(nxt.fen()))
        return False, took - worst

    rows = []
    last = max(events)
    for t in range(last + 1):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            if memory_table is not None and t > 0 and player.engine is not None:
                remembered = [int(x) for x in memory_rows[t - 1] if x >= 0]
                player.engine.set_opponent_context(memory_table[remembered].sum(axis=0) if remembered else memory_table[0] * 0.0)
            if t in events:
                best = max(sound(move)[1] for move in fow_moves(truth))
                move = player.choose(100.0)
                line = [text for text in log.getvalue().splitlines() if text.startswith("{")]
                stats = json.loads(line[-1]) if line else {}
                # how much of the search's weight is on positions in which the threatening piece stands where it does
                share = there = 0.0
                if player.engine is not None:
                    from sprint.search.testkit import key_to_fen
                    weights = player.engine.search_weights()
                    total = sum(weights) or 1.0
                    placement = truth.board_fen()
                    square = chess.parse_square(events[t]["by"][1:])
                    attacker = truth.piece_at(square)
                    for (key, _), weight in zip(player.engine.particles(), weights):
                        board = chess.Board(key_to_fen(key))
                        if board.board_fen() == placement:
                            share += weight / total
                        if board.piece_at(square) == attacker:
                            there += weight / total
                rows.append({**events[t], "share": share, "there": there, "id": d["id"], "opponent": opponent, "ply": t, "fen": truth.fen(), "best": best,
                             "played": played.uci(), "theirs": sound(played), "move": move.uci(), "ours": sound(move),
                             "value": stats.get("value"), "particles": stats.get("particles")})
                log.seek(0); log.truncate()
            else:
                player._clock, player._outputs = 100.0, None
                player._update_belief(100.0)
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games, active, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    extra = dict((item.split("=")[0], float(item.split("=")[1])) for item in sys.argv[4].split(",") if "=" in item)
    rating = {k: v[1] for k, v in json.loads(active.read_text()).items()}
    jobs = [(path, float(os.environ.get("SCALE", 0.45)), extra) for path in sorted(glob.glob(str(Path(games) / "*.json")))]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 24))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    out.write_text(json.dumps({"setting": sys.argv[4], "rows": rows}))
    answered = lambda pair: (not pair[0]) and pair[1] > -300
    text = []
    for label, low, high in (("1900+", 1900, 9999), ("1700-1899", 1700, 1900), ("<1700", 0, 1700), ("all", 0, 9999)):
        pick = [r for r in rows if low <= rating.get(r["opponent"], 1500.0) < high and r["best"] >= -100]
        if pick:
            text.append(f"{label}: {len(pick)} threats, answered {sum(answered(r['ours']) for r in pick) / len(pick):.0%} (in the game {sum(answered(r['theirs']) for r in pick) / len(pick):.0%})")
    print(" | ".join(text))
    for label, low, high in (("the belief gives the attacker under 1%", -1, 0.01), ("1-10%", 0.01, 0.1), ("10-50%", 0.1, 0.5), ("over 50%", 0.5, 2)):
        pick = [r for r in rows if r["best"] >= -100 and low <= r["there"] < high]
        if pick:
            print(f"   {label}: {len(pick)} threats, answered {sum(answered(r['ours']) for r in pick) / len(pick):.0%}")

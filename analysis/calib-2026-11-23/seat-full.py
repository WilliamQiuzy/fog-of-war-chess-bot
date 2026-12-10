"""The live bot (v10) replayed in its own seat over our ladder games, keeping everything the search reports
for every legal move, next to the truth: a depth-4 search of the real position after each move and the clean
one-reply judgement.  One line a game, appended as games finish; games already in OUT are skipped.
    PYTHONPATH=. python seat-full.py OUT.jsonl MIN_VERSION MIN_OPPONENT_RATING [GAMES] [SCALE]
One-off analysis script, not repository code.
"""
import glob, io, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
ORACLE_DEPTH = 4
CLOCK = 100.0


def one(job):
    game, scale = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    white = game["white"] == "Preface"
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=log,
                          budget_scale=scale, options=dict(V9), eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")), guidance={"weight_strength": 0.0})
    if player.engine is None:
        return None

    def material(board, side):
        return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())

    def judge(truth, move):
        after = truth.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(truth, white)
        if king is None or after.is_attacked_by(not white, king):
            return gained - 1000
        best = 0
        for reply in fow_moves(after):
            nxt = after.copy(); nxt.push(reply)
            their = nxt.king(not white)
            if their is None or nxt.is_attacked_by(white, their):
                continue
            got = material(nxt, not white) - material(after, not white)
            if got > best:
                best = max(best, got - pywrap.capture_gain(nxt.fen()))
        return gained - best

    truth = FowBoard()
    rows = []
    moves = [f["move"] for f in game["frames"][1:]]
    for t, uci in enumerate(moves[:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            chosen = player.choose(CLOCK)
            if player.engine is None:
                break
            lines = [text for text in log.getvalue().splitlines() if text.startswith("{")]
            stats = json.loads(lines[-1]) if lines else {}
            log.seek(0); log.truncate()
            table = {e["m"]: {k: v for k, v in e.items() if k != "m"} for e in player.engine.last_decision().get("top", [])}
            judged = {}
            for move in fow_moves(truth):
                after = truth.copy(); after.push(move)
                try:
                    deep = -pywrap.debug_search(after.fen(), ORACLE_DEPTH, 16, 2, 1)[0]
                except pywrap.SearchError:
                    deep = None
                judged[move.uci()] = [deep, judge(truth, move)]
            mine = truth.king(white)
            balance = sum(VALUE[p.piece_type] // 100 * (1 if p.color == white else -1) for p in truth.piece_map().values() if p.piece_type != chess.KING)
            rows.append({"ply": t, "played": uci, "chosen": chosen.uci(), "balance": balance, "fen": truth.fen(),
                         "in_check": mine is not None and truth.is_attacked_by(not white, mine),
                         "stats": {k: stats.get(k) for k in ("depth", "particles", "searched", "used", "ess", "belief_ms", "ms", "check_mass")},
                         "table": table, "truth": judged})
            player.record(played)
        truth.push(played)
    points = {"1-0": 1.0, "0-1": 0.0}.get(game["result"], 0.5)
    return {"id": game["id"], "team": "Preface", "side": "white" if white else "black", "version": game["whiteVersion" if white else "blackVersion"],
            "opponent": game["black"] if white else game["white"], "points": points if white else 1 - points, "moves": moves, "decisions": rows}


if __name__ == "__main__":
    out, least, floor = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
    scale = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
    lb = json.load(open(ROOT / "data/leaderboard-20261123T2050Z.json"))
    rating = {(r.get("name") or r.get("teamName")): r["rating"] for r in [v for v in lb.values() if isinstance(v, list)][0] if r.get("rating") is not None}
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    games = []
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.load(open(path))
        we_white = g["white"] == "Preface"
        if (g["whiteVersion"] if we_white else g["blackVersion"]) < least or rating.get(g["black"] if we_white else g["white"], 0.0) < floor or len(g["frames"]) < 21:
            continue
        games.append(g)
    random.Random(7).shuffle(games)
    jobs = [(g, scale) for g in games[:limit] if g["id"] not in done]
    print(f"{len(games)} games qualify, {len(jobs)} to replay", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool, out.open("a") as handle:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            if row is None:
                continue
            handle.write(json.dumps(row) + "\n"); handle.flush()
            print(f"{count} of {len(jobs)}: {row['id']} {len(row['decisions'])} decisions", flush=True)

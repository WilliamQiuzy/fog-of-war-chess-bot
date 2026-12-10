"""v9 in another team's seat: fed that team's observations and the moves it really played, at each of its turns
v9's own table (value, king risk and the belief's expected material the reply wins, for every move) next to
what is true of every legal move (the one-move material judge, king left to be taken, a depth-4 search of the
true position, and the material the reply really wins).
    PYTHONPATH=. python seat-replay.py TEAM.jsonl OUT.jsonl GAMES MIN_VERSION MIN_OPPONENT_RATING [SCALE]
TEAM.jsonl comes from extract.py.  One line a game, appended as games finish; games already in OUT are skipped.
One-off analysis script, not repository code.
"""
import importlib.util, io, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
SPRINT = ROOT / "runs/analysis/sprint-2026-11-21"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
ORACLE_DEPTH = 4
CLOCK = 100.0


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SPRINT / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def one(job):
    game, scale = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    fp = load("first-piece")
    white = game["side"] == "white"
    log = io.StringIO()
    # hang_strength next to nothing: the particles' own estimate of the material at risk is worked out and
    # reported (gp) without moving any score.
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=log,
                          budget_scale=scale, options={**V9, "hang_strength": 1e-9},
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    if player.engine is None:
        return None
    search = player.engine.choose

    def choose_with_estimate(clock, budget):
        player.engine.set_root_hang({move.uci(): 0.0 for move in player.tracker.legal_moves()})
        return search(clock, budget)

    player.engine.choose = choose_with_estimate
    truth = FowBoard()
    rows = []
    moves = game["moves"]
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
            table = {e["m"]: [e["q"], e["v"], e["l"], e["gp"], e["f"], e.get("gf", 0.0), e.get("ga", 0.0)] for e in player.engine.last_decision().get("top", [])}
            judged = {}
            for move in fow_moves(truth):
                after = truth.copy(); after.push(move)
                king = after.king(white)
                gone = king is None or after.is_attacked_by(not white, king)
                try:
                    deep = -pywrap.debug_search(after.fen(), ORACLE_DEPTH, 16, 2, 1)[0]
                    gain = 1000 if gone else pywrap.capture_gain(after.fen())
                except pywrap.SearchError:
                    deep, gain = None, None
                judged[move.uci()] = [fp.judge(truth, move, white), int(gone), deep, gain]
            mine = truth.king(white)
            pieces = truth.piece_map().values()
            balance = sum(fp.VALUE[p.piece_type] // 100 * (1 if p.color == white else -1) for p in pieces if p.piece_type != chess.KING)
            rows.append({"ply": t, "played": uci, "chosen": chosen.uci(), "balance": balance, "fen": truth.fen(),
                         "in_check": mine is not None and truth.is_attacked_by(not white, mine),
                         "depth": stats.get("depth"), "particles": stats.get("particles"), "table": table, "truth": judged})
            player.record(played)
        truth.push(played)
    points = {"1-0": 1.0, "0-1": 0.0}.get(game["result"], 0.5)
    return {"id": game["id"], "team": game[game["side"]], "version": game[game["side"] + "Version"],
            "opponent": game["black"] if white else game["white"], "points": points if white else 1 - points, "decisions": rows}


if __name__ == "__main__":
    source, out, limit, least, floor = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    scale = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    games = []
    for line in source.open():
        g = json.loads(line)
        other = g["black"] if g["side"] == "white" else g["white"]
        if g[g["side"] + "Version"] >= least and g["tc"] == [180.0, 2.0] and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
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

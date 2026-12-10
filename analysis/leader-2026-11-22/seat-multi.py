"""Several engine settings in one seat: each setting has its own bot, all are fed the observations and the moves
really played in archived games, and at every turn of the seat each bot's choice is judged on the true board
with the clean one-reply judge of rules.py (material the move gains, a promotion counted, less the most a
single reply then nets; king left to be taken apart).  One line a game with every bot's choice and its
judgement; seat-multi-read.py compares the settings decision by decision.
    PYTHONPATH=. python seat-multi.py TEAM.jsonl OUT.jsonl GAMES MIN_VERSION MIN_OPPONENT_RATING SCALE "NAME:opt=v,opt=v;NAME:..."
    a setting's options go on top of v9's; "-" for none; eval=N and guide.NAME=X as in spar.py
One-off analysis script, not repository code.
"""
import io, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
CLOCK = 100.0


def parse(text):
    out = {}
    for part in text.split(";"):
        name, _, options = part.partition(":")
        out[name] = {} if options in ("", "-") else {item.split("=")[0]: float(item.split("=")[1]) for item in options.split(",")}
    return out


def one(job):
    game, scale, settings = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    white = game["side"] == "white"
    net = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    players = {}
    for name, given in settings.items():
        given = dict(given)
        version = int(given.pop("eval", 4))
        factor = given.pop("scale", 1.0)   # this setting's thinking time, as a multiple of the run's
        guidance = {key[len("guide."):]: given.pop(key) for key in list(given) if key.startswith("guide.")}
        players[name] = HybridPlayer(white, net, seed=1, threads=2, log=io.StringIO(), budget_scale=scale * factor, options={**V9, **given},
                                     eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{version}/eval.json"),
                                     opponent_net=opponent, guidance=guidance or None)

    def material(board, side):
        return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())

    def judge(truth, move):
        after = truth.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(truth, white)
        if king is None or after.is_attacked_by(not white, king):
            return [gained - 1000, 1]
        best = 0
        for reply in fow_moves(after):
            nxt = after.copy(); nxt.push(reply)
            their = nxt.king(not white)
            if their is None or nxt.is_attacked_by(white, their):
                continue
            got = material(nxt, not white) - material(after, not white)
            if got > best:
                best = max(best, got - pywrap.capture_gain(nxt.fen()))
        return [gained - best, 0]

    truth = FowBoard()
    rows = []
    for t, uci in enumerate(game["moves"][:-1]):
        view = observation(truth, white)
        for player in players.values():
            player.observe(view)
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            picks, judged, depths = {}, {}, {}
            for name, player in players.items():
                chosen = player.choose(CLOCK)
                picks[name] = chosen.uci()
                lines = [text for text in player.log.getvalue().splitlines() if text.startswith("{")]
                depths[name] = json.loads(lines[-1]).get("depth") if lines else None
                player.log.seek(0); player.log.truncate()
                player.record(played)
            for uci_pick in set(picks.values()) | {uci}:
                judged[uci_pick] = judge(truth, chess.Move.from_uci(uci_pick))
            mine = truth.king(white)
            balance = sum(VALUE[p.piece_type] // 100 * (1 if p.color == white else -1) for p in truth.piece_map().values() if p.piece_type != chess.KING)
            rows.append({"ply": t, "played": uci, "picks": picks, "judged": judged, "depths": depths, "balance": balance,
                         "in_check": mine is not None and truth.is_attacked_by(not white, mine), "fen": truth.fen()})
        truth.push(played)
    return {"id": game["id"], "team": game[game["side"]], "opponent": game["black"] if white else game["white"], "decisions": rows}


if __name__ == "__main__":
    source, out, limit, least, floor, scale = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    settings = parse(sys.argv[7])
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    games = []
    for line in source.open():
        g = json.loads(line)
        other = g["black"] if g["side"] == "white" else g["white"]
        if g[g["side"] + "Version"] >= least and g["tc"] == [180.0, 2.0] and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
            games.append(g)
    random.Random(7).shuffle(games)
    jobs = [(g, scale, settings) for g in games[:limit] if g["id"] not in done]
    print(f"{len(games)} games qualify, {len(jobs)} to replay with {list(settings)}", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool, out.open("a") as handle:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            handle.write(json.dumps(row) + "\n"); handle.flush()
            print(f"{count} of {len(jobs)}: {row['id']} {len(row['decisions'])} decisions", flush=True)

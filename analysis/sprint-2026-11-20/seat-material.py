"""Who loses the first piece?  Our bot in strong ladder teams' seats, move by move, against what the team played.

Archived games in which a team rated SEAT or more faced a team rated FACING or more (at most PAIR_CAP per pair of
teams) are replayed from the strong team's side.  In every position the move the team played and the move each
setting's bot chooses are judged on the true position by what the move and the best capturing reply do to the
material: net = what the move takes - what the reply can then win by captures (centipawns; the king apart).
Also the best any move could have done (an oracle that sees everything), to tell avoidable losses from forced ones.
    PYTHONPATH=. python seat-material.py GAMES SEAT FACING SCALE OUT.json NAME=VALUE[,NAME=VALUE] ...
"""
import io, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
PAIR_CAP = int(os.environ.get("PAIR_CAP", 40))
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}

def one_game(job):
    moves, white, team, scale, settings = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    # A setting "eval=N" picks the evaluation runs/eval-vN (default 1); everything else is an option of the bot.
    players = [HybridPlayer(white, model, seed=1, threads=1, budget_scale=scale, log=io.StringIO(),
                            options={**BASE, **{k: v for k, v in extra.items() if not k.startswith("guide.") and k != "eval"}},
                            guidance={k[6:]: v for k, v in extra.items() if k.startswith("guide.")},
                            eval_weights=pywrap.read_eval_weights(ROOT / f"runs/eval-v{int(extra.get('eval', 1))}/eval.json"))
               for extra in settings]
    truth = FowBoard()

    def judge(move):
        """(king lost, net centipawns) of a move on the true position."""
        victim = truth.piece_at(move.to_square)
        took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
        after = truth.copy()
        after.push(move)
        king = after.king(white)
        if king is None or after.is_attacked_by(not white, king):
            return True, took - 1000
        return False, took - pywrap.capture_gain(after.fen())

    rows = []
    for t in range(len(moves) + 1):
        view = observation(truth, white)
        for player in players:
            player.observe(view)
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            legal = list(fow_moves(truth))
            best = max(judge(move)[1] for move in legal)
            row = {"team": team, "ply": t, "best": best, "theirs": judge(played), "ours": []}
            for player in players:
                move = player.choose(100.0)
                row["ours"].append((move == played, *judge(move)))
                player.record(played)
            rows.append(row)
        truth.push(played)
    return rows

def pick(games, seat, facing):
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    jobs = []; per_pair = defaultdict(int); per_team = defaultdict(int)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
            pair = tuple(sorted((str(w), str(b))))
            for seat_id, other, seat_white in ((w, b, True), (b, w, False)):
                if rating.get(seat_id, 0) >= seat and rating.get(other, 0) >= facing and per_pair[pair] < PAIR_CAP and per_team[seat_id] < games:
                    per_pair[pair] += 1; per_team[seat_id] += 1
                    jobs.append((record["moves"], seat_white, names[seat_id]))
    return jobs

if __name__ == "__main__":
    per_team, seat, facing, scale, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
    labels = sys.argv[6:]
    settings = [dict((item.split("=")[0], float(item.split("=")[1])) for item in label.split(",") if "=" in item) for label in labels]
    sample = out.with_suffix(".sample.json")
    if not sample.exists():
        sample.write_text(json.dumps(pick(per_team, seat, facing)))
    chosen = json.loads(sample.read_text())
    jobs = [(moves, white, team, scale, settings) for moves, white, team in chosen]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 24))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    out.write_text(json.dumps({"labels": labels, "rows": rows}))
    n = len(rows)
    print(f"{n} positions from {len(jobs)} games in the seats of teams rated {seat:.0f}+ facing {facing:.0f}+ (at most {per_team} per team), budget scale {scale}")
    def stats(pairs, name):
        m = len(pairs)
        king = sum(k for k, _, _ in pairs); lose = sum((not k) and net <= -300 for k, net, _ in pairs); win = sum(net >= 300 for _, net, _ in pairs)
        avoid = sum((not k) and net <= -300 and best >= -100 for k, net, best in pairs)
        missed = sum(best >= 300 and net < 300 for _, net, best in pairs)
        mean = sum(max(net, -1000) for _, net, _ in pairs) / m
        print(f"  {name:62s} king lost {1000 * king / m:5.1f} | loses a piece {1000 * lose / m:5.1f} (avoidable {1000 * avoid / m:5.1f}) | wins a piece {1000 * win / m:5.1f} (missed {1000 * missed / m:5.1f}) | mean net {mean:+6.1f} cp   [per 1000 moves]")
    stats([(r["theirs"][0], r["theirs"][1], r["best"]) for r in rows], "the strong teams' own moves")
    for i, label in enumerate(labels):
        stats([(r["ours"][i][1], r["ours"][i][2], r["best"]) for r in rows], label[:62])
        print(f"      plays the team's move {sum(r['ours'][i][0] for r in rows) / n:.1%}")
    teams = sorted({r["team"] for r in rows})
    print("  per team (loses a piece avoidably / 1000 moves): team itself vs first setting")
    for team in teams:
        g = [r for r in rows if r["team"] == team]
        a = sum((not r["theirs"][0]) and r["theirs"][1] <= -300 and r["best"] >= -100 for r in g); b = sum((not r["ours"][0][1]) and r["ours"][0][2] <= -300 and r["best"] >= -100 for r in g)
        ka = sum(r["theirs"][0] for r in g); kb = sum(r["ours"][0][1] for r in g)
        print(f"     {team[:22]:22s} {len(g):5d} moves | piece: team {1000 * a / len(g):5.1f}, ours {1000 * b / len(g):5.1f} | king: team {1000 * ka / len(g):5.1f}, ours {1000 * kb / len(g):5.1f}")

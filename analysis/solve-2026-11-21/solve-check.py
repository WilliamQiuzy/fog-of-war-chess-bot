"""What the `solve` look (solve.hpp) does in our own ladder games: replayed through the bot with our real
moves; at each of our turns the move v9 picks, the move the solved game picks among the same finalists, and
what a full-information search of the true position says of the two when they differ.

    FOW_ROOT=~/fow-sprint PYTHONPATH=. python solve-check.py GAMES_DIR ACTIVE.json LIMIT MIN_RATING NAME=VALUE,... [OUT.json]

The bot runs with the solve on.  A finalist's value is v9's plus the correction z - zo, so v9's pick is the
finalist with the best score less that correction.  One-off analysis script, not repository code.
"""
import glob, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow-sprint"))
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 4, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
ORACLE_DEPTH = int(os.environ.get("ORACLE_DEPTH", 4))
CLIP = 1500


def oracle(truth, uci: str) -> int:
    """Centipawns for the mover after `uci` on the true board, both sides seeing everything from then on."""
    from sprint.search import pywrap
    board = truth.copy(stack=False)
    board.push_uci(uci)
    score, _ = pywrap.debug_search(board.fen(), ORACLE_DEPTH)
    return max(-CLIP, min(CLIP, -score))


def one_game(job):
    path, scale, extra, threads = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation
    d = json.loads(Path(path).read_text())
    white = d["white"] == "Preface"
    moves = [frame["move"] for frame in d["frames"][1:]]
    torch.set_num_threads(1)
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=threads,
                          budget_scale=scale, log=log, options={**V9, "solve": 1.0, **extra},
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(ROOT / "runs/opp-a/opp.bin"))
    truth = FowBoard()
    rows = []
    for t, uci in enumerate(moves[:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            player.choose(100.0)
            log.seek(0); log.truncate()
            decision = player.engine.last_decision() if player.engine is not None else {}
            solve = decision.get("solve")
            row = {"id": d["id"], "ply": t, "fen": truth.fen(), "played": uci, "particles": decision.get("particles"),
                   "depth": decision.get("depth"), "ms": decision.get("ms"), "knps": decision.get("knps"), "solve": solve}
            finalists = [e for e in decision.get("top", []) if e.get("z", -9.0) != -9.0]
            if solve and len(finalists) >= 2:
                before = max(finalists, key=lambda e: e["q"] - (e["z"] - e["zo"]))
                after = max([e for e in finalists if e.get("f")], key=lambda e: e["q"])
                row.update(before=before["m"], after=after["m"], changed=before["m"] != after["m"],
                           table=[(e["m"], round(e["v"] - (e["z"] - e["zo"]), 3), round(e["z"] - e["zo"], 3), round(e.get("zp", 0.0), 2))
                                  for e in finalists])
                if row["changed"]:
                    row.update(oracle_before=oracle(truth, before["m"]), oracle_after=oracle(truth, after["m"]))
            rows.append(row)
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games, active, limit, least = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    extra = dict((item.split("=")[0], float(item.split("=")[1])) for item in sys.argv[5].split(",") if "=" in item)
    rating = {k: v[1] for k, v in json.loads(active.read_text()).items()}
    paths = []
    for path in sorted(glob.glob(str(Path(games) / "*.json"))):
        d = json.loads(Path(path).read_text())
        other = d["black"] if d["white"] == "Preface" else d["white"]
        if rating.get(other, 1500.0) >= least:
            paths.append(path)
    jobs = [(path, float(os.environ.get("SCALE", 0.45)), extra, int(os.environ.get("THREADS", 2))) for path in paths[:limit]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    if len(sys.argv) > 6:
        Path(sys.argv[6]).write_text(json.dumps(rows))
    n = len(rows)
    solved = [r for r in rows if r.get("solve") and "changed" in r]
    changed = [r for r in solved if r["changed"]]
    mean = lambda values: sum(values) / max(1, len(values))
    print(f"{len(jobs)} games, {n} of our moves, solved at {len(solved)} ({len(solved) / max(1, n):.0%}) | "
          f"mean search {mean([r['ms'] or 0 for r in rows]):.0f} ms at {mean([r['knps'] or 0 for r in rows]):.0f} knps | "
          f"solve: {mean([r['solve']['ms'] for r in solved]):.0f} ms, {mean([r['solve']['n'] for r in solved]):.0f} particles, "
          f"{mean([r['solve']['nodes'] for r in solved]):.0f} nodes, {mean([r['solve']['mine'] for r in solved]):.0f} infosets of mine "
          f"({mean([r['solve']['shared'] for r in solved]):.0f} with a choice), {mean([r['solve']['it'] for r in solved]):.0f} iterations")
    print(f"the choice changes in {len(changed)} of {len(solved)} ({len(changed) / max(1, len(solved)):.1%})")
    shift = [abs(e[2]) for r in solved for e in r["table"]]
    print(f"the correction: mean size {mean(shift):.4f}, above 0.02 for {sum(s > 0.02 for s in shift) / max(1, len(shift)):.1%} of the finalists, "
          f"above 0.1 for {sum(s > 0.1 for s in shift) / max(1, len(shift)):.1%}")
    if changed:
        gain = [r["oracle_after"] - r["oracle_before"] for r in changed]
        better, worse = sum(g >= 150 for g in gain), sum(g <= -150 for g in gain)
        print(f"on the true board (depth {ORACLE_DEPTH}, centipawns, clipped at {CLIP}): mean change {mean(gain):+.0f}, "
              f"median {sorted(gain)[len(gain) // 2]:+d}; better by 150 or more {better}, worse by 150 or more {worse}, "
              f"within 50 {sum(abs(g) < 50 for g in gain)}")
        for r in sorted(changed, key=lambda r: r["oracle_after"] - r["oracle_before"])[:8] + sorted(changed, key=lambda r: r["oracle_before"] - r["oracle_after"])[:8]:
            print(f"   {r['id']} ply {r['ply']}: {r['before']} ({r['oracle_before']:+d}) -> {r['after']} ({r['oracle_after']:+d}) | "
                  f"played {r['played']} | {r['table']} | {r['fen']}")

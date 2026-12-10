#!/usr/bin/env python3
"""The adviser as it would be shipped, on the decisions of e1x.py: which settings to take to a match.

    PYTHONPATH=~/fow-sprint/repo python e1y.py E1X_DIR OUT_DIR [WORKERS=88]

The same games and the same sampled decisions as e1x.py (its games.json names them; the same date
guard).  At each one the live bot is replayed, and the shipped code -- sprint.bot.engine_adviser on
the candidates SearchPlayer would hand it -- is asked three ways:

  a   the search's 6 best contenders, 16 heaviest particles, 20000 nodes a particle (the default)
  b   12 contenders, 32 particles, 20000 nodes
  c   6 contenders, 16 particles, 5000 nodes

What the engine said of every candidate in every particle is kept (the rows the adviser averages),
so the reader can try averages (plain, risk-averse), particle counts and margins without another
run.  Every candidate, the replayed pick and the move really played are judged on the TRUE board by
Stockfish depth 10, as in e1x.py.  One line per decision in OUT_DIR/GAME.jsonl; a rerun skips
finished games.  One-off analysis script.
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1x import FIRST_PLY, FITTED_UNTIL, JUDGE_DEPTH, ROOT, SCALE, SF, V10, Fish, king_lost, material, wp  # noqa: E402

CALLS = (("a", 6, 16, 20000), ("b", 12, 32, 20000), ("c", 6, 16, 5000))   # name, candidates, particles, nodes
NO_CUT = 30.0   # seconds for one piece of advice: the node limit is to end it, not the clock


def one(job) -> tuple[str, int, float]:
    path, white, out_dir = job
    import torch
    from sprint.bot import engine_adviser
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.bot.search_bot import AdviserPlan
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard
    started = time.time()
    torch.set_num_threads(1)
    game = json.loads(Path(path).read_text())
    if game["createdAt"][:10] <= FITTED_UNTIL:
        raise SystemExit(f"{path}: played {game['createdAt'][:10]}, inside the models' training days")
    side, frames = "white" if white else "black", game["frames"]
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), budget_scale=SCALE, options=dict(V10),
                          guidance={"weight_strength": 0.0}, eval_weights=weights, opponent_net=opponent)
    captured: list[list] = []
    average = engine_adviser.weighted_values

    def keep(rows, aversion: float = 0.0):   # the rows the adviser averages, for the reader
        rows = list(rows)
        captured.append(rows)
        return average(rows, aversion)

    engine_adviser.weighted_values = keep
    adviser = engine_adviser.EngineAdviser(SF)
    fish = Fish()
    truth = FowBoard()
    rows, seen = [], {"level": 0, "behind": 0}
    for t, frame in enumerate(frames):
        if t:
            truth.push(chess.Move.from_uci(frame["move"]))
        if truth.king(True) is None or truth.king(False) is None or t + 1 >= len(frames):
            break
        player.observe(frame[side])
        if (t % 2 == 0) != white:
            continue
        clock = frame["clocks"][0 if white else 1]
        actual = frames[t + 1]["move"]
        mat = material(truth, white)
        take = False
        if t >= FIRST_PLY and player.engine is not None:
            if mat >= 2:
                take = True
            elif mat >= -1:
                seen["level"] += 1
                take = seen["level"] % 3 == 0
            else:
                seen["behind"] += 1
                take = seen["behind"] % 5 == 0
        before_cp = fish.single(truth, JUDGE_DEPTH) if take else None
        if take and before_cp is None:      # their king stands to be taken, or no position for an engine: not judged
            take = False
        if not take:
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
        else:
            pick = player.choose(clock).uci()
        if take and player.engine is not None and adviser.alive:
            engine = player.engine
            decision = engine.last_decision()
            particles = engine.particles()
            total = sum(w for _, w in particles) or 1.0
            truth_weight = engine.weight_of(truth.fen())
            calls = {}
            for name, moves, count, nodes in CALLS:
                player.adviser_plan = AdviserPlan(moves=moves)
                try:
                    cands = player._candidates(decision["top"], pick)
                except KeyError:     # the pick is not in the search's table (a fallback move)
                    continue
                captured.clear()
                answer = adviser.advise(particles, cands, seconds=NO_CUT, max_particles=count, nodes=nodes)
                if answer is None or not captured:
                    continue
                calls[name] = {"cands": cands, "ms": round(answer["ms"]), "cov": round(answer["coverage"], 4),
                               "rows": [[round(w, 6), {m: round(v, 4) for m, v in values.items()}] for w, values in captured[-1]]}
            judged = {}

            def after(uci: str):
                if uci not in judged:
                    move = chess.Move.from_uci(uci)
                    if king_lost(truth, move):
                        judged[uci] = [0.0, True]
                    else:
                        board = truth.copy(stack=False)
                        board.push(move)
                        if board.king(not white) is None:
                            judged[uci] = [1.0, False]
                        else:
                            cp = fish.single(board, JUDGE_DEPTH)
                            judged[uci] = [None if cp is None else round(1.0 - wp(cp), 4), False]
                return judged[uci]

            for uci in [actual, pick, *(u for call in calls.values() for u in call["cands"])]:
                after(uci)
            rows.append({"id": Path(path).stem, "ply": t, "mat": mat, "smat": decision.get("material"), "particles": len(particles),
                         "truth": round(truth_weight / total, 6) if truth_weight > 0 else 0.0, "before": round(wp(before_cp), 4),
                         "actual": actual, "pick": pick, "judged": judged, "calls": calls})
        player.record(chess.Move.from_uci(actual))
    fish.quit()
    adviser.close()
    out = Path(out_dir) / f"{Path(path).stem}.jsonl"
    part = out.with_suffix(".part")
    part.write_text("".join(json.dumps(row) + "\n" for row in rows))
    part.rename(out)
    return Path(path).stem, len(rows), time.time() - started


def main() -> None:
    source, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 88
    if SF is None:
        raise SystemExit("no stockfish on this machine")
    out_dir.mkdir(parents=True, exist_ok=True)
    games = json.loads((source / "games.json").read_text())
    (out_dir / "games.json").write_text(json.dumps(games))
    jobs = []
    for name in games["strong"] + games["mid"]:
        path = ROOT / "data/ladder/games" / f"{name}.json"
        if not (out_dir / f"{name}.jsonl").exists():
            jobs.append((str(path), json.loads(path.read_text())["white"] == "Preface", str(out_dir)))
    random.Random(17).shuffle(jobs)
    jobs = jobs[:int(os.environ.get("E1X_LIMIT", 0)) or None]      # a few games only, for a trial run
    print(f"{len(games['strong'])} games against the strong teams, {len(games['mid'])} against the others; {len(jobs)} to do; {SF}", flush=True)
    started, decisions = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            name, rows, seconds = future.result()
            decisions += rows
            print(f"{count}/{len(jobs)} {name}: {rows} decisions in {seconds:.0f} s | {decisions} decisions, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()

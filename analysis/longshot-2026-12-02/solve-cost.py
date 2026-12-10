#!/usr/bin/env python3
"""What the three-ply hidden-information solve costs on real beliefs, for a few settings of it.

    FOW_SEARCH_LIBRARY=... PYTHONPATH=~/fow-sprint/repo python solve-cost.py [GAMES=4] [BUDGET=6] [SHARE=0.67]

Version-10 ladder games are replayed through the live bot's belief; before our moves at a few
plies the engine chooses once per setting with BUDGET seconds, SHARE of them for the solve, two
threads.  Per setting: particles the tree was built on (of those wanted), reply nodes, infosets,
search nodes and milliseconds of the solve, by the size of the belief.  A solve that finishes
early shows its true cost; one cut short shows only that the time was not enough.
One-off analysis script (a few minutes on one or two cores).
"""
import io, json, random, statistics, sys
from collections import defaultdict
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V10 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
       "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
       "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
       "unaware": 0.3, "weight_strength": 0}
PLIES = (20, 32, 44, 56, 68, 80)
SETTINGS = {
    "v1 (depth 1, all replies, 4 answers, 64)": {"solve_depth": 1, "solve_replies": 0, "solve_answers": 4, "solve_particles": 64},
    "depth 0": {"solve_depth": 0, "solve_replies": 0, "solve_answers": 4, "solve_particles": 64},
    "depth 0, replies 2, 8 answers": {"solve_depth": 0, "solve_replies": 2, "solve_answers": 8, "solve_particles": 64},
    "depth 0, replies 2, 8 answers, 128": {"solve_depth": 0, "solve_replies": 2, "solve_answers": 8, "solve_particles": 128},
    "depth 1, replies 2, 8 answers": {"solve_depth": 1, "solve_replies": 2, "solve_answers": 8, "solve_particles": 64},
}


def main() -> None:
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.67
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    paths = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) == 10 and len(g["frames"]) > 90:
            paths.append(path)
    random.Random(3).shuffle(paths)
    rows = defaultdict(list)
    for path in paths[:games]:
        game = json.loads(path.read_text())
        white = game["white"] == "Preface"
        side, frames = "white" if white else "black", game["frames"]
        player = HybridPlayer(white, model, seed=1, threads=2, log=io.StringIO(), options=dict(V10), eval_weights=weights, opponent_net=opponent)
        for t, frame in enumerate(frames[:max(PLIES) + 2]):
            player.observe(frame[side])
            if (t % 2 == 0) != white or t + 1 >= len(frames):
                continue
            clock = frame["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            if t in PLIES or t - 1 in PLIES:
                engine = player.engine
                size = len(engine.particles())
                for name, options in SETTINGS.items():
                    for key, value in {"solve": 1.0, "solve_share": share, **options}.items():
                        engine.set_option(key, value)
                    engine.choose(clock, budget)
                    solve = engine.last_decision().get("solve")
                    rows[name].append((size, options["solve_particles"], solve))
                engine.set_option("solve", 0.0)
            player.record(chess.Move.from_uci(frames[t + 1]["move"]))
        print(path.stem, "done", flush=True)
    print(f"\nbudget {budget} s, {share:.0%} of it for the solve; per setting and size of the belief:")
    print("setting                                  belief      n | not ready | particles built (median, share complete) | reply nodes  their / my infosets  shared | search nodes  ms (median, of the complete ones)")
    for name, items in rows.items():
        for low, high in ((1, 20), (21, 200), (201, 2000), (2001, 10 ** 9)):
            sub = [x for x in items if low <= x[0] <= high]
            if not sub:
                continue
            ready = [x for x in sub if x[2]]
            full = [x for x in ready if x[2]["n"] >= min(x[1], x[0])]
            med = lambda key, src: statistics.median(x[2][key] for x in src) if src else float("nan")
            print(f"{name:40s} {low:5d}-{min(high, 99999):<5d} {len(sub):3d} |   {len(sub) - len(ready):3d}     |      {med('n', ready):6.0f}   {len(full) / len(sub):5.0%}                    |"
                  f"  {med('nodes', full):8.0f}    {med('theirs', full):5.0f} / {med('mine', full):5.0f}      {med('shared', full):5.0f}  | {med('sn', full):10.0f}   {med('ms', full):7.0f}")


if __name__ == "__main__":
    main()

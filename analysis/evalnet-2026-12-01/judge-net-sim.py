"""The settings of judge-net.py against the live bot, on that run's games (after sprint-2026-11-21/judge-sim.py,
whose rule, judges and resampling it uses).  The pass mark was set before the run (see judge-net.py).
    python judge-net-sim.py REPLAY.jsonl
"""
import importlib.util, json, os, random, sys
from pathlib import Path

OLD = Path.home() / "fow-sprint/runs/analysis/sprint-2026-11-21"
spec = importlib.util.spec_from_file_location("judge_sim", OLD / "judge-sim.py")
sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)

if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    games = [g for g in games if g["decisions"]]
    engines = list(games[0]["decisions"][0]["tables"])
    sim.RULES = {name: (name, 0.0) for name in engines}
    sim.RESAMPLES = int(os.environ.get("RESAMPLES", sim.RESAMPLES))  # fewer for a look while the run is going
    total = sum(len(g["decisions"]) for g in games)
    for engine in engines:
        own = sum(sim.pick(d["tables"][engine], 0.0) == d["tables"][engine]["chosen"] for g in games for d in g["decisions"])
        game = sum(d["tables"][engine]["chosen"] == d["played"] for g in games for d in g["decisions"])
        same = sum(d["tables"][engine]["chosen"] == d["tables"]["live"]["chosen"] for g in games for d in g["decisions"])
        depth = [d["tables"][engine]["depth"] or 0 for g in games for d in g["decisions"]]
        print(f"{engine}: picks the rule's move in {own / total:.1%}; sends the game's move in {game / total:.1%}, the live bot's in "
              f"{same / total:.1%}; mean depth {sum(depth) / len(depth):.2f}, depth <= 2 in {sum(x <= 2 for x in depth) / len(depth):.0%}")
    everything = sim.report(games, "all")
    level = sim.report(games, "level material (within 2)", lambda d: abs(d["balance"]) <= 2)
    for low, high in ((0, 400), (401, 10**9)):
        sim.report(games, f"level material, {low}..{high if high < 10**9 else 'more'} particles",
                   lambda d: abs(d["balance"]) <= 2 and low <= (d["tables"]["live"]["particles"] or 0) <= high)
    ahead = sim.report(games, "we are ahead by 3 or more", lambda d: d["balance"] >= 3)
    sim.report(games, "we are ahead by 3 to 6", lambda d: 3 <= d["balance"] <= 6)
    sim.report(games, "we are ahead by 7 or more", lambda d: d["balance"] >= 7)
    sim.report(games, "we are behind by 3 or more", lambda d: d["balance"] <= -3)
    print("== when ahead by 3 or more: piece lost lower than live in this share of resamples")
    for rule in engines[1:]:
        share, diff = ahead.get((rule, 2), (0.0, 0.0))
        kings = ahead.get((rule, 1), (0.0, 0.0))[1]
        print(f"  {rule:10s} {share:4.0%} ({diff:+.2f} per 1000); king given away {kings:+.2f} per 1000")
    # A count that does not lean on the one-move capture judge (which the hang terms share blind spots with):
    # the pick is a piece or more below the best move by the depth-4 search of the true position.
    rng = random.Random(2)
    draws = [[rng.randrange(len(games)) for _ in games] for _ in range(sim.RESAMPLES)]
    def blunders(game, engine, keep):
        n = bad = 0
        for d in game["decisions"]:
            if not keep(d):
                continue
            move = sim.pick(d["tables"][engine], 0.0)
            if move is None or move not in d["truth"] or d["truth"][move][2] is None:
                continue
            deeps = [max(-1500, min(1500, x[2])) for x in d["truth"].values() if x[2] is not None]
            n += 1
            bad += max(deeps) - max(-1500, min(1500, d["truth"][move][2])) >= 300
        return n, bad
    print("== picks a piece or more below the best move by the depth-4 search of the true position, per 1000 decisions")
    for title, keep in (("ahead by 3 or more", lambda d: d["balance"] >= 3), ("level (within 2)", lambda d: abs(d["balance"]) <= 2),
                        ("behind by 3 or more", lambda d: d["balance"] <= -3), ("all", lambda d: True)):
        base = [blunders(g, "live", keep) for g in games]
        n = sum(b[0] for b in base) or 1
        line = f"  {title:20s} {n:6d} decisions | live {1000 * sum(b[1] for b in base) / n:6.1f}"
        for engine in engines[1:]:
            rows = [blunders(g, engine, keep) for g in games]
            spread = sorted(1000 * sum(rows[i][1] - base[i][1] for i in draw) / (sum(base[i][0] for i in draw) or 1) for draw in draws)
            line += f" | {engine} {1000 * sum(r[1] for r in rows) / n:6.1f} ({spread[int(0.025 * len(spread))]:+.1f} to {spread[int(0.975 * len(spread))]:+.1f}; lower in {100 * sum(x < 0 for x in spread) / len(spread):.0f}%)"
        print(line)
    print("== the pass mark set before the run")
    for rule in engines[1:]:
        pieces, kings = level.get((rule, 2), (0.0, 0.0)), everything.get((rule, 1), (0.0, 0.0))
        passed = pieces[0] >= 0.9 and kings[1] <= 0
        print(f"  {rule:10s} piece lost at level material lower in {pieces[0]:.0%} of resamples ({pieces[1]:+.2f} per 1000); "
              f"king given away over all {kings[1]:+.2f} per 1000: {'PASS' if passed else 'fail'}")

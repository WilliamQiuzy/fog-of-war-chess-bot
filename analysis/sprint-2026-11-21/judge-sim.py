"""The candidates of judge-replay.py against the live rule, on that run's games.

A rule = one bot's table and a tolerance on the king rule: among the contenders whose chance of losing the king at
once is within the tolerance of the smallest over all moves, the best score (what search.cpp does).  Each is judged
on the true board: king given away, piece lost (one-move judge, 300 cp or more), and how far the move is below the
best move by a depth-4 search of the true position.  Differences from the live rule come with the middle 95% of
resamples of the games.  The pass mark was set before the run (see judge-replay.py).
    python judge-sim.py REPLAY.jsonl
"""
import json, random, sys

RULES = {"live": ("live", 0.0), "tolerance 0.01": ("live", 0.01), "no square prior": ("noprior", 0.0),
         "no square prior, tolerance 0.01": ("noprior", 0.01), "tolerance 0.03": ("live", 0.03),
         "no square prior, tolerance 0.03": ("noprior", 0.03)}
DECIDED = ("tolerance 0.01", "no square prior", "no square prior, tolerance 0.01")
LOSES, CLIP, RESAMPLES = 300, 1500, 2000


def pick(table, tolerance):
    moves = table["moves"]   # uci: [score, value, king risk, contender, ...]
    if not moves:
        return None
    floor = min(x[2] for x in moves.values())
    kept = [m for m, x in moves.items() if x[2] <= floor + tolerance]
    kept = [m for m in kept if moves[m][3]] or kept
    return max(kept, key=lambda m: moves[m][0])


def tally(game, rule, keep):
    """(decisions, kings given away, pieces lost, net centipawns, centipawns below the deep judge's best move)."""
    engine, tolerance = RULES[rule]
    n = king = piece = net = regret = 0
    for d in game["decisions"]:
        if not keep(d):
            continue
        move = pick(d["tables"][engine], tolerance)
        if move is None or move not in d["truth"]:
            continue
        one, gone, deep = d["truth"][move]
        deeps = [max(-CLIP, min(CLIP, x[2])) for x in d["truth"].values() if x[2] is not None]
        n += 1; king += gone; piece += (not gone) and one <= -LOSES; net += -1000 if gone else one
        regret += (max(deeps) - max(-CLIP, min(CLIP, deep))) if deeps and deep is not None else 0
    return n, king, piece, net, regret


def report(games, title, keep=lambda d: True):
    per_game = {rule: [tally(g, rule, keep) for g in games] for rule in RULES}
    n = sum(row[0] for row in per_game["live"])
    if not n:
        return {}
    print(f"== {title}: {n} decisions in {len(games)} games")
    rng = random.Random(1)
    draws = [[rng.randrange(len(games)) for _ in games] for _ in range(RESAMPLES)]
    labels = (("king given away per 1000", 1, 1000), ("piece lost per 1000", 2, 1000), ("net cp a decision", 3, 1), ("cp below the deep judge's best", 4, 1))
    below = {}
    for rule in RULES:
        line = f"  {rule:34s}"
        for label, column, scale in labels:
            level = scale * sum(row[column] for row in per_game[rule]) / n
            if rule == "live":
                line += f" | {label} {level:7.2f}"
                continue
            def diff(indices):
                size = sum(per_game["live"][i][0] for i in indices) or 1
                return scale * sum(per_game[rule][i][column] - per_game["live"][i][column] for i in indices) / size
            spread = sorted(diff(draw) for draw in draws)
            share = sum(x < 0 for x in spread) / RESAMPLES
            line += f" | {level:7.2f} ({diff(range(len(games))):+6.2f}; {spread[int(0.025 * RESAMPLES)]:+6.2f} to {spread[int(0.975 * RESAMPLES)]:+6.2f}; below zero {share:4.0%})"
            below[(rule, column)] = (share, diff(range(len(games))))
        print(line)
    return below


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    games = [g for g in games if g["decisions"]]
    total = sum(len(g["decisions"]) for g in games)
    for engine in ("live", "noprior"):
        own = sum(pick(d["tables"][engine], 0.0) == d["tables"][engine]["chosen"] for g in games for d in g["decisions"])
        game = sum(d["tables"][engine]["chosen"] == d["played"] for g in games for d in g["decisions"])
        depth = sorted(d["tables"][engine]["depth"] or 0 for g in games for d in g["decisions"])
        print(f"{engine}: the rule as written here picks the bot's own move in {own / total:.1%}; the bot sends the game's move in {game / total:.1%}; median depth {depth[len(depth) // 2]}")
    everything = report(games, "all")
    level = report(games, "level material (within 2)", lambda d: abs(d["balance"]) <= 2)
    for version in sorted({g["version"] for g in games}):
        report([g for g in games if g["version"] == version], f"version {version} games, level material", lambda d: abs(d["balance"]) <= 2)
    report(games, "we are ahead by 3 or more", lambda d: d["balance"] >= 3)
    report(games, "we are behind by 3 or more", lambda d: d["balance"] <= -3)
    print("== the pass mark set before the run")
    for rule in DECIDED:
        pieces, kings = level.get((rule, 2), (0.0, 0.0)), everything.get((rule, 1), (0.0, 0.0))
        passed = pieces[0] >= 0.9 and kings[1] <= 0
        print(f"  {rule:34s} piece lost at level material lower in {pieces[0]:.0%} of resamples ({pieces[1]:+.2f} per 1000); king given away over all {kings[1]:+.2f} per 1000: {'PASS' if passed else 'fail'}")

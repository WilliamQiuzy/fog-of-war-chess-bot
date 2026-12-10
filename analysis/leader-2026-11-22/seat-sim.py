"""Reads seat-replay.py's output: the team's own moves against v9's choices in the same seat, on the true board,
and what v9's belief said of the material at risk for each.
    python seat-sim.py SEAT.jsonl [...]
One-off analysis script, not repository code.
"""
import json, random, sys

CLIP = 1500
BINS = [(0, 5), (5, 20), (20, 50), (50, 150), (150, 1001)]   # belief's expected material the reply wins, centipawns


def clip(x):
    return max(-CLIP, min(CLIP, x))


def rates(decisions, key):
    """Per 1000 decisions: piece lost by the one-move judge, king given away; mean depth-4 value."""
    n = max(1, len(decisions))
    piece = sum(d["truth"][d[key]][0] <= -300 and not d["truth"][d[key]][1] for d in decisions)
    king = sum(d["truth"][d[key]][1] for d in decisions)
    deep = sum(clip(d["truth"][d[key]][2]) for d in decisions) / n
    return 1000 * piece / n, 1000 * king / n, deep


for path in sys.argv[1:]:
    games = [json.loads(line) for line in open(path)]
    usable = []
    for g in games:
        keep = [d for d in g["decisions"] if d["played"] in d["truth"] and d["chosen"] in d["truth"] and d["truth"][d["played"]][2] is not None
                and d["truth"][d["chosen"]][2] is not None and d["played"] in d["table"] and d["chosen"] in d["table"]]
        usable.append(keep)
    everything = [d for g in usable for d in g]
    level = [d for d in everything if abs(d["balance"]) <= 2 and not d["in_check"]]
    team = games[0]["team"]
    print(f"== {team}: {len(games)} games (score {sum(g['points'] for g in games) / len(games):.0%}), {len(everything)} decisions, {len(level)} at level material and not in check")
    print(f"   v9 picks the team's move in {sum(d['played'] == d['chosen'] for d in everything) / len(everything):.1%}; "
          f"median belief {sorted(d['particles'] or 0 for d in everything)[len(everything) // 2]} particles, median depth {sorted(d['depth'] or 0 for d in everything)[len(everything) // 2]}")
    for label, subset in (("all decisions", everything), ("level material", level)):
        tp, tk, td = rates(subset, "played")
        vp, vk, vd = rates(subset, "chosen")
        print(f"   {label}: per 1000 -- piece lost: team {tp:.1f}, v9 {vp:.1f} | king given away: team {tk:.1f}, v9 {vk:.1f} | depth-4 value: team {td:+.0f}, v9 {vd:+.0f}")
    # paired, resampled over games
    differ = [d for d in level if d["played"] != d["chosen"]]
    gain = [clip(d["truth"][d["chosen"]][2]) - clip(d["truth"][d["played"]][2]) for d in differ]
    if differ:
        print(f"   where they differ at level material ({len(differ)}): v9's move minus the team's on the true board: mean {sum(gain) / len(gain):+.0f} cp, "
              f"v9 better by 150+ in {sum(x >= 150 for x in gain)}, the team better by 150+ in {sum(x <= -150 for x in gain)}")
    rng = random.Random(1)
    sims = []
    per_game = [[d for d in g if abs(d["balance"]) <= 2 and not d["in_check"]] for g in usable]
    for _ in range(2000):
        pick = [per_game[rng.randrange(len(per_game))] for _ in per_game]
        rows = [d for g in pick for d in g]
        if rows:
            sims.append(rates(rows, "played")[0] - rates(rows, "chosen")[0])
    sims.sort()
    print(f"   piece lost at level material, team minus v9: 95% interval {sims[int(0.025 * len(sims))]:+.1f} to {sims[int(0.975 * len(sims))]:+.1f} per 1000; team lower in {sum(s < 0 for s in sims) / len(sims):.0%} of resamples")
    # what the belief said of the material at risk, and what was true
    for who, key in (("the team's moves", "played"), ("v9's choices", "chosen")):
        said = [1000 * d["table"][d[key]][3] for d in level]
        true = [d["truth"][d[key]][3] for d in level]
        line = []
        for low, high in BINS:
            inside = [(s, t) for s, t in zip(said, true) if low <= s < high]
            if inside:
                line.append(f"{low}-{high if high <= 1000 else 1000}: {len(inside) / len(level):.0%} of moves, said {sum(s for s, _ in inside) / len(inside):.0f}, true {sum(t for _, t in inside) / len(inside):.0f}")
        print(f"   belief on {who}: mean said {sum(said) / len(said):.0f} cp, true {sum(true) / len(true):.0f} cp | " + " | ".join(line))
    rank = []
    for d in level:
        order = sorted(d["table"], key=lambda m: -d["table"][m][0])
        rank.append(order.index(d["played"]))
    print(f"   the team's move in v9's ordering: first {sum(r == 0 for r in rank) / len(rank):.0%}, top three {sum(r < 3 for r in rank) / len(rank):.0%}, "
          f"below tenth {sum(r >= 10 for r in rank) / len(rank):.0%}; v9's score of it is lower than its choice's by a median {sorted(d['table'][d['chosen']][0] - d['table'][d['played']][0] for d in level)[len(level) // 2]:.3f}")
    best = lambda d: max(clip(v[2]) for v in d["truth"].values() if v[2] is not None)
    print(f"   within 50 cp of the best move by the depth-4 search of the true position: team {sum(best(d) - clip(d['truth'][d['played']][2]) <= 50 for d in level) / len(level):.0%}, "
          f"v9 {sum(best(d) - clip(d['truth'][d['chosen']][2]) <= 50 for d in level) / len(level):.0%}")

"""Reads seat-multi.py's output: per setting, picks that leave a piece / a queen's worth, win a piece, leave the
king, per 1000 decisions at level material and over all; how often the pick is the move really played; and
against the first setting, decision by decision, the change in (won - left) with a game-resampled interval.
    python seat-multi-read.py OUT.jsonl
One-off analysis script, not repository code.
"""
import json, random, sys

games = [json.loads(line) for line in open(sys.argv[1])]
names = list(games[0]["decisions"][0]["picks"]) if games and games[0]["decisions"] else []
per_game = [[d for d in g["decisions"] if all(n in d["picks"] for n in names)] for g in games]
rows = [d for g in per_game for d in g]
level = lambda d: abs(d["balance"]) <= 2 and not d["in_check"]


def stats(sample, name):
    n = max(1, len(sample))
    judged = [d["judged"][d["picks"][name] if name != "the move played" else d["played"]] for d in sample]
    left = sum(j[0] <= -300 and not j[1] for j in judged)
    queen = sum(j[0] <= -800 and not j[1] for j in judged)
    won = sum(j[0] >= 300 for j in judged)
    king = sum(j[1] for j in judged)
    return 1000 * left / n, 1000 * queen / n, 1000 * won / n, 1000 * king / n


print(f"== {games[0]['team']}'s seat: {len(games)} games, {len(rows)} decisions, {sum(level(d) for d in rows)} at level material; per 1000 decisions")
rng = random.Random(6)
resamples = [[per_game[rng.randrange(len(per_game))] for _ in per_game] for _ in range(400)]
resamples = [[d for g in pick for d in g if level(d)] for pick in resamples]
lv = [d for d in rows if level(d)]
for name in ["the move played"] + names:
    l, q, w, k = stats(lv, name)
    la, qa, wa, ka = stats(rows, name)
    same = sum((d["picks"][name] if name != "the move played" else d["played"]) == d["played"] for d in rows) / max(1, len(rows))
    note = ""
    if name not in ("the move played", names[0]):
        net = sorted((stats(s, name)[2] - stats(s, name)[0]) - (stats(s, names[0])[2] - stats(s, names[0])[0]) for s in resamples)
        left = sorted(stats(s, name)[0] - stats(s, names[0])[0] for s in resamples)
        changed = sum(d["picks"][name] != d["picks"][names[0]] for d in rows) / max(1, len(rows))
        note = f" | differs from {names[0]} in {changed:.1%}; level left {left[10]:+.1f} to {left[389]:+.1f}, won-left {net[10]:+.1f} to {net[389]:+.1f} (better in {sum(x > 0 for x in net) / len(net):.0%})"
    print(f"   {name:22s} level: left {l:5.1f} (queen's worth {q:4.1f}) won {w:5.1f} king {k:4.1f} | all: left {la:5.1f} ({qa:4.1f}) won {wa:5.1f} king {ka:4.1f} | plays the game's move {same:.1%}{note}")

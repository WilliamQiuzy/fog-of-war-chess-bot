"""One extra root term tried offline on seat-replay.py tables: the score less WEIGHT times the belief's expected
material at risk (gp, a share of 1000 centipawns).  The king rule stays.  For each weight: how often the pick
is the team's move, pieces and kings lost per 1000 decisions and the depth-4 value on the true board.
    python grid-risk.py SEAT.jsonl [...]
One-off analysis script, not repository code.
"""
import json, random, sys

CLIP = 1500
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.5]

for path in sys.argv[1:]:
    games = [json.loads(line) for line in open(path)]
    per_game = []
    for g in games:
        rows = []
        for d in g["decisions"]:
            if d["played"] not in d["table"] or d["chosen"] not in d["table"]:
                continue
            least = min(e[2] for e in d["table"].values())
            allowed = {m: e for m, e in d["table"].items() if e[2] <= least + 1e-9 and d["truth"].get(m, [0, 0, None])[2] is not None}
            if allowed:
                rows.append((d, allowed))
        per_game.append(rows)
    rows = [r for g in per_game for r in g]
    level = [r for r in rows if abs(r[0]["balance"]) <= 2 and not r[0]["in_check"]]
    print(f"== {games[0]['team']}: {len(games)} games, {len(rows)} decisions, {len(level)} at level material")

    def stats(sample, weight):
        piece = king = same = won = moved = 0
        deep = 0.0
        for d, allowed in sample:
            m = max(allowed, key=lambda u: allowed[u][0] - weight * allowed[u][3])
            t = d["truth"][m]
            piece += t[0] <= -300 and not t[1]
            won += t[0] >= 300
            moved += m != max(allowed, key=lambda u: allowed[u][0])
            king += t[1]
            deep += max(-CLIP, min(CLIP, t[2]))
            same += m == d["played"]
        n = max(1, len(sample))
        return 1000 * piece / n, 1000 * king / n, deep / n, same / n, 1000 * won / n, moved / n

    base = None
    rng = random.Random(2)
    level_games = [[r for r in g if abs(r[0]["balance"]) <= 2 and not r[0]["in_check"]] for g in per_game]
    for weight in WEIGHTS:
        p, k, deep, same, won, moved = stats(level, weight)
        pa, ka, deepa, samea, wona, moveda = stats(rows, weight)
        note = ""
        if weight > 0:
            sims = []
            for _ in range(600):
                pick = [level_games[rng.randrange(len(level_games))] for _ in level_games]
                sample = [r for g in pick for r in g]
                sims.append(stats(sample, weight)[0] - stats(sample, 0.0)[0])
            sims.sort()
            note = f" | level piece loss against weight 0: {sims[15]:+.1f} to {sims[584]:+.1f}, lower in {sum(s < 0 for s in sims) / len(sims):.0%}"
        print(f"   weight {weight:4.2f}: level piece lost {p:5.1f} won {won:5.1f} king {k:4.1f} depth-4 {deep:+5.0f} same as the team {same:.1%} changed {moved:.1%} | "
              f"all piece lost {pa:5.1f} won {wona:5.1f} king {ka:4.1f} depth-4 {deepa:+5.0f}{note}")

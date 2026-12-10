"""Reads a1-own.py output: how much opponent error our choices induce, how much the near-equal alternatives
would, and what re-picking by score + LAMBDA * G costs by the clean judge.
    python a1-own-read.py OUT.jsonl [MIN_OPPONENT_RATING] [MARGIN]
A move row is [score, G, G by the network alone, G from walking in, G from leaving attacked, G from the king,
clean one-reply net of the move, depth-4 value of the true position, then with searched costs: G, G by the
network alone, G from walking in, G from leaving attacked].  One-off analysis code."""
import json, random, sys
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
margin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
games = [g for g in map(json.loads, open(sys.argv[1])) if rating.get(g["opponent"], 0.0) >= floor]
per_game = []
for g in games:
    rows = []
    for d in g["decisions"]:
        if abs(d["balance"]) > 2 or d["in_check"] or d["chosen"] not in d["moves"]:
            continue
        rows.append(d)
    per_game.append(rows)
decisions = [d for rows in per_game for d in rows]
print(f"{len(games)} games against teams rated {floor:.0f}+, {len(decisions)} decisions at level material, margin {margin}")


def near(d):
    best = max(e[0] for e in d["moves"].values())
    return {u: e for u, e in d["moves"].items() if e[0] >= best - margin}


def pick(d, lam, column=8):
    options = near(d)
    return max(options, key=lambda u: options[u][0] + lam * options[u][column])


def summary(sample, lam, column=8):
    n = max(1, len(sample))
    g = gs = walk = left = own_left = own_won = deep = changed = drop = 0.0
    deep_n = 0
    for d in sample:
        u = pick(d, lam, column)
        e, c = d["moves"][u], d["moves"][d["chosen"]]
        g += e[1]; gs += e[8]; walk += e[10]; left += e[11]
        own_left += e[6] <= -300; own_won += e[6] >= 300
        changed += u != d["chosen"]; drop += c[0] - e[0]
        if e[7] is not None and c[7] is not None:
            deep += e[7] - c[7]; deep_n += 1
    return {"G": 1000 * g / n, "Gs": 1000 * gs / n, "walk": 1000 * walk / n, "left": 1000 * left / n, "own_left": 1000 * own_left / n,
            "own_won": 1000 * own_won / n, "changed": changed / n, "drop": drop / n, "deep": deep / max(1, deep_n)}


played = [d for d in decisions if d["played"] in d["moves"] and d["realised"] is not None]
m = max(1, len(played))
print(f"after the moves really played ({len(played)}), points the reply gave away per 1000 decisions:")
print(f"   one-capture count: model said {1000 * sum(d['moves'][d['played']][1] for d in played) / m:.1f}, network alone {1000 * sum(d['moves'][d['played']][2] for d in played) / m:.1f}, real {1000 * sum(d['realised'][0] for d in played) / m:.1f}")
print(f"   searched:          model said {1000 * sum(d['moves'][d['played']][8] for d in played) / m:.1f}, network alone {1000 * sum(d['moves'][d['played']][9] for d in played) / m:.1f}, real {1000 * sum(d['realised'][3] for d in played) / m:.1f}")
rank = sorted(played, key=lambda d: d["moves"][d["played"]][8])
fifths = [rank[i * len(rank) // 5:(i + 1) * len(rank) // 5] for i in range(5)]
print("   searched, by fifth of what the model said (said / real per 1000): " + " ".join(f"{1000 * sum(d['moves'][d['played']][8] for d in f) / max(1, len(f)):.0f}/{1000 * sum(d['realised'][3] for d in f) / max(1, len(f)):.0f}" for f in fifths))
count = sum(len(near(d)) for d in decisions) / max(1, len(decisions))
top = sum(max(e[8] for e in near(d).values()) for d in decisions) / max(1, len(decisions))
mean = sum(sum(e[8] for e in near(d).values()) / len(near(d)) for d in decisions) / max(1, len(decisions))
print(f"moves within the margin: {count:.1f} per decision; searched G of the search's choice {summary(decisions, 0.0)['Gs']:.1f}, mean over the near moves {1000 * mean:.1f}, best near move {1000 * top:.1f} (per 1000 decisions, expected points)")
rng = random.Random(5)
resamples = [[d for rows in (per_game[rng.randrange(len(per_game))] for _ in per_game) for d in rows] for _ in range(300)]
base = [summary(r, 0.0)["Gs"] for r in resamples]
print("re-picking among the near moves by score + lambda * G (G with searched costs):")
for column, tag in ((8, "model"), (9, "network alone")):
    for lam in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 100.0):
        s = summary(decisions, lam, column)
        ratio = sorted(summary(r, lam, column)["Gs"] / max(1e-9, b) for r, b in zip(resamples, base))
        print(f"   {tag:13s} lambda {lam:6.2f}: G {s['Gs']:6.1f} (x{ratio[150]:.2f}, {ratio[7]:.2f}-{ratio[292]:.2f}; walk-in {s['walk']:5.1f}, left attacked {s['left']:5.1f}; one-capture count {s['G']:6.1f}) | "
              f"changed {s['changed']:5.1%}, score given up {s['drop']:.4f} | own: leaves {s['own_left']:5.1f}, wins {s['own_won']:5.1f} per 1000, depth-4 value {s['deep']:+.0f} cp")

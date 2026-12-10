"""The games in which the opponent was first a piece up (first-piece.py), at the move where the piece went: what
the replayed v9 table (seat-replay.py, our own seat) picks there with an extra weight on the belief's material
at risk, and whether that pick keeps the material on the true board.
    PYTHONPATH=. python decisive.py SEAT-OWN.jsonl WEIGHT[,WEIGHT...]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)

seat = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    seat[g["id"]] = {d["ply"]: d for d in g["decisions"]}
weights = [float(w) for w in sys.argv[2].split(",")]
rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}

cases = []
for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    if (g["whiteVersion"] if white else g["blackVersion"]) != 9 or path.stem not in seat:
        continue
    try:
        r = fp.analyse(g, white)
    except Exception:  # noqa: BLE001
        r = None
    if r is None:
        continue
    d = seat[path.stem].get(r["ply"] - 2)
    other = g["black"] if white else g["white"]
    cases.append((path.stem, rating.get(other, 0.0), r, d))
print(f"{len(cases)} games in which the opponent was first a piece up; the decisive move is in the replay for {sum(c[3] is not None for c in cases)}")
for weight in weights:
    out = collections.Counter()
    lines = []
    for game, strength, r, d in cases:
        if d is None or r["mine"] not in d["truth"]:
            out["not replayed"] += 1
            continue
        least = min(e[2] for e in d["table"].values())
        allowed = {m: e for m, e in d["table"].items() if e[2] <= least + 1e-9 and m in d["truth"]}
        base = max(allowed, key=lambda u: allowed[u][0])
        pick = max(allowed, key=lambda u: allowed[u][0] - weight * allowed[u][3])
        played_judge, pick_judge = d["truth"][r["mine"]][0], d["truth"][pick][0]
        best = max(t[0] for t in d["truth"].values())
        if base != r["mine"]:
            kind = "the replay itself plays another move"
        elif best - played_judge < 200:
            kind = "no move kept the material"
        elif pick == r["mine"]:
            kind = "same move"
        elif pick_judge - played_judge >= 200:
            kind = "another move that keeps the material"
        else:
            kind = "another move that loses it too"
        out[kind] += 1
        lines.append(f"      {game} vs {strength:4.0f} ply {r['ply'] - 2:3d} {r['how']:24s} {r['mine']} (said {allowed.get(r['mine'], [0, 0, 0, -1])[3]:.3f}, judge {played_judge:+d}) -> {pick} (said {allowed[pick][3]:.3f}, judge {pick_judge:+d}): {kind}")
    print(f"   weight {weight}: " + ", ".join(f"{k} {v}" for k, v in out.most_common()))
    if weight == weights[-1]:
        print("\n".join(lines))

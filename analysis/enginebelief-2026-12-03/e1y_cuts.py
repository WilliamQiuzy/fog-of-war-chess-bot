"""Where the shipped setting helps and where it hurts: cuts of e1y's decisions by what the bot knows at the board."""
import json, sys
from collections import defaultdict
from pathlib import Path
from sprint.bot.engine_adviser import weighted_values
from sprint.bot.search_bot import overrule

folder = Path(sys.argv[1]); call, particles, aversion, veto = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
rows = [json.loads(line) for path in sorted(folder.glob("*.jsonl")) for line in path.read_text().splitlines()]
LARGE = 0.15
def loss(r, u):
    a = r["judged"].get(u)
    return None if a is None or a[0] is None else r["before"] - a[0]
cuts = defaultdict(lambda: [0, 0, 0.0, 0, 0, 0.0])   # n, replaced, diff sum, fixed, new, pick loss sum
def add(key, r, move):
    a, b = loss(r, move), loss(r, r["pick"])
    if a is None or b is None:
        return
    c = cuts[key]
    c[0] += 1; c[1] += move != r["pick"]; c[2] += a - b; c[3] += b >= LARGE > a; c[4] += a >= LARGE > b; c[5] += b
for r in rows:
    asked = r["calls"].get(call)
    if asked is None:
        continue
    values = weighted_values([(w, v) for w, v in asked["rows"][:particles]], aversion)
    move, gain = overrule(r["pick"], asked["cands"], values, veto)
    band = "ahead" if r["mat"] >= 2 else "level" if r["mat"] >= -1 else "behind"
    cov = asked["cov"]
    add(("1 coverage", "<0.1" if cov < 0.1 else "0.1-0.3" if cov < 0.3 else "0.3-0.7" if cov < 0.7 else "0.7-1"), r, move)
    add(("2 band x coverage", band + (" cov<0.3" if cov < 0.3 else " cov>=0.3")), r, move)
    n = r["particles"]
    add(("3 belief size", "<=16" if n <= 16 else "17-200" if n <= 200 else "201-2000" if n <= 2000 else ">2000"), r, move)
    s = r.get("smat")
    if s is not None:
        add(("4 search's material", "<-300" if s < -300 else "-300..-100" if s < -100 else "-100..100" if s <= 100 else "100..300" if s <= 300 else "300..600" if s <= 600 else ">600"), r, move)
    add(("5 ply", "12-29" if r["ply"] < 30 else "30-59" if r["ply"] < 60 else "60-99" if r["ply"] < 100 else "100+"), r, move)
    if move != r["pick"]:
        add(("6 gain when replaced", "0.03-0.05" if gain < 0.05 else "0.05-0.10" if gain < 0.10 else "0.10-0.20" if gain < 0.2 else "0.20+"), r, move)
        add(("7 pick's value when replaced", "<0.3" if values[r["pick"]] < 0.3 else "0.3-0.5" if values[r["pick"]] < 0.5 else "0.5-0.7" if values[r["pick"]] < 0.7 else "0.7-0.9" if values[r["pick"]] < 0.9 else "0.9+"), r, move)
    best = max(values.values())
    add(("8 engine's best value", "<0.3" if best < 0.3 else "0.3-0.5" if best < 0.5 else "0.5-0.7" if best < 0.7 else "0.7-0.9" if best < 0.9 else "0.9+"), r, move)
print(f"setting {call} {particles} a={aversion} m={veto}: {len(rows)} decisions")
last = None
for key in sorted(cuts):
    if key[0] != last:
        print(f"\n{key[0][2:]:28s}     n  replaced  pick loss  difference   fixed  new")
        last = key[0]
    n, rep, diff, fixed, new, base = cuts[key]
    print(f"  {key[1]:26s} {n:5d}   {rep / n:5.1%}    {100 * base / n:5.2f}%    {100 * diff / n:+5.2f}%   {fixed:4d} {new:4d}")

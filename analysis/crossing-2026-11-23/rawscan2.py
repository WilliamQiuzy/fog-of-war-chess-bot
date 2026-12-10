"""Raw archive (games of any length): per opponent team and per trapping team, what the blind queen on a4 (White: c3 + Qa4
within the first 3 own moves) and on a5 (Black: c6 + Qa5) really did.  One-off analysis code."""
import glob, gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fow-sprint/runs/analysis/openings-2026-11-22"))
from load import ratings
ROOT = Path.home() / "fow-sprint"
rating = ratings()
strong = {t for t, v in rating.items() if v >= 1850}
pat = {"White c3+Qa4": (0, {"c2c3", "d1a4"}, "1-0", "white", "black"), "Black c6+Qa5": (1, {"c7c6", "d8a5"}, "0-1", "black", "white")}
victims = {k: defaultdict(lambda: [0, 0, 0, 0, 0, 0]) for k in pat}      # opp team -> [n, quick, wins] before 11-08, then since
trappers = {k: defaultdict(lambda: [0, 0.0, 0, 0.0]) for k in pat}       # team -> [n with, points with, n without, points without] vs 1850+
for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
    with gzip.open(path, "rt") as source:
        for line in source:
            d = json.loads(line)
            if d["white"] == d["black"] or d.get("result") not in ("1-0", "0-1", "1/2-1/2"):
                continue
            if rating.get(d["white"], 0) < 1700 or rating.get(d["black"], 0) < 1700:
                continue
            for name, (off, need, win, me, opp) in pat.items():
                if d[opp] not in strong:
                    continue
                points = 1.0 if d["result"] == win else 0.5 if d["result"] == "1/2-1/2" else 0.0
                has = need <= set(d["moves"][off::2][:3])
                t = trappers[name][d[me]]
                t[0 if has else 2] += 1; t[1 if has else 3] += points
                if has:
                    v = victims[name][d[opp]]
                    base = 3 if d["createdAt"] >= "2026-11-08" else 0
                    v[base] += 1
                    v[base + 1] += d["result"] == win and len(d["moves"]) <= 12 and d.get("reason") == "King capturable"
                    v[base + 2] += d["result"] == win
for name in pat:
    print(f"== {name} within the first 3 own moves, opponents rated 1850+ (raw archive, any game length)")
    print("   opponent team: before 11-08 games / king won within 12 plies / trapper wins | since 11-08 the same")
    for team, v in sorted(victims[name].items(), key=lambda kv: -(kv[1][1] + kv[1][4])):
        print(f"   {team:22s} {v[0]:4d} / {v[1]:3d} / {v[2]:3d} | {v[3]:4d} / {v[4]:3d} / {v[5]:3d}")
    print("   trapping team: games with the pattern, score | its other games of that colour against 1850+, score")
    for team, t in sorted(trappers[name].items(), key=lambda kv: -kv[1][0]):
        if t[0] >= 15:
            print(f"   {team:22s} (rated {rating.get(team, 0):.0f}) {t[0]:4d} games {100.0 * t[1] / t[0]:5.1f}% | {t[2]:5d} games {100.0 * t[3] / max(1, t[2]):5.1f}%")

"""Reality check on the raw replay archive (games of ANY length; load.py drops games under 20 plies): how often
does a blind queen/bishop on the a4-e8 (or a5-e1) diagonal really win the king early?  One-off analysis code."""
import glob, gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fow-sprint/runs/analysis/openings-2026-11-22"))
from load import ratings
ROOT = Path.home() / "fow-sprint"
rating = ratings()
strong = {t for t, v in rating.items() if v >= 1850}
total = short = 0
lengths = Counter()
pat = {"White c3+Qa4 in first 3 own moves": (0, {"c2c3", "d1a4"}, "1-0", "black"), "Black c6+Qa5 in first 3 own moves": (1, {"c7c6", "d8a5"}, "0-1", "white")}
rows = defaultdict(list)
short_strong = Counter(); seat_strong = Counter()
for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
    with gzip.open(path, "rt") as source:
        for line in source:
            d = json.loads(line)
            if d["white"] == d["black"] or d.get("result") not in ("1-0", "0-1", "1/2-1/2"):
                continue
            if rating.get(d["white"], 0) < 1700 or rating.get(d["black"], 0) < 1700:
                continue
            total += 1
            n = len(d["moves"])
            if n < 20:
                short += 1
            if d["createdAt"] >= "2026-11-08":
                for side in ("white", "black"):
                    if d[side] in strong:
                        seat_strong[side] += 1
                        if n < 20:
                            short_strong[(side, "lost" if d["result"] == ("0-1" if side == "white" else "1-0") else "won/drew")] += 1
            for name, (off, need, win, opp) in pat.items():
                if need <= set(d["moves"][off::2][:3]):
                    rows[name].append((d[opp], d["createdAt"], n, d["result"] == win, d.get("reason"), d["white" if off == 0 else "black"]))
print(f"games between 1700+ teams with a result: {total}; shorter than 20 plies: {short} ({100.0 * short / total:.2f}%)")
print("since 2026-11-08, seats of 1850+ teams:", dict(seat_strong), "of which in games under 20 plies:", dict(short_strong))
for name, rs in rows.items():
    print(name, "- games:", len(rs), "trapper teams:", Counter(r[5] for r in rs).most_common(5))
    for label, sub in (("all 1700+ opponents", rs), ("opponent 1850+", [r for r in rs if r[0] in strong]), ("opponent 1850+ since 11-08", [r for r in rs if r[0] in strong and r[1] >= "2026-11-08"])):
        if not sub:
            continue
        quick = [r for r in sub if r[3] and r[2] <= 12 and r[4] == "King capturable"]
        print(f"   {label}: {len(sub)} games; trapper won by king capture within 12 plies: {len(quick)} ({100.0 * len(quick) / len(sub):.1f}%); "
              f"trapper's overall score {100.0 * sum(r[3] for r in sub) / len(sub):.0f}% wins; quick victims: {Counter(r[0] for r in quick).most_common(8)}")

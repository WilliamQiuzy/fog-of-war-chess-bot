"""Do ladder opponents punish the errors the judge sees?  From e1x rows: after one of our moves that the judge
(Stockfish depth 10 on the true board) rates a large error, how much of the lost win probability is still lost
when we are next to move (the opponent's reply taken into account)."""
import json, sys
from collections import defaultdict
from pathlib import Path

folder = Path(sys.argv[1])
games = json.loads((folder / "games.json").read_text())
strong = set(games["strong"])
by_game = defaultdict(list)
for path in folder.glob("*.jsonl"):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        by_game[r["id"]].append(r)
out = defaultdict(lambda: [0, 0.0, 0.0, 0, 0])   # n, loss by our move, still lost after their reply, punished fully, forgiven
for gid, rows in by_game.items():
    rows.sort(key=lambda r: r["ply"])
    for a, b in zip(rows, rows[1:]):
        if b["ply"] != a["ply"] + 2 or a["actual_after"][0] is None:
            continue
        loss = a["before"] - a["actual_after"][0]
        kept = a["before"] - b["before"]          # what is still gone when we move again
        size = "large (0.15+)" if loss >= 0.15 else "medium (0.05-0.15)" if loss >= 0.05 else None
        if size is None:
            continue
        band = "ahead 2+" if a["mat"] >= 2 else "level" if a["mat"] >= -1 else "behind"
        for key in ((size, "all"), (size, "1850+" if gid in strong else "others"), (size, band)):
            c = out[key]
            c[0] += 1; c[1] += loss; c[2] += kept; c[3] += kept >= 0.67 * loss; c[4] += kept <= 0.33 * loss
print("our errors by the judge, and what the opponent's reply left of them (consecutive sampled moves)")
print("  size                group        n   mean loss  still lost after the reply  punished (2/3+)  forgiven (1/3-)")
for key in sorted(out):
    n, loss, kept, hit, miss = out[key]
    print(f"  {key[0]:18s}  {key[1]:9s} {n:5d}    {100 * loss / n:5.1f}%        {100 * kept / n:5.1f}% ({kept / loss:4.0%})           {hit / n:4.0%}            {miss / n:4.0%}")

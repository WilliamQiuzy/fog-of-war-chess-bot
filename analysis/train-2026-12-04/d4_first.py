"""White games of one openings listing: was d2d4 played before g1f3, was the pawn taken, what then.  Scratch."""
import collections
import re
import sys

US = float(sys.argv[2]) if len(sys.argv) > 2 else 1855.0
by = collections.defaultdict(lambda: [0.0, 0, 0.0])
rows = collections.defaultdict(list)
for line in open(sys.argv[1]):
    found = re.match(r"(\S+) W (\d\.\d) (.*?)\s+(\d+) len", line)
    if not found or "e2e4" not in line:
        continue
    points, rating = float(found.group(2)), float(found.group(4))
    moves = line[line.index("e2e4"):].split()
    ours, theirs = moves[0::2], moves[1::2]
    expected = 1 / (1 + 10 ** ((rating - US) / 400))
    if "d2d4" not in ours:
        key = "no d4 in the first 7 moves"
    else:
        k = ours.index("d2d4")
        if "g1f3" in ours[:k]:
            key = "d4 after Nf3"
        else:
            reply = theirs[k] if k < len(theirs) else "?"
            after = ours[k + 1] if k + 1 < len(ours) else "?"
            key = f"d4 before Nf3 (move {k + 1}): " + (f"pawn taken, then {after}" if reply in ("c5d4", "e5d4") else "pawn not taken")
    by[key][0] += points; by[key][1] += 1; by[key][2] += expected
    rows[key].append(" ".join(moves[:12]) + f"  {points}  vs {rating:.0f}")
for key, (points, count, expected) in sorted(by.items()):
    print(f"{key}: {points}/{count} (expected {expected:.1f})")
for key in sorted(rows):
    if "taken, then" in key or "not taken" in key:
        print(key)
        print("   " + "\n   ".join(rows[key]))

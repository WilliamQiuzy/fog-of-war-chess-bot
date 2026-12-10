"""What the opponent played in the crossings that the designed White book wins (test half): its move sequences up to
the king capture, per team.  One-off analysis code."""
import json, pickle, sys
from collections import Counter
from pathlib import Path
import chess
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cross import Game, cross
data = pickle.load(open(HERE / "pool.pkl", "rb"))
books = json.load(open(HERE / "designed-books.json"))
lines = []
for us, name in ((True, "best single"), (False, "best pooled")):
    book = [chess.Move.from_uci(u) for u in [b for b in books if b["white"] == us and b["name"] == name][0]["book"]]
    seqs, kinds, losses = Counter(), Counter(), Counter()
    for g in data["pool"]["test"][not us]:
        out = cross(book, us, Game(g, not us))
        opp = " ".join(g["moves"][(1 if us else 0):out[1]:2])
        if out[0] == "W":
            seqs[opp] += 1; kinds[out[2]] += 1
        elif out[0] == "L":
            losses[(out[2], opp)] += 1
    lines.append(f"{'White' if us else 'Black'} {name}: {sum(seqs.values())} W in {len(data['pool']['test'][not us])} test crossings, by kind {dict(kinds)}")
    lines.append("   opponent's moves before our capture: " + "; ".join(f"{k} x{v}" for k, v in seqs.most_common(12)))
    lines.append("   L: " + "; ".join(f"{k[1]} ({k[0]}) x{v}" for k, v in losses.most_common(8)))
print("\n".join(lines))
(HERE / "examples.txt").write_text("\n".join(lines) + "\n")

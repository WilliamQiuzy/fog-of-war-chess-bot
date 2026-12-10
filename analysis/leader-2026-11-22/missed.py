"""Our decisions (seat-replay.py tables of our own ladder games) at which some move wins material on the true
board (one-move judge, 300 cp or more), at level material: does the replayed v9 play such a move, and if not,
what did its table say of the best one -- its rank, its score against the chosen move's, king risk (the king
rule), the belief's material at risk.
    python missed.py SEAT-OWN.jsonl
One-off analysis script, not repository code.
"""
import collections, json, sys
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
games = [json.loads(line) for line in open(sys.argv[1])]
for band, test in (("1850+", lambda r: r >= 1850), ("below 1850", lambda r: r < 1850)):
    c = collections.Counter()
    examples = []
    for g in games:
        if not test(rating.get(g["opponent"], 0.0)):
            continue
        for d in g["decisions"]:
            if abs(d["balance"]) > 2 or d["in_check"]:
                continue
            c["level decisions"] += 1
            winners = {m: t for m, t in d["truth"].items() if t[0] >= 300 and not t[1]}
            if not winners:
                continue
            c["a move wins material"] += 1
            best = max(winners, key=lambda m: winners[m][0])
            chosen, played = d["chosen"], d["played"]
            c["game move won"] += played in winners
            if chosen in winners:
                c["the replay takes it"] += 1
                continue
            table = d["table"]
            if best not in table or chosen not in table:
                c["not in the table"] += 1
                continue
            least = min(e[2] for e in table.values())
            order = sorted(table, key=lambda m: -table[m][0])
            b, ch = table[best], table[chosen]
            if b[2] > least + 1e-9:
                kind = "king rule: the winning move has more king risk"
            elif ch[0] - b[0] < 0.03:
                kind = "near tie (score within 0.03)"
            elif b[3] >= 0.15:
                kind = "belief: the capture puts 150+ cp at risk"
            elif ch[1] - b[1] >= 0.1:
                kind = "value: the search prefers another move by 0.1+"
            else:
                kind = "value: the search prefers another move by less"
            c[kind] += 1
            examples.append(f"      {g['id']} vs {g['opponent'][:16]:16s} ply {d['ply']:3d}: best {best} (judge {winners[best][0]:+d}; rank {order.index(best) + 1}, score {b[0]:+.3f}, value {b[1]:+.3f}, king {b[2]:.3f}, at risk {b[3]:.3f}) "
                            f"chosen {chosen} (score {ch[0]:+.3f}, value {ch[1]:+.3f}, king {ch[2]:.3f}, judge {d['truth'][chosen][0]:+d}) played {played} | {kind} | {d['fen']}")
    n = max(1, c["a move wins material"])
    print(f"== against teams rated {band}: {c['level decisions']} level decisions; a move wins material at {c['a move wins material']} ({1000 * c['a move wins material'] / max(1, c['level decisions']):.1f} per 1000); "
          f"the replay takes it at {c['the replay takes it']} ({c['the replay takes it'] / n:.0%}); the game's own move won material at {c['game move won']} ({c['game move won'] / n:.0%})")
    for kind, count in c.most_common():
        if kind not in ("level decisions", "a move wins material", "the replay takes it", "game move won"):
            print(f"   not taken -- {kind}: {count}")
    print("\n".join(examples[:60]))

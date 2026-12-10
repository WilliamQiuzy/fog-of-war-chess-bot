import json, sys
from collections import defaultdict
rows = [r for path in sys.argv[1:] for r in json.loads(open(path).read())]
BINS = [0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]
def table(rows, title):
    print(f"{title}: {len(rows)} moves, the reply could win a piece after {sum(r['true'] >= 300 for r in rows) / len(rows):.1%} (belief said {sum(r['p_big'] for r in rows) / len(rows):.1%})")
    groups = defaultdict(list)
    for r in rows:
        for i in range(len(BINS) - 1):
            if BINS[i] <= r["p_big"] < BINS[i + 1] or (i == 0 and r["p_big"] < BINS[1]):
                groups[i].append(r); break
    for i in sorted(groups):
        g = groups[i]
        print(f"   belief {BINS[i]:5.3f}-{BINS[i + 1]:4.2f}: {len(g):6d} moves | belief mean {sum(r['p_big'] for r in g) / len(g):6.1%} | true {sum(r['true'] >= 300 for r in g) / len(g):6.1%} | true loss mean {sum(r['true'] for r in g) / len(g):5.0f} cp vs belief {sum(r['mean'] for r in g) / len(g):5.0f}")
table(rows, "all moves")
table([r for r in rows if r["piece"] == "q"], "queen moves")
table([r for r in rows if r["piece"] == "r"], "rook moves")
table([r for r in rows if r["piece"] in "nb"], "minor-piece moves")
table([r for r in rows if r["particles"] >= 2000], "moves with 2000+ particles")
table([r for r in rows if r["particles"] < 200], "moves with <200 particles")
lost = [r for r in rows if r["true"] >= 300]
print("when the reply could win a piece: truth in the belief (weight > 0) in", f"{sum(r['truth_weight'] > 0 for r in lost) / len(lost):.0%};",
      "belief chance of it: median", sorted(r["p_big"] for r in lost)[len(lost) // 2], "| share with belief chance < 2%:", f"{sum(r['p_big'] < 0.02 for r in lost) / len(lost):.0%}")
print("truth in the belief overall:", f"{sum(r['truth_weight'] > 0 for r in rows) / len(rows):.0%}", "| by size:",
      {name: f"{sum(r['truth_weight'] > 0 for r in g) / max(1, len(g)):.0%} of {len(g)}" for name, g in (("<200", [r for r in rows if r['particles'] < 200]), ("200-1999", [r for r in rows if 200 <= r['particles'] < 2000]), ("2000-19999", [r for r in rows if 2000 <= r['particles'] < 20000]), ("20000", [r for r in rows if r['particles'] >= 20000]))})

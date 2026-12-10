"""Pick the designed books from the beam-search histories (design half only) and write designed-books.json.
Rule (fixed before any test-half number was looked at): of the last depth's beam, the node with the highest
W - L per 100 in steps of 0.25, ties by the mean value -- once by the single-crossing objective ("best single",
the pre-registered one) and once by the pooled objective ("best pooled").  The same at depth 10 for reference.
One-off analysis code, not repository code.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
STEP = 0.25

rows = []
for name in ("white", "black"):
    path = HERE / f"design-{name}.json"
    if not path.exists():
        continue
    history = json.load(open(path))["history"]
    for depth, label in ((len(history), "best"), (10, "d10")):
        if depth > len(history):
            continue
        beam = history[depth - 1]["beam"]
        single = max(beam, key=lambda c: (round(c["single"] / STEP), c["value_single"]))
        pooled = max(beam, key=lambda c: (round(c["pooled"] / STEP), c["value_pooled"]))
        rows.append({"name": f"{label} single", "white": name == "white", "book": single["moves"], "design_single": single["single"], "design_pooled": single["pooled"]})
        if pooled["moves"] != single["moves"]:
            rows.append({"name": f"{label} pooled", "white": name == "white", "book": pooled["moves"], "design_single": pooled["single"], "design_pooled": pooled["pooled"]})
# controls that set no trap and move nothing forward: what a fixed book scores by simply not hanging anything
rows.append({"name": "control Nf3-g1", "white": True, "book": ["g1f3", "f3g1"] * 6, "design_single": 0.0, "design_pooled": 0.0})
rows.append({"name": "control Nf6-g8", "white": False, "book": ["g8f6", "f6g8"] * 6, "design_single": 0.0, "design_pooled": 0.0})
rows = [r for r in rows if (HERE / f"design-{'white' if r['white'] else 'black'}.json").exists() or r["name"].startswith("control")]
json.dump(rows, open(HERE / "designed-books.json", "w"), indent=1)
for r in rows:
    print(f"{'white' if r['white'] else 'black'} {r['name']:12s} design single {r['design_single']:+.2f} pooled {r['design_pooled']:+.2f} | {' '.join(r['book'])}")

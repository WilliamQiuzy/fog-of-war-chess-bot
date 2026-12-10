"""Our own ladder games (data/ladder/games) as the JSON-lines records seat-multi.py and regret.py read.
    python own-all.py OUT.jsonl [MIN_VERSION]
One-off analysis code."""
import glob, json, sys
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
out, least = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 9
kept = 0
with out.open("w") as sink:
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.load(open(path))
        side = "white" if g["white"] == "Preface" else "black"
        if g[side + "Version"] < least or g.get("result") not in ("1-0", "0-1", "1/2-1/2"):
            continue
        control = g.get("timeControl") or {}
        tc = [float(control.get("baseSeconds", control.get("base", 180.0))), float(control.get("incrementSeconds", control.get("increment", 2.0)))]
        sink.write(json.dumps({"id": g["id"], "createdAt": g["createdAt"], "white": g["white"], "black": g["black"], "side": side,
                               "whiteVersion": g["whiteVersion"], "blackVersion": g["blackVersion"], "result": g["result"],
                               "reason": g.get("reason"), "tc": tc, "moves": [f["move"] for f in g["frames"][1:]]}) + "\n")
        kept += 1
print(kept, "games ->", out)

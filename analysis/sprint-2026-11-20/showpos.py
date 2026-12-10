"""True board and our view side by side at given plies of a ladder game, with the moves around them."""
import json, sys
from pathlib import Path
game = json.loads((Path.home() / "fow-sprint/data/ladder/games" / f"{sys.argv[1]}.json").read_text())
white = game["white"] == "Preface"
side = "white" if white else "black"
frames = game["frames"]
for ply in map(int, sys.argv[2:]):
    f = frames[ply]
    print(f"{sys.argv[1]} after ply {ply} (we are {side}; last move {f.get('move')}, next {frames[ply + 1].get('move') if ply + 1 < len(frames) else '-'}), clocks {f.get('clocks')}")
    for rank in range(7, -1, -1):
        print("   ", rank + 1, f["board"][rank * 8:rank * 8 + 8], "  ", f[side][rank * 8:rank * 8 + 8])
    print("      abcdefgh    abcdefgh")

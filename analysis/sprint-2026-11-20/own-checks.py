"""Checks faced in our ladder games by version: from the fog (no attacker of the king in view) or in view, how often
the king was then lost, and how the king losses split; the same for the opponents in those games."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import chess
from sprint.starter_rules import FowBoard, observation
s = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
rating = {g["id"]: g["opponent_rating"] for g in s["games"]}
acc = defaultdict(lambda: defaultdict(int))
for path in sorted((Path.home() / "fow-sprint/data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    v = g["whiteVersion"] if white else g["blackVersion"]
    band = "1750+" if rating.get(path.stem, 1700) >= 1750 else "<1750"
    truth = FowBoard()
    frames = g["frames"]
    for t, f in enumerate(frames[1:]):
        move = chess.Move.from_uci(f["move"])
        mover = truth.turn
        who = "ours" if mover == white else "theirs"
        king = truth.king(mover)
        checked = king is not None and truth.is_attacked_by(not mover, king)
        view = observation(truth, mover)
        seen = checked and any(view[sq] != "?" for sq in truth.attackers(not mover, king))
        after = truth.copy(); after.push(move)
        k2 = after.king(mover)
        lost = k2 is None or after.is_attacked_by(not mover, k2)
        for key in ((f"v{v}", band, who), (f"v{v}", "all", who)):
            a = acc[key]
            a["n"] += 1
            if checked and not seen: a["hidden"] += 1; a["hidden_lost"] += lost
            elif checked: a["visible"] += 1; a["visible_lost"] += lost
            elif lost: a["walked"] += 1
        truth.push(move)
for key in sorted(acc):
    a = acc[key]; n = a["n"]
    print(f"{key[0]:3s} vs {key[1]:6s} {key[2]:6s} {n:5d} moves | checks from the fog {1000 * a['hidden'] / n:5.1f} per 1000 (king lost {a['hidden_lost']}/{a['hidden']}) | in view {1000 * a['visible'] / n:5.1f} (lost {a['visible_lost']}/{a['visible']}) | walked into an attack {a['walked']}")

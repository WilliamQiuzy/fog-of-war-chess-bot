"""After the opponent leaves a piece to be won (its move judged -300 or worse one move ahead on the true board,
its king not left to be taken), at level material: do we win material with our reply, and if not, what did the
replayed v9 table say of the winning move.  Our own ladder games (seat-replay.py tables), by opponent strength.
    PYTHONPATH=. python missed2.py SEAT-OWN.jsonl
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
from sprint.starter_rules import FowBoard  # noqa: E402

rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
seat = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    seat[g["id"]] = {d["ply"]: d for d in g["decisions"]}


def look(c, lines, d, game, other, t, move, value):
    c["left"] += 1
    winners = {m: v for m, v in d["truth"].items() if v[0] >= 300 and not v[1]}
    played, chosen = d["played"], d["chosen"]
    c["game won"] += played in winners
    c["replay wins"] += chosen in winners
    if not winners:
        c["no reply of ours wins 300"] += 1
        return
    if played in winners:
        return
    best = max(winners, key=lambda m: winners[m][0])
    table = d["table"]
    if best not in table or played not in table:
        c["not in the table"] += 1
        return
    least = min(e[2] for e in table.values())
    order = sorted(table, key=lambda m: -table[m][0])
    b, p = table[best], table[played]
    if b[2] > least + 1e-9:
        kind = "king rule: the winning move has more king risk"
    elif b[3] >= 0.1 and p[1] - b[1] >= 0.03:
        kind = "belief: the winning capture puts 100+ cp at risk"
    elif p[0] - b[0] < 0.03:
        kind = "near tie (score within 0.03)"
    else:
        kind = "value: the search prefers the other move"
    c["missed: " + kind] += 1
    lines.append(f"      {game} vs {other[:14]:14s} ply {t + 1:3d} after {move.uci()} (judge {value:+d}): winning {best} (judge {winners[best][0]:+d}; rank {order.index(best) + 1}/{len(order)}, score {b[0]:+.3f}, "
                 f"value {b[1]:+.3f}, king {b[2]:.3f}, at risk {b[3]:.3f}) | played {played} (score {p[0]:+.3f}, value {p[1]:+.3f}, at risk {p[3]:.3f}, judge {d['truth'][played][0]:+d}) | {kind} | {d['fen']}")


for band, test in (("1850+", lambda r: r >= 1850), ("below 1850", lambda r: r < 1850)):
    c = collections.Counter()
    lines = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        other = g["black"] if white else g["white"]
        if (g["whiteVersion"] if white else g["blackVersion"]) != 9 or path.stem not in seat or not test(rating.get(other, 0.0)):
            continue
        frames = g["frames"]
        truth = FowBoard()
        for t, frame in enumerate(frames[1:]):
            mover_white = t % 2 == 0
            move = chess.Move.from_uci(frame["move"])
            if mover_white != white and abs(fp.balance(frames[t]["board"], white)) <= 2:
                try:
                    value = fp.judge(truth, move, mover_white)
                except Exception:  # noqa: BLE001
                    value = 0
                d = seat[path.stem].get(t + 1)
                if -900 < value <= -300 and d is not None and t + 2 < len(frames):
                    look(c, lines, d, path.stem, other, t, move, value)
            truth.push(move)
    n = max(1, c["left"])
    print(f"== against teams rated {band}: they left a piece {c['left']} times at level material; the game's reply won material after {c['game won']} "
          f"({c['game won'] / n:.0%}); the replay's after {c['replay wins']} ({c['replay wins'] / n:.0%})")
    for kind, count in c.most_common():
        if kind.startswith("missed") or kind.startswith("no reply") or kind == "not in the table":
            print(f"   {kind}: {count}")
    print("\n".join(lines[:40]))

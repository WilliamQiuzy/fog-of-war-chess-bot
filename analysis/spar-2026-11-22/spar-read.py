"""Where sparring matches stand (spar.py): bot A's score, who was first a piece up and what it was worth, and
how often B's belief was replaced by the truth.  With several matches on the same seeds, also A's score on the
games all of them have played.
    python spar-read.py NAME [NAME ...]
One-off analysis script, not repository code.
"""
import json, math, sys
from pathlib import Path

ROOT = Path.home() / "fow-sprint/runs/arena-spar"
PV = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def balance(board, white):
    return sum(PV[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.isalpha())


def first_up(series):
    for t in range(len(series) - 4):
        if abs(series[t]) >= 3 and all(abs(x) >= 3 and (x > 0) == (series[t] > 0) for x in series[t:t + 4]):
            return series[t]
    return None


table = {}
for name in sys.argv[1:]:
    games = {}
    clear = moves = 0
    for path in sorted((ROOT / name).glob("pair*.json")):
        try:
            d = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        a_white = d["white"] == "A"
        points = 0.5 if d["result"] == "1/2-1/2" else float((d["result"] == "1-0") == a_white)
        first = first_up([balance(f["board"], a_white) for f in d["frames"]])
        who = "nobody" if first is None else "A" if first > 0 else "B"
        games[path.stem] = (points, who, len(d["frames"]) - 1, d["reason"])
        clear += d.get("clear", {}).get("clear", 0); moves += d.get("clear", {}).get("moves", 0)
    table[name] = games
    n = len(games)
    if not n:
        print(f"{name}: nothing yet"); continue
    score = sum(g[0] for g in games.values()) / n
    error = math.sqrt(sum((g[0] - score) ** 2 for g in games.values()) / n / n)
    line = f"{name}: A {score:.1%} +- {error:.1%} of {n} (+{sum(g[0] == 1 for g in games.values())} ={sum(g[0] == 0.5 for g in games.values())} -{sum(g[0] == 0 for g in games.values())})"
    for who in ("A", "B", "nobody"):
        sub = [g for g in games.values() if g[1] == who]
        line += f" | first a piece up {who}: {len(sub) / n:.0%}" + (f" (A scores {sum(g[0] for g in sub) / len(sub):.0%})" if sub else "")
    print(line + f" | B saw clearly on {clear / max(1, moves):.0%} of its moves | mean plies {sum(g[2] for g in games.values()) / n:.0f}")
if len(table) > 1:
    common = set.intersection(*[set(g) for g in table.values()])
    if common:
        base = sys.argv[1]
        print(f"on the {len(common)} games every match has played:")
        for name, games in table.items():
            score = sum(games[k][0] for k in common) / len(common)
            diff = [games[k][0] - table[base][k][0] for k in common]
            mean = sum(diff) / len(diff)
            error = math.sqrt(sum((x - mean) ** 2 for x in diff) / len(diff) / len(diff))
            print(f"   {name}: A {score:.1%}; against {base}: {mean:+.1%} +- {error:.1%}")

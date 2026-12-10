#!/usr/bin/env python3
"""The games of a local match that bot A led by a piece and did not win: how they ended.

    python lost-leads.py MATCH_DIR [...]

A "led" = was first a piece up (as first-piece.py).  For A's losses among those games: A's best
lead, A's balance when its king fell, and the split -- the king fell while A was still 3+ ahead,
at about level, or after the material had gone (3+ behind).  For the draws: the balance at the end.
One-off analysis script.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def read(folder: Path) -> None:
    led = Counter()
    lost_end, lost_peak, lost_plies, drawn_end = [], [], [], []
    split = Counter()
    for path in sorted(folder.glob("pair*.json")):
        try:
            game = json.loads(path.read_text())
        except ValueError:
            continue
        white = path.stem.endswith("-aw")
        sign = 1 if white else -1
        leads = [sign * sum(VALUE[c.lower()] * (1 if c.isupper() else -1) for c in f["board"] if c.lower() in VALUE) for f in game["frames"]]
        at = next((ply for ply in range(len(leads) - 2) if abs(leads[ply]) >= 3 and leads[ply] * leads[ply + 2] > 0 and abs(leads[ply + 2]) >= 3), None)
        if at is None or leads[at] < 0:
            continue
        result = game["result"]
        outcome = "draw" if result == "1/2-1/2" else "win" if (result == "1-0") == white else "loss"
        led[outcome] += 1
        if outcome == "loss":
            lost_end.append(leads[-1]); lost_peak.append(max(leads)); lost_plies.append((len(leads) - 1 - at) // 2)
            split["king fell 3+ ahead" if leads[-1] >= 3 else "king fell at about level" if leads[-1] >= -2 else "material gone first"] += 1
        elif outcome == "draw":
            drawn_end.append(leads[-1])
    total = sum(led.values())
    if not total:
        print(f"{folder.name}: no game led")
        return
    print(f"{folder.name}: A led in {total} games: won {led['win'] / total:.1%}, drew {led['draw'] / total:.1%}, lost {led['loss'] / total:.1%}")
    if lost_end:
        print(f"   the {len(lost_end)} lost: best lead a median {statistics.median(lost_peak):+.0f}, balance when the king fell {statistics.median(lost_end):+.0f}, "
              f"{statistics.median(lost_plies):.0f} own moves after the first lead; " + ", ".join(f"{k} {v} ({v / len(lost_end):.0%})" for k, v in split.most_common()))
    if drawn_end:
        print(f"   the {len(drawn_end)} drawn: balance at the end a median {statistics.median(drawn_end):+.0f}, still 3+ ahead in {sum(x >= 3 for x in drawn_end) / len(drawn_end):.0%}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())

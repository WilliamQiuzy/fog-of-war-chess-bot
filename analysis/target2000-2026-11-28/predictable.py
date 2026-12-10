#!/usr/bin/env python3
"""How predictable is each team's play to a generic model of fog-chess moves?

    PYTHONPATH=~/fow-sprint/repo python predictable.py [SINCE=2026-11-15] [MIN_RATING=1700] [ARCHIVE_GAMES=2500]

The model is our own opponent network (opp-a: P(move | full position), fitted to archived games
of teams rated 1500+ up to 11-20).  For every move from ply 8 on: the probability it gives the
move played among the legal ones.  Per team as the mover: mean surprise (nats; lower = easier to
predict), how often the played move is the model's first choice, both for all moves and for the
moves the other side does not see at all (its observation is the same before and after), by
phase.  Our version-10 ladder games (opponents rated MIN_RATING or more; "(opponent)" is the
other side of the same games) and a sample of archive games between teams rated MIN_RATING or
more.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np

from sprint.search import pywrap
from sprint.starter_rules import FowBoard

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-15"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 2500
FIRST = 8
OURS = "Preface v10 (ladder)"
PHASES = ((8, 29), (30, 59), (60, 999))
TEAMS = 16


def replay(white: str, black: str, ucis: list[str], net, tally) -> None:
    rows = pywrap.game_tokens(ucis)
    truth = FowBoard()
    for ply, uci in enumerate(ucis):
        if ply >= len(rows["counts"]) or truth.king(True) is None or truth.king(False) is None:
            break
        if ply >= FIRST:
            count = int(rows["counts"][ply])
            played = int(rows["played"][ply])
            if count > 1 and 0 <= played < count:
                classes = [int(c) for c in rows["legal"][ply][:count]]
                scores = np.asarray(pywrap.opp_scores(truth.fen(), net, classes), dtype=np.float64)
                scores -= scores.max()
                logp = scores[played] - math.log(np.exp(scores).sum())
                first = int(scores.argmax()) == played
                s = tally[white if truth.turn else black]
                for key in ("all",) + (("unseen",) if rows["quiet"][ply] else ()):
                    for low, high in ((FIRST, 999),) + PHASES:
                        if low <= ply <= high:
                            cell = s[(key, low)]
                            cell[0] += 1
                            cell[1] -= logp
                            cell[2] += first
                            cell[3] += math.log(count)
        truth.push(chess.Move.from_uci(uci))


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    net = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    tally = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0, 0.0]))
    games = []
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] >= SINCE and rating.get(g["white"], 0) >= FLOOR and rating.get(g["black"], 0) >= FLOOR:
                    games.append((g["white"], g["black"], g["moves"]))
    random.Random(1).shuffle(games)
    games = games[:SAMPLE]
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(g["black"] if white else g["white"], 0) < FLOOR:
            continue
        games.append(((OURS if white else "(opponent)"), ("(opponent)" if white else OURS), [f["move"] for f in g["frames"][1:]]))
    for white, black, moves in games:
        replay(white, black, moves, net, tally)
    rating[OURS] = 3000.0
    rating["(opponent)"] = 2999.0
    teams = sorted((t for t in tally if tally[t][("all", FIRST)][0] >= 4000), key=lambda t: -rating.get(t, 0))[:TEAMS + 2]
    print(f"{len(games)} games; opp-a's surprise at the move played, nats (first choice %), from ply {FIRST}; 'unseen': the other side's view did not change")
    head = " | ".join(f"ply {low}-{high if high < 999 else '':<3}".ljust(15) for low, high in ((FIRST, 999),) + PHASES)
    print(f"{'team':20s} | all moves: {head} || unseen moves: {head} | share unseen | uniform (nats)")
    for team in teams:
        s = tally[team]
        cells = []
        for key in ("all", "unseen"):
            cells.append(" | ".join(f"{s[(key, low)][1] / max(s[(key, low)][0], 1):5.3f} ({s[(key, low)][2] / max(s[(key, low)][0], 1):4.0%})  " for low, _ in ((FIRST, 999),) + PHASES))
        total = s[("all", FIRST)]
        print(f"{team[:20]:20s} |            {cells[0]} ||               {cells[1]} |   {s[('unseen', FIRST)][0] / max(total[0], 1):5.1%}     |  {total[3] / max(total[0], 1):5.3f}")


if __name__ == "__main__":
    main()

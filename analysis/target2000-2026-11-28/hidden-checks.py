#!/usr/bin/env python3
"""Checks the other side cannot see, by team: how often a team gives one, how often it wins the king with it at once, and how often it loses its own king to one.

    PYTHONPATH=~/fow-sprint/repo python hidden-checks.py [SINCE=2026-11-10] [MIN_RATING=1700]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules, plus our
version-10 ladder games.  After a move, the mover "gives check" if one of its pieces attacks the
other king; the check is hidden if the other side sees none of the attacking pieces' squares.  It
"wins at once" if the mover's next move takes the king.  Per team as giver: hidden and seen checks
per 100 of its moves and the share of each that wins at once; as receiver: hidden checks against
it per 100 of the opponent's moves and the share that cost it the king at once.
One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-10"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    give = defaultdict(lambda: defaultdict(float))
    games = 0
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz")), reverse=True):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] < SINCE or rating.get(g["white"], 0) < FLOOR or rating.get(g["black"], 0) < FLOOR:
                    continue
                moves = [chess.Move.from_uci(u) for u in g["moves"]]
                truth = FowBoard()
                games += 1
                for t, move in enumerate(moves):
                    mover_white = truth.turn
                    mover, other = (g["white"], g["black"]) if mover_white else (g["black"], g["white"])
                    truth.push(move)
                    give[mover]["moves"] += 1
                    king = truth.king(not mover_white)
                    if king is None:
                        continue
                    attackers = truth.attackers(mover_white, king)
                    if not attackers:
                        continue
                    view = observation(truth, not mover_white)
                    seen = view if isinstance(view, str) else view.get("board", "")
                    hidden = all(seen[sq] == "?" for sq in attackers)
                    # The referee stops the game when a king can be taken: the check wins at once if the reply is the last move.
                    wins = t + 2 == len(moves) and "capturable" in g.get("reason", "") and g["result"] == ("1-0" if mover_white else "0-1")
                    kind = "hidden" if hidden else "seen"
                    give[mover][kind] += 1
                    give[mover][kind + "_win"] += wins
                    give[other]["faced_" + kind] += 1
                    give[other]["faced_" + kind + "_lost"] += wins
                if games >= LIMIT:
                    break
        if games >= LIMIT:
            break
    # Our version-10 ladder games (true boards and views are in the replays), against opponents rated FLOOR or more.
    latest = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    for path in glob.glob(str(ROOT / "data/ladder/games/*.json")):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(g["black"] if white else g["white"], 0) < FLOOR:
            continue
        frames = g["frames"]
        for t in range(1, len(frames)):
            mover_white = t % 2 == 1
            ours = mover_white == white
            name, other = ("Preface v10 (ladder)", "their opponents") if ours else ("their opponents", "Preface v10 (ladder)")
            give["Preface v10 (ladder)" if ours else "(opponents of Preface)"]["moves"] += 1
            board = chess.Board(None)
            for square, symbol in enumerate(frames[t]["board"]):
                if symbol not in "-?":
                    board.set_piece_at(square, chess.Piece.from_symbol(symbol))
            king = board.king(not mover_white)
            if king is None:
                continue
            attackers = board.attackers(mover_white, king)
            if not attackers:
                continue
            seen = frames[t]["black" if mover_white else "white"]
            hidden = all(seen[sq] == "?" for sq in attackers)
            wins = t + 2 == len(frames) and "capturable" in g.get("reason", "") and g["result"] == ("1-0" if mover_white else "0-1")
            kind = "hidden" if hidden else "seen"
            giver = "Preface v10 (ladder)" if ours else "(opponents of Preface)"
            taker = "(opponents of Preface)" if ours else "Preface v10 (ladder)"
            give[giver][kind] += 1
            give[giver][kind + "_win"] += wins
            give[taker]["faced_" + kind] += 1
            give[taker]["faced_" + kind + "_lost"] += wins
    rating["Preface v10 (ladder)"] = 3000.0
    print(f"{games} games since {SINCE} between {FLOOR:.0f}+ teams")
    print("team                    moves   hidden checks per 100, win at once   seen checks per 100, win at once   | hidden checks faced per 100 of its moves, king lost at once")
    order = sorted((t for t in give if give[t]["moves"] >= 20000), key=lambda t: -rating.get(t, 0))
    for team in order:
        s = give[team]
        n = s["moves"]
        print(f"{team[:22]:22s} {int(n):7d}      {100 * s['hidden'] / n:5.2f}   {s['hidden_win'] / max(s['hidden'], 1):5.1%}                 "
              f"{100 * s['seen'] / n:5.2f}   {s['seen_win'] / max(s['seen'], 1):5.1%}               |   {100 * s['faced_hidden'] / n:5.2f}   {s['faced_hidden_lost'] / max(s['faced_hidden'], 1):5.1%}")


if __name__ == "__main__":
    main()

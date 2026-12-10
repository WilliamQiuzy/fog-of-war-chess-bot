#!/usr/bin/env python3
"""Captures the mover cannot check: what declining the good ones costs against what stepping on the mines costs.

    PYTHONPATH=~/fow-sprint/repo python ruler_ledger.py LEADERBOARD DATA_DIR [US=Preface]

A blind capture: a man other than the king takes a cheaper man and the mover sees no cover of the square
(ruler_mines.py).  Two ways to lose by it, both read from the truth labels of every legal move:

  declined   a blind capture was the best move and every move to another square was 0.10 or more worse
             ("must-take"), and the team did not take that man (with any of its men)
  stepped    it played a blind capture that was a mine (covered by a man it did not see, the reply wins a pawn or
             more at once, 0.10 or more under the best move)

For each: how often a 1000 moves, the regret of the move played, how much of it the opponent's next move gave back
(ruler_chain.py's reading: the other side's regret right after, up to this one's), and what is left as cost a
move.  Groups: some teams, the rating bands, our versions.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import STEPS, UNKNOWN, WORTH  # noqa: E402
from ruler_mines import ERROR, GOOD, PAWN, position  # noqa: E402

TEAMS = ("Greek Gift", "Farsight", "Knight Vision", "duck", "Foggy Fischer")
FIELDS = ("moves", "must", "taken", "declined_regret", "declined_back", "stepped", "stepped_regret", "stepped_back", "took_blind")


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    us = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    size = max(index.values()) + 2
    name, rating = np.full(size, "", dtype=object), np.zeros(size)
    for player in players:
        if player["id"] in index:
            name[index[player["id"]]] = player["name"]
            rating[index[player["id"]]] = float(player["rating"]) if player.get("rating") is not None else 0.0

    def groups_of(team: int, version: int) -> list[str]:
        if name[team] == us:
            return [f"{us} v{version}"]
        level = rating[team]
        out = ["2000+" if level >= 2000 else "1900-1999" if level >= 1900 else "1800-1899" if level >= 1800 else "under 1800"]
        return out + ([name[team]] if name[team] in TEAMS else [])

    acc = defaultdict(lambda: np.zeros(len(FIELDS)))
    worth = np.asarray([WORTH.get(code, 0) for code in range(13)])
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            hang = data["legal_hang"].astype(np.int64) * 4
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            board, latest, danger = data["board"], data["obs"][:, -1, :], data["danger"]
            frm, to = flat // 64, flat % 64
            man, target = board[owner, frm], board[owner, to]
            loss = (best[owner] - truth) / STEPS
            played = flat == (data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64))[owner]
            played_to = data["move_to"].astype(np.int64)
            judged = np.zeros(n, dtype=bool)
            judged[owner[played & known]] = True
            judged &= best >= 0
            regret = np.zeros(n)
            regret[owner[played & known]] = loss[played & known]
            regret[~judged] = 0.0
            game, ply = data["game"], data["ply"].astype(np.int64)
            back = np.zeros(n)                                       # what the next move gives back of this one's regret
            follows = (game[1:] == game[:-1]) & (ply[1:] == ply[:-1] + 1) & judged[1:]
            back[:-1][follows] = np.minimum(regret[:-1], regret[1:])[follows]
            cheaper = known & (target >= 7) & (worth[np.clip(target - 6, 0, 12)] < worth[man]) & (man != 6)
            candidate = cheaper & judged[owner] & ((loss <= GOOD) | (danger[owner, to] & (loss >= ERROR) & (hang >= PAWN)))
            team, version = data["team"], data["version"]
            row = np.zeros((n, len(FIELDS)))
            row[judged, 0] = 1
            for i in np.unique(owner[candidate]):
                place, seen = None, latest[i]
                segment = np.arange(pointer[i], pointer[i + 1])
                must = took = stepped = took_blind = False
                for e in segment[candidate[segment]]:
                    unseen = False
                    if danger[i, to[e]]:
                        place = place or position(board[i])
                        unseen = not any(8 <= seen[sq] <= 13 for sq in place.attackers(chess.BLACK, int(to[e])))
                        if not unseen:
                            continue                                 # a cover in view: not a blind capture
                    took_blind |= bool(played[e])
                    if loss[e] <= GOOD:
                        others = segment[known[segment] & (to[segment] != to[e])]
                        if not len(others) or (truth[e] - truth[others].max()) / STEPS >= ERROR:
                            must, took = True, took or played_to[i] == to[e]   # the man taken by any of the team's men
                    elif unseen and played[e]:
                        stepped = True
                declined = must and not took
                row[i, 1:] = (must, took, regret[i] * declined, back[i] * declined, stepped, regret[i] * stepped, back[i] * stepped, took_blind)
            for i in np.flatnonzero(judged):
                for group in groups_of(int(team[i]), int(version[i])):
                    acc[group] += row[i]
    order = [g for g in (*TEAMS, "2000+", "1900-1999", "1800-1899", "under 1800", *sorted(g for g in acc if g.startswith(us))) if acc[g][0] >= 500]
    print(f"{folder.name}: captures the mover cannot check")
    print(f"  {'group':14s} | must-take a 1000 moves, taken | declined: a 1000, regret each, given back, cost a move | mines stepped on: a 1000, regret each, given back, cost a move | the two costs together")
    for group in order:
        f = dict(zip(FIELDS, acc[group]))
        m, declined = f["moves"], f["must"] - f["taken"]
        cost_d, cost_s = 100 * (f["declined_regret"] - f["declined_back"]) / m, 100 * (f["stepped_regret"] - f["stepped_back"]) / m
        print(f"  {group:14s} | {1000 * f['must'] / m:5.1f}  {f['taken'] / max(f['must'], 1):4.0%} ({int(f['taken'])} of {int(f['must'])})"
              f" | {1000 * declined / m:5.1f}  {100 * f['declined_regret'] / max(declined, 1):5.1f}%  {f['declined_back'] / max(f['declined_regret'], 1e-9):4.0%}  {cost_d:5.3f}%"
              f" | {1000 * f['stepped'] / m:5.1f}  {100 * f['stepped_regret'] / max(f['stepped'], 1):5.1f}%  {f['stepped_back'] / max(f['stepped_regret'], 1e-9):4.0%}  {cost_s:5.3f}%"
              f" | {cost_d + cost_s:5.3f}%")


if __name__ == "__main__":
    main()

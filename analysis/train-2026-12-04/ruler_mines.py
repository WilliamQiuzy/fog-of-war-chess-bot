#!/usr/bin/env python3
"""Walk-ins as mines: how many are open to a team's moves, how many it steps on, and what it does with captures it cannot check.

    PYTHONPATH=~/fow-sprint/repo python ruler_mines.py LEADERBOARD DATA_DIR [MIN_MOVES=3000] [US=Preface]

A team that walks into unseen fire half as often as the rest (ruler_kinds.py) either stands where fewer such
moves are open or picks them less when they are.  From the truth labels of EVERY legal move:

  mine           a legal move of a man other than the king to a square an enemy man attacks, none of the
                 attackers in the mover's view, after which the reply can win a pawn or more by a capture at
                 once, and whose value is 0.10 or more under the best legal move's
  blind capture  a legal capture of a man cheaper than the capturing one where the mover sees no man covering
                 the square (it cannot tell whether one does)

Per team: mines open a position (captures / quiet moves), the share of them it plays, what a mover picking at
random among its legal moves would step on, and for blind captures the share it plays when the capture is good
(within 0.03 of the best move) and when it is a mine.  The same from the other side: what is open to the
opponents in positions against the team, and what they do.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import PIECE, STEPS, UNKNOWN, WORTH  # noqa: E402

ERROR, GOOD, PAWN = 0.10, 0.03, 100
FIELDS = ("positions", "legal", "mine_cap", "mine_quiet", "step_cap", "step_quiet", "chance", "has_cap", "has_quiet", "heavy_open", "heavy_step",
          "blind_good", "blind_good_played", "blind_mine", "blind_mine_played", "blind_other", "blind_other_played", "size_step")


def position(board: np.ndarray) -> chess.Board:
    out = chess.Board(None)
    for sq, code in enumerate(board):
        if 1 <= code <= 6:
            out.set_piece_at(sq, chess.Piece(PIECE[int(code)], chess.WHITE))
        elif 7 <= code <= 12:
            out.set_piece_at(sq, chess.Piece(PIECE[int(code) - 6], chess.BLACK))
    return out


def collect(folder: Path, mine_team: int) -> tuple[dict, dict]:
    made, faced = defaultdict(lambda: np.zeros(len(FIELDS))), defaultdict(lambda: np.zeros(len(FIELDS)))
    at = {name: k for k, name in enumerate(FIELDS)}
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
            worth = np.asarray([WORTH.get(code, 0) for code in range(13)])
            capture = target >= 7
            cheaper = capture & (worth[np.clip(target - 6, 0, 12)] < worth[man]) & (man != 6)
            maybe = known & (man != 6) & danger[owner, to] & ((loss >= ERROR) & (hang >= PAWN) | cheaper)   # entries that need the attackers looked up
            judged = np.zeros(n, dtype=bool)
            judged[owner[played & known]] = True
            judged &= best >= 0
            team, opp, version, opp_version = data["team"], data["opp"], data["version"], data["opp_version"]
            unseen = np.zeros(len(flat), dtype=bool)        # the square is attacked and the mover sees none of the attackers
            for i in np.unique(owner[maybe]):
                if not judged[i]:
                    continue
                place, seen = position(board[i]), latest[i]
                for e in np.flatnonzero(maybe[pointer[i]:pointer[i + 1]]) + pointer[i]:
                    unseen[e] = not any(8 <= seen[sq] <= 13 for sq in place.attackers(chess.BLACK, int(to[e])))
            mine = known & (man != 6) & danger[owner, to] & (loss >= ERROR) & (hang >= PAWN) & unseen
            blind = known & cheaper & (unseen | ~danger[owner, to])
            columns = {
                "legal": known, "mine_cap": mine & capture, "mine_quiet": mine & ~capture, "step_cap": mine & capture & played, "step_quiet": mine & ~capture & played,
                "heavy_open": mine & (worth[man] >= 5), "heavy_step": mine & (worth[man] >= 5) & played,
                "blind_good": blind & (loss <= GOOD), "blind_good_played": blind & (loss <= GOOD) & played, "blind_mine": blind & mine, "blind_mine_played": blind & mine & played,
                "blind_other": blind & ~mine & (loss > GOOD), "blind_other_played": blind & ~mine & (loss > GOOD) & played,
            }
            per = {name: np.bincount(owner[mask], minlength=n).astype(float) for name, mask in columns.items()}
            per["size_step"] = np.bincount(owner[mine & played], weights=loss[mine & played], minlength=n)
            per["positions"] = np.ones(n)
            per["chance"] = (per["mine_cap"] + per["mine_quiet"]) / np.maximum(per["legal"], 1)
            per["has_cap"], per["has_quiet"] = (per["mine_cap"] > 0).astype(float), (per["mine_quiet"] > 0).astype(float)
            table = np.stack([per[name] for name in FIELDS], axis=1)
            for i in np.flatnonzero(judged):
                made[(int(team[i]), int(version[i]) if int(team[i]) == mine_team else -1)] += table[i]
                faced[(int(opp[i]), int(opp_version[i]) if int(opp[i]) == mine_team else -1)] += table[i]
    return {key: dict(zip(FIELDS, value)) for key, value in made.items()}, {key: dict(zip(FIELDS, value)) for key, value in faced.items()}


def row(f: dict[str, float]) -> str:
    n = max(f["positions"], 1)
    mines, steps = f["mine_cap"] + f["mine_quiet"], f["step_cap"] + f["step_quiet"]
    return (f"{int(n):6d} | {mines / n:5.2f} ({f['mine_cap'] / n:4.2f} + {f['mine_quiet'] / n:4.2f}) | {1000 * steps / n:5.1f} ({1000 * f['step_cap'] / n:4.1f} + {1000 * f['step_quiet'] / n:4.1f})"
            f" | {1000 * f['chance'] / n:5.1f} | {steps / max(f['chance'], 1e-9):4.2f} | {100 * f['step_cap'] / max(f['mine_cap'], 1):4.1f}% {100 * f['step_quiet'] / max(f['mine_quiet'], 1):4.1f}%"
            f" | {1000 * f['heavy_step'] / n:4.1f} of {f['heavy_open'] / n:4.2f} | {f['blind_good'] / n:4.2f} {100 * f['blind_good_played'] / max(f['blind_good'], 1):4.0f}%"
            f" | {f['blind_mine'] / n:5.3f} {100 * f['blind_mine_played'] / max(f['blind_mine'], 1):4.1f}% | {f['blind_other'] / n:4.2f} {100 * f['blind_other_played'] / max(f['blind_other'], 1):4.1f}%")


HEAD = ("moves | mines open a position (captures + quiet) | stepped on a 1000 moves (cap + quiet) | a random mover | ratio | share played: cap  quiet"
        " | rook/queen: stepped a 1000, open | blind captures: good open, played | mines open, played | other bad open, played")


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    name = {index[p["id"]]: p["name"] for p in players if p["id"] in index}
    rating = {index[p["id"]]: float(p["rating"]) for p in players if p["id"] in index and p.get("rating") is not None}
    mine_team = next((i for i, n in name.items() if n == us), -1)
    made, faced = collect(folder, mine_team)
    for title, table in (("its own moves", made), ("the opponents' moves in positions against it", faced)):
        print(f"\n=== {folder.name}, by team, {title}\n  {'team':22s} rating | {HEAD}")
        figures = []
        for key in sorted(table, key=lambda k: -rating.get(k[0], 0.0)):
            f = table[key]
            if f["positions"] < floor or key[0] not in name:
                continue
            label = name[key[0]] + (f" v{key[1]}" if key[1] >= 0 else "")
            print(f"  {label[:22]:22s} {rating.get(key[0], float('nan')):6.0f} | {row(f)}")
            n = f["positions"]
            figures.append((rating.get(key[0], np.nan), (f["mine_cap"] + f["mine_quiet"]) / n, (f["step_cap"] + f["step_quiet"]) / n, (f["step_cap"] + f["step_quiet"]) / max(f["chance"], 1e-9),
                            f["blind_good_played"] / max(f["blind_good"], 1), f["blind_mine_played"] / max(f["blind_mine"], 1), f["blind_good"] / n, f["blind_mine"] / n))
        if len(figures) > 5:
            cols = [np.asarray(c) for c in zip(*figures)]
            ok = ~np.isnan(cols[0])
            labels = ("mines open", "stepped on", "ratio to a random mover", "good blind captures played", "blind mines played", "good blind captures open", "blind mines open")
            print("  rating against: " + "; ".join(f"{label} {np.corrcoef(cols[0][ok], cols[k + 1][ok])[0, 1]:+.2f}" for k, label in enumerate(labels)))


if __name__ == "__main__":
    main()

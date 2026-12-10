#!/usr/bin/env python3
"""Why is an error in sight taken or left?  Every such error with the reply's own position read beside it.

    PYTHONPATH=~/fow-sprint/repo python ruler_forgiven.py LEADERBOARD DATA_DIR OUT_NPZ [US=Preface]

ruler_kind.py's error in sight: fresh regret 0.10+ after which the reply can win a pawn or more by a capture at
once, or take the king.  ruler_matrix.py shows that every band of repliers leaves about a quarter of such errors
— and over 40% of those made by three of the 2000+ teams.  For each error this reads, in the REPLY's position:

  the capture     the reply's best capture by the truth labels, when it is within NEAR of its best move
                  (else the truth's best reply is quiet: "no capture")
  the exchange    taker cheaper than, equal to, or dearer than the man taken
  the guard       whether another of the mover's men covers the man taken, and whether the replier sees one
  how it arose    the man taken is the one just moved (walk-in), or stood attacked before the move
                  (left: attackers seen or not by the mover), or was not attacked before (opened)
  what was done   the reply played that capture / another move as good (within NEAR) / a worse capture /
                  a worse quiet move

and writes one row an error to OUT_NPZ, then prints for a few groups of movers how their errors spread over
these cells and how much of each cell the replies give back.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import ERROR, PAWN, STEPS, UNKNOWN, WORTH, attackers  # noqa: E402

NEAR = 0.03
BANDS = (("2000+", 2000, 9999), ("1900-1999", 1900, 2000), ("1800-1899", 1800, 1900), ("under 1800", 1, 1800))
TEAMS = ("Greek Gift", "Knight Vision", "duck", "Farsight", "Foggy Fischer")
AROSE = ("king", "walk-in, taker unseen", "walk-in, taker seen", "left, taker unseen", "left, taker seen", "opened", "no capture")
EXCHANGE = ("taker cheaper", "taker equal", "taker dearer", "no capture")
DONE = ("that capture", "another as good", "a worse capture", "a worse quiet move", "no reply on record")


def collect(folder: Path) -> dict[str, np.ndarray]:
    rows = defaultdict(list)
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            played_index = data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64)
            hit = flat == played_index[owner]
            played, hang = np.full(n, UNKNOWN, dtype=np.int64), np.zeros(n, dtype=np.int64)
            played[owner[hit]] = truth[hit]
            hang[owner[hit]] = data["legal_hang"].astype(np.int64)[hit] * 4
            good = (best >= 0) & (played != UNKNOWN)
            regret = np.where(good, (best - played) / STEPS, 0.0)
            game, ply = data["game"], data["ply"].astype(np.int64)
            follows = np.zeros(n, dtype=bool)
            follows[1:] = (game[1:] == game[:-1]) & (ply[1:] == ply[:-1] + 1)
            before = np.zeros(n)
            before[follows] = regret[:-1][follows[1:]]
            fresh = regret - np.minimum(regret, before)
            board, latest, loses, to = data["board"], data["obs"][:, -1, :], data["move_loses"], data["move_to"].astype(np.int64)
            sight = good & (fresh >= ERROR) & ((hang >= PAWN) | loses)
            for i in np.flatnonzero(sight):
                j = i + 1
                replied = j < n and follows[j] and good[j]
                arose, exchange, done, guarded, guard_seen, taker, victim, gap = 6, 3, 4, False, False, 0, 0, np.nan
                if loses[i]:
                    arose = 0
                if replied:
                    segment = slice(pointer[j], pointer[j + 1])
                    moves, values, judged = flat[segment], truth[segment], known[segment]
                    captures = judged & (board[j][moves % 64] >= 7)
                    done = 1 if regret[j] < NEAR else (2 if board[j][to[j]] >= 7 else 3)
                    if captures.any():
                        pick = np.flatnonzero(captures)[np.argmax(values[captures])]
                        gap = (best[j] - values[pick]) / STEPS
                    if captures.any() and gap <= NEAR:
                        frm, square = int(moves[pick] // 64), int(moves[pick] % 64)
                        taker, victim = WORTH.get(int(board[j][frm]), 0), WORTH.get(int(board[j][square]) - 6, 0)
                        if board[j][frm] == 6:
                            taker = 10                                     # a king that takes risks more than any man
                        exchange = 0 if taker < victim else (1 if taker == victim else 2)
                        guards = attackers(board[j], square)
                        guarded = bool(guards)
                        guard_seen = any(8 <= latest[j][sq] <= 13 for sq in guards)
                        if moves[pick] == played_index[j]:
                            done = 0
                        if not loses[i]:
                            mine = square ^ 56                             # the same square in the mover's frame
                            if mine == to[i]:
                                takers = attackers(board[i], mine)
                                arose = 2 if any(8 <= latest[i][sq] <= 13 for sq in takers) else 1
                            else:
                                takers = attackers(board[i], mine)
                                arose = 5 if not takers else (4 if any(8 <= latest[i][sq] <= 13 for sq in takers) else 3)
                for key, value in (("team", data["team"][i]), ("opp", data["opp"][i]), ("version", data["version"][i]), ("game", game[i]), ("ply", ply[i]),
                                   ("fresh", fresh[i]), ("hang", hang[i]), ("back", min(regret[j], fresh[i]) if replied else 0.0), ("arose", arose),
                                   ("exchange", exchange), ("done", done), ("guarded", guarded), ("guard_seen", guard_seen), ("taker", taker),
                                   ("victim", victim), ("gap", gap), ("moved", WORTH.get(int(board[i][data["move_from"][i]]), 0)),
                                   ("capture", board[i][to[i]] >= 7)):
                    rows[key].append(value)
            for key, value in (("moves_team", data["team"][good]), ("moves_opp", data["opp"][good]), ("moves_version", data["version"][good])):
                rows[key].append(value)
    out = {key: np.asarray(values) for key, values in rows.items() if not key.startswith("moves_")}
    out.update({key: np.concatenate(rows[key]) for key in ("moves_team", "moves_opp", "moves_version")})
    return out


def table(title: str, labels: tuple[str, ...], code: np.ndarray, t: dict[str, np.ndarray], groups: list[tuple[str, np.ndarray, int]]) -> None:
    print(f"\n=== {title}: errors a 1000 moves, (share given back)")
    print(f"  {'':24s} | " + " | ".join(f"{label[:15]:>15s}" for label, _, _ in groups))
    for value, label in enumerate(labels):
        cells = []
        for _, mask, moves in groups:
            pick = mask & (code == value)
            cells.append(f"{1000 * pick.sum() / max(moves, 1):5.1f}  ({t['back'][pick].sum() / t['fresh'][pick].sum():4.0%})  " if pick.sum() >= 12 else f"{1000 * pick.sum() / max(moves, 1):5.1f}    -     ")
        print(f"  {label:24s} | " + " | ".join(cells))
    print(f"  {'all':24s} | " + " | ".join(f"{1000 * mask.sum() / max(moves, 1):5.1f}  ({t['back'][mask].sum() / max(t['fresh'][mask].sum(), 1e-9):4.0%})  " for _, mask, moves in groups))


def main() -> None:
    leaderboard, folder, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    size = max(index.values()) + 1
    name, rating = np.full(size, "", dtype=object), np.zeros(size)
    for player in players:
        if player["id"] in index:
            name[index[player["id"]]] = player["name"]
            rating[index[player["id"]]] = float(player["rating"]) if player.get("rating") is not None else 0.0
    t = collect(folder)
    np.savez_compressed(out_path, **t)
    who, moved_by = name[t["team"]], name[t["moves_team"]]
    level, moves_level = rating[t["team"]], rating[t["moves_team"]]
    groups = [(team, who == team, int((moved_by == team).sum())) for team in TEAMS if (moved_by == team).sum() >= 3000]
    groups += [(label, (level >= low) & (level < high) & (who != us), int(((moves_level >= low) & (moves_level < high) & (moved_by != us)).sum())) for label, low, high in BANDS
               if ((moves_level >= low) & (moves_level < high) & (moved_by != us)).sum() >= 3000]
    for version in np.unique(t["moves_version"][moved_by == us]):
        moves = int(((moved_by == us) & (t["moves_version"] == version)).sum())
        if moves >= 500:
            groups.append((f"{us} v{int(version)}", (who == us) & (t["version"] == version), moves))
    print(f"{len(t['fresh'])} errors in sight in {folder.name}; given back {t['back'].sum() / t['fresh'].sum():.0%}; with a reply on record {np.mean(t['done'] != 4):.0%}")
    table("how the error arose", AROSE, t["arose"], t, groups)
    table("the exchange open to the reply (taker against the man taken)", EXCHANGE, t["exchange"], t, groups)
    guard = np.where(t["exchange"] == 3, 3, np.where(~t["guarded"], 0, np.where(t["guard_seen"], 2, 1)))
    table("the man to take: is it covered, and does the replier see a cover", ("not covered", "covered, none seen", "covered, one seen", "no capture"), guard, t, groups)
    table("what the reply did", DONE, t["done"], t, groups)
    table("the man the truth's capture takes", ("-", "pawn", "", "knight or bishop", "", "rook", "", "", "", "queen"), t["victim"], t, groups)
    print("\n=== every mover together: share given back by exchange and cover (errors)")
    for e, e_label in enumerate(EXCHANGE[:3]):
        cells = []
        for g, g_label in enumerate(("not covered", "covered, none seen", "covered, one seen")):
            pick = (t["exchange"] == e) & (guard == g)
            cells.append(f"{g_label}: {t['back'][pick].sum() / max(t['fresh'][pick].sum(), 1e-9):4.0%} ({int(pick.sum())})")
        print(f"  {e_label:14s} " + "   ".join(cells))


if __name__ == "__main__":
    main()

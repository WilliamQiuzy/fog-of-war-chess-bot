#!/usr/bin/env python3
"""The truth labels as a ruler of the field: what does each team's own move lose on the true board, and where?

    PYTHONPATH=~/fow-sprint/repo python ruler.py DATA_DIR LEADERBOARD [MIN_POSITIONS=3000] [US=Preface]

DATA_DIR holds build_truth.py's shards (every legal move of every position judged by Stockfish on the TRUE
board, the mover's win probability after it).  For the move actually played: its regret (the best legal move's
value minus its own), whether that is large (0.15 or more), whether it leaves the king to be taken; for the
position: what a move drawn at random would lose (how much there is to get wrong).  Printed: one line a team
(and a version of ours), then our moves against the rating bands' by material, ply, check and how many enemy
men the mover does not see, and what share of a team's regret comes from which size of error.

It measures truth, not fog play: a move that is right for what the mover could know may still lose here, and
the field is measured on the same terms.  Ratings are today's.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LARGE = 0.15
STEPS, UNKNOWN = 250, 255
VALUE = np.zeros(13)
VALUE[[1, 2, 3, 4, 5]] = (1, 3, 3, 5, 9)
VALUE[[7, 8, 9, 10, 11]] = (-1, -3, -3, -5, -9)


def read(folder: Path) -> dict[str, np.ndarray]:
    """One row a position with a judged played move: team, version, opponent, ply and the rest."""
    keep = defaultdict(list)
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            n = len(pointer) - 1
            counts = np.diff(pointer)
            ok = counts > 0
            owner = np.repeat(np.arange(n), counts)
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            total, judged = np.zeros(n), np.zeros(n)
            np.add.at(total, owner[known], truth[known])
            np.add.at(judged, owner[known], 1)
            played_index = data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64)
            hit = flat == played_index[owner]
            played = np.full(n, UNKNOWN, dtype=np.int64)
            played[owner[hit]] = truth[hit]
            board, latest = data["board"], data["obs"][:, -1, :]
            hang = np.zeros(n, dtype=np.int64)          # what the reply can win by captures after the played move, centipawns
            hang[owner[hit]] = data["legal_hang"].astype(np.int64)[hit] * 4
            use = ok & (best >= 0) & (played != UNKNOWN)
            keep["regret"].append(((best - played) / STEPS)[use])
            keep["random"].append(((best - total / np.maximum(judged, 1)) / STEPS)[use])
            keep["material"].append(VALUE[board].sum(axis=1)[use])
            keep["hang"].append(hang[use])
            keep["enemy"].append((board >= 7).sum(axis=1)[use])
            trap = np.zeros(n)                          # share of the mover's legal moves after which the reply wins a pawn or more at once
            np.add.at(trap, owner, data["legal_hang"].astype(np.int64) * 4 >= 100)
            keep["trap"].append((trap / np.maximum(counts, 1))[use])
            keep["attacked"].append(data["danger"].sum(axis=1)[use])   # squares the enemy's men attack now
            keep["own_attacked"].append((data["danger"] & (board >= 1) & (board <= 6)).sum(axis=1)[use])   # own men standing on them
            keep["hidden"].append(((board >= 7).sum(axis=1) - ((latest >= 8) & (latest <= 13)).sum(axis=1))[use])
            for key in ("team", "opp", "version", "ply", "in_check", "move_loses", "used", "result", "game"):
                keep[key].append(data[key][use])
    return {key: np.concatenate(parts) for key, parts in keep.items()}


def line(mask: np.ndarray, rows: dict[str, np.ndarray]) -> str:
    n = int(mask.sum())
    if n == 0:
        return "       -"
    regret, random = rows["regret"][mask], rows["random"][mask]
    return (f"{n:8d} | {100 * regret.mean():5.2f}% | {1000 * (regret >= LARGE).mean():6.1f} | {1000 * rows['move_loses'][mask].mean():5.1f}"
            f" | {100 * random.mean():5.1f}% | {100 * (1 - regret.sum() / max(random.sum(), 1e-9)):5.1f}%")


HEAD = "positions | regret a move | large /1000 | king left /1000 | a random move loses | of that avoided"


def main() -> None:
    folder, leaderboard = Path(sys.argv[1]), Path(sys.argv[2])
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    name = {index[p["id"]]: p["name"] for p in players if p["id"] in index}
    rating = {index[p["id"]]: float(p["rating"]) for p in players if p["id"] in index and p.get("rating") is not None}
    rows = read(folder)
    n = len(rows["regret"])
    selection = json.loads((folder / "selection.json").read_text()) if (folder / "selection.json").exists() else {}
    print(f"{n} judged moves of {len(np.unique(rows['game']))} games in {folder.name} (depth {selection.get('depth', '?')},"
          f" {selection.get('since') or 'start'} .. {selection.get('until', '?')}, both teams {selection.get('min_rating', '?')}+)")
    mine = next((i for i, team in name.items() if team == us), -1)
    team_rating = np.asarray([rating.get(int(t), np.nan) for t in rows["team"]])
    opp_rating = np.asarray([rating.get(int(t), np.nan) for t in rows["opp"]])

    print(f"\n=== by team (those with {floor}+ judged moves), today's rating first\n  {'team':24s} rating | {HEAD} | median s a move | score")
    teams = sorted({int(t) for t in np.unique(rows["team"])}, key=lambda t: -rating.get(t, 0.0))
    table = []
    for team in teams:
        mask = rows["team"] == team
        if mask.sum() < floor:
            continue
        score = (rows["result"][mask] / 2.0).mean()
        table.append((rating.get(team, np.nan), 100 * rows["regret"][mask].mean(), 1000 * (rows["regret"][mask] >= LARGE).mean()))
        print(f"  {name.get(team, str(team))[:24]:24s} {rating.get(team, float('nan')):6.0f} | {line(mask, rows)} | {np.median(rows['used'][mask]):5.2f} | {score:.0%}")
    if len(table) > 3:
        r, g, l = (np.asarray(col) for col in zip(*table))
        good = ~np.isnan(r)
        print(f"  across these teams: rating against regret {np.corrcoef(r[good], g[good])[0, 1]:+.2f}, against large errors {np.corrcoef(r[good], l[good])[0, 1]:+.2f};"
              f" a line through them: {np.polyfit(g[good], r[good], 1)[0]:+.0f} rating points for one point of regret more")

    # What the OTHER side loses against a team: the half of the score a team's own regret does not show.
    size = int(max(rows["team"].max(), rows["opp"].max())) + 1
    total, count, big = np.zeros((size, size)), np.zeros((size, size)), np.zeros((size, size))
    np.add.at(total, (rows["team"], rows["opp"]), rows["regret"])
    np.add.at(count, (rows["team"], rows["opp"]), 1)
    np.add.at(big, (rows["team"], rows["opp"]), rows["regret"] >= LARGE)
    print(f"\n=== what the other side loses against a team (same teams): the opponents' regret a move in games against it, and what the same"
          f" opponents lose in their other games\n  {'team':24s} rating | own regret | opponents' against it | the same opponents elsewhere | drawn out (difference)"
          f" | opponents' large /1000: against it, elsewhere | net a move (theirs - own) | score")
    drawn_table = []
    for team in teams:
        if count[team].sum() < floor:
            continue
        faced = count[:, team]                                   # moves of each opponent against this team
        elsewhere_n = count.sum(axis=1) - faced
        elsewhere = np.divide(total.sum(axis=1) - total[:, team], elsewhere_n, out=np.zeros(size), where=elsewhere_n > 0)
        elsewhere_big = np.divide(big.sum(axis=1) - big[:, team], elsewhere_n, out=np.zeros(size), where=elsewhere_n > 0)
        weight = faced * (elsewhere_n > 0)
        if weight.sum() == 0:
            continue
        against = (total[:, team] * (elsewhere_n > 0)).sum() / weight.sum()
        against_big = (big[:, team] * (elsewhere_n > 0)).sum() / weight.sum()
        expected, expected_big = (weight * elsewhere).sum() / weight.sum(), (weight * elsewhere_big).sum() / weight.sum()
        own = total[team].sum() / count[team].sum()
        score = (rows["result"][rows["team"] == team] / 2.0).mean()
        drawn_table.append((rating.get(team, np.nan), 100 * own, 100 * against, 100 * (against - expected), 100 * (against - own), score))
        print(f"  {name.get(team, str(team))[:24]:24s} {rating.get(team, float('nan')):6.0f} |     {100 * own:5.2f}% |               {100 * against:5.2f}% |"
              f"                      {100 * expected:5.2f}% |                 {100 * (against - expected):+5.2f}% |"
              f"                         {1000 * against_big:5.1f}, {1000 * expected_big:5.1f} |                {100 * (against - own):+5.2f}% | {score:.0%}")
    if len(drawn_table) > 3:
        cols = [np.asarray(col) for col in zip(*drawn_table)]
        good = ~np.isnan(cols[0])
        corr = lambda i: np.corrcoef(cols[0][good], cols[i][good])[0, 1]  # noqa: E731
        print(f"  across these teams, rating against: own regret {corr(1):+.2f}; opponents' regret against it {corr(2):+.2f}; drawn out {corr(3):+.2f};"
              f" net {corr(4):+.2f}; score {corr(5):+.2f}.  Net against score: {np.corrcoef(cols[4][good], cols[5][good])[0, 1]:+.2f}")

    if mine >= 0:
        print(f"\n=== {us} by version\n  {'version':8s} | {HEAD} | median s a move | score | opponents' mean rating")
        for version in np.unique(rows["version"][rows["team"] == mine]):
            mask = (rows["team"] == mine) & (rows["version"] == version)
            if mask.sum() >= 300:
                print(f"  v{int(version):<7d} | {line(mask, rows)} | {np.median(rows['used'][mask]):5.2f} | {(rows['result'][mask] / 2.0).mean():.0%} | {np.nanmean(opp_rating[mask]):.0f}")

    groups = [(us, rows["team"] == mine), ("2000+", (team_rating >= 2000) & (rows["team"] != mine)),
              ("1900-1999", (team_rating >= 1900) & (team_rating < 2000) & (rows["team"] != mine)),
              ("1800-1899", (team_rating >= 1800) & (team_rating < 1900) & (rows["team"] != mine)),
              ("under 1800", (team_rating < 1800) & (rows["team"] != mine))]
    cuts = [("material (mover's men minus the other's)", rows["material"], [("ahead 2+", 2, 99), ("level", -1, 2), ("behind 2+", -99, -1)]),
            ("ply", rows["ply"], [("under 20", 0, 20), ("20 to 39", 20, 40), ("40 to 69", 40, 70), ("70 or more", 70, 9999)]),
            ("in check", rows["in_check"].astype(int), [("no", 0, 1), ("yes", 1, 2)]),
            ("enemy men the mover does not see", rows["hidden"], [("0 to 2", -99, 3), ("3 to 5", 3, 6), ("6 to 9", 6, 10), ("10 or more", 10, 99)]),
            ("the opponent's rating today", np.nan_to_num(opp_rating), [("under 1800", 0, 1800), ("1800-1899", 1800, 1900), ("1900-1999", 1900, 2000), ("2000+", 2000, 9999)])]
    for title, values, bands in cuts:
        print(f"\n=== by {title}: regret a move, large errors a 1000 (share of the group's moves)")
        print("  " + " " * 12 + "".join(f"{label:>26s}" for label, _ in groups))
        for band, low, high in bands:
            cells = []
            for _, group in groups:
                mask = group & (values >= low) & (values < high)
                share = mask.sum() / max(group.sum(), 1)
                cells.append(f"{100 * rows['regret'][mask].mean():6.2f}% {1000 * (rows['regret'][mask] >= LARGE).mean():6.1f} ({share:4.0%})" if mask.sum() >= 200 else " " * 22 + "-")
            print(f"  {band:12s}" + "".join(f"{cell:>26s}" for cell in cells))

    print("\n=== where a group's regret comes from (share of its total): the size of the error")
    sizes = [("under 0.05", 0.0, 0.05), ("0.05 to 0.15", 0.05, 0.15), ("0.15 to 0.40", 0.15, 0.40), ("0.40 or more", 0.40, 9.0)]
    print("  " + " " * 14 + "".join(f"{label:>22s}" for label, _ in groups))
    for label, low, high in sizes:
        cells = []
        for _, group in groups:
            regret = rows["regret"][group]
            mask = (regret >= low) & (regret < high)
            cells.append(f"{regret[mask].sum() / max(regret.sum(), 1e-9):4.0%} ({1000 * mask.mean():5.1f}/1000)" if len(regret) else "-")
        print(f"  {label:14s}" + "".join(f"{cell:>22s}" for cell in cells))
    cells = []
    for _, group in groups:
        regret, lost = rows["regret"][group], rows["move_loses"][group]
        cells.append(f"{regret[lost].sum() / max(regret.sum(), 1e-9):4.0%} ({1000 * lost.mean():5.1f}/1000)" if len(regret) else "-")
    print(f"  {'king left':14s}" + "".join(f"{cell:>22s}" for cell in cells) + "   (the move that ends a lost game; inside the sizes above)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regret that costs and regret that comes back: the truth ruler read as errors and misses.

    PYTHONPATH=~/fow-sprint/repo python ruler_chain.py LEADERBOARD DATA_DIR [MIN_MOVES=3000] [US=Preface]

On the true board a blunder the other side cannot see is still a blunder: it shows as the mover's regret, and
when the reply does not take it the same amount shows as the replier's regret.  So own regret and the
opponents' regret move together and only part of either changes a result.  Every move's regret x, after a
move of regret b by the other side, is split here into

  miss   = min(x, b)        what the mover failed to collect of what it had just been offered
  fresh  = x - miss         what the mover gave away of its own

and for a team, a move of its own:

  fresh     its own errors
  forgiven  the opponents' misses right after its moves, as a share of its whole regret
  PAID      fresh minus the opponents' misses: what its errors really cost
  drawn     the opponents' fresh errors in games against it
  returns   its own misses, as a share of the opponents' whole regret
  CASHED    drawn minus its own misses: what it really collects
  net       CASHED - PAID  (= the opponents' regret minus its own, exactly: no threshold anywhere)

One engine a folder; compare within a folder.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ruler_us import load  # noqa: E402

RESAMPLES = 600


def chains(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """rows in game and ply order with each move's fresh and miss parts and the miss that answered it."""
    order = np.lexsort((rows["ply"], rows["game"]))
    out = {key: value[order] for key, value in rows.items()}
    game, ply, regret = out["game"].astype(np.int64), out["ply"].astype(np.int64), out["regret"]
    follows = np.zeros(len(regret), dtype=bool)
    follows[1:] = (game[1:] == game[:-1]) & (ply[1:] == ply[:-1] + 1)
    before, after = np.zeros(len(regret)), np.zeros(len(regret))
    before[follows] = regret[:-1][follows[1:]]
    after[:-1][follows[1:]] = regret[1:][follows[1:]]
    out["miss"] = np.minimum(regret, before)
    out["fresh"] = regret - out["miss"]
    out["answer"] = np.minimum(after, regret)      # the next move's miss of this one
    return out


def sums(rows: dict[str, np.ndarray], own: np.ndarray, their: np.ndarray) -> np.ndarray:
    """[own moves, own regret, own fresh, the misses that answered own moves, own misses, their moves, their regret, their fresh]"""
    return np.asarray([own.sum(), rows["regret"][own].sum(), rows["fresh"][own].sum(), rows["answer"][own].sum(), rows["miss"][own].sum(),
                       their.sum(), rows["regret"][their].sum(), rows["fresh"][their].sum()], dtype=float)


def figures(s: np.ndarray) -> dict[str, float]:
    n = max(s[0], 1.0)
    return {"n": s[0], "regret": 100 * s[1] / n, "fresh": 100 * s[2] / n, "forgiven": s[3] / max(s[1], 1e-9), "paid": 100 * (s[2] - s[3]) / n,
            "their": 100 * s[6] / max(s[5], 1.0), "drawn": 100 * s[7] / n, "returns": s[4] / max(s[6], 1e-9), "cashed": 100 * (s[7] - s[4]) / n,
            "net": 100 * ((s[7] - s[4]) - (s[2] - s[3])) / n}


HEAD = "own moves | own regret = fresh + misses | forgiven | PAID a move || their regret | drawn (their fresh) | returns | CASHED a move || net a move"


def line(f: dict[str, float]) -> str:
    return (f"{int(f['n']):8d} |   {f['regret']:5.2f}% = {f['fresh']:5.2f}% + {f['regret'] - f['fresh']:4.2f}%  |   {f['forgiven']:4.0%}   |    {f['paid']:5.2f}%   ||"
            f"    {f['their']:5.2f}%    |       {f['drawn']:5.2f}%       |  {f['returns']:4.0%}   |     {f['cashed']:5.2f}%    ||   {f['net']:+5.2f}%")


def by_game(rows: dict[str, np.ndarray], own: np.ndarray, their: np.ndarray) -> np.ndarray:
    """sums() game by game, for resampling."""
    games = np.unique(rows["game"][own])
    place = {int(g): i for i, g in enumerate(games)}
    table = np.zeros((len(games), 8))
    for mask, columns, keys in ((own, (0, 1, 2, 3, 4), (None, "regret", "fresh", "answer", "miss")), (their, (5, 6, 7), (None, "regret", "fresh"))):
        at = np.asarray([place.get(int(g), -1) for g in rows["game"][mask]])
        good = at >= 0
        for column, key in zip(columns, keys):
            np.add.at(table[:, column], at[good], 1.0 if key is None else rows[key][mask][good])
    return table


def with_interval(table: np.ndarray, rng: np.random.Generator) -> str:
    point = figures(table.sum(axis=0))
    draws = [figures(table[rng.integers(0, len(table), len(table))].sum(axis=0)) for _ in range(RESAMPLES)]
    spans = {key: np.percentile([d[key] for d in draws], [2.5, 97.5]) for key in ("fresh", "paid", "drawn", "cashed", "net")}
    return (f"{len(table):4d} games | own regret {point['regret']:.2f}% | fresh {point['fresh']:.2f}% ({spans['fresh'][0]:.2f}..{spans['fresh'][1]:.2f}) | forgiven {point['forgiven']:.0%}"
            f" | PAID {point['paid']:.2f}% ({spans['paid'][0]:.2f}..{spans['paid'][1]:.2f}) || drawn {point['drawn']:.2f}% ({spans['drawn'][0]:.2f}..{spans['drawn'][1]:.2f})"
            f" | returns {point['returns']:.0%} | CASHED {point['cashed']:.2f}% ({spans['cashed'][0]:.2f}..{spans['cashed'][1]:.2f}) || net {point['net']:+.2f}% ({spans['net'][0]:+.2f}..{spans['net'][1]:+.2f})")


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    rows = chains(load(folder, players))
    rng = np.random.default_rng(13)
    total = rows["regret"].sum()
    print(f"{len(rows['regret'])} judged moves in {folder.name}: regret a move {100 * rows['regret'].mean():.2f}%, of it misses {rows['miss'].sum() / total:.0%}, fresh {rows['fresh'].sum() / total:.0%}")
    names = sorted({str(n) for n in np.unique(rows["team_name"]) if n}, key=lambda n: -float(np.nan_to_num(rows["team_rating"][rows["team_name"] == n][0])))
    print(f"\n=== by team ({floor}+ moves), today's rating first\n  {'team':22s} rating | {HEAD}")
    table = []
    for team in names:
        own, their = rows["team_name"] == team, rows["opp_name"] == team
        if own.sum() < floor:
            continue
        f = figures(sums(rows, own, their))
        rating = float(rows["team_rating"][own][0])
        table.append((rating, f["regret"], f["fresh"], f["forgiven"], f["paid"], f["drawn"], f["returns"], f["cashed"], f["net"]))
        print(f"  {team[:22]:22s} {rating:6.0f} | {line(f)}")
    if len(table) > 5:
        cols = [np.asarray(c) for c in zip(*table)]
        good = ~np.isnan(cols[0])
        labels = ("own regret", "fresh", "forgiven", "PAID", "drawn", "returns", "CASHED", "net")
        print("  rating against: " + "; ".join(f"{label} {np.corrcoef(cols[0][good], cols[i + 1][good])[0, 1]:+.2f}" for i, label in enumerate(labels)))
    mine = rows["team_name"] == us
    if mine.any():
        version_of = {int(g): int(v) for g, v in zip(rows["game"][mine], rows["version"][mine])}
        ours_version = np.asarray([version_of.get(int(g), -1) for g in rows["game"]])
        print(f"\n=== {us} by version (intervals: games resampled)")
        tables = {}
        for version in np.unique(rows["version"][mine]):
            own, their = mine & (rows["version"] == version), (rows["opp_name"] == us) & (ours_version == version)
            if own.sum() >= 500:
                tables[int(version)] = by_game(rows, own, their)
                print(f"  v{int(version):<4d} {with_interval(tables[int(version)], rng)}")
        if len(tables) >= 2:
            old, new = sorted(tables)[-2:]
            keys = ("fresh", "paid", "drawn", "cashed", "net")
            point = {k: figures(tables[new].sum(axis=0))[k] - figures(tables[old].sum(axis=0))[k] for k in keys}
            draws = []
            for _ in range(RESAMPLES):
                a = figures(tables[old][rng.integers(0, len(tables[old]), len(tables[old]))].sum(axis=0))
                b = figures(tables[new][rng.integers(0, len(tables[new]), len(tables[new]))].sum(axis=0))
                draws.append([b[k] - a[k] for k in keys])
            low, high = np.percentile(np.asarray(draws), [2.5, 97.5], axis=0)
            print(f"  v{new} minus v{old} (not weighted by opponent): " + "; ".join(f"{k} {point[k]:+.2f}% ({low[i]:+.2f}..{high[i]:+.2f})" for i, k in enumerate(keys)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Our own versions on the truth ruler: what our moves lose, what the opponents lose against us, version by version.

    PYTHONPATH=~/fow-sprint/repo python ruler_us.py LEADERBOARD OURS_DIR [OTHER_DIR] [US=Preface]

OURS_DIR is a ruler set of our own games labelled by ONE engine (build_truth.py with TRUTH_PLAYER); versions are
only compared inside it.  Printed: per version the own regret a move, the opponents' regret against us and the
net, with intervals from resampling games; the same by the opponent's rating band; the difference of the newest
version to the one before it with the older version's bands weighted as the newer one met them; and where the
own regret sits (material, ply, unseen men, size of the error).  OTHER_DIR (the box's set of the same days,
another Stockfish version) is used for one thing: the games both sets hold, move by move, to see how far the
two engines' rulers agree.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ruler  # noqa: E402

LARGE = ruler.LARGE
BANDS = [("under 1700", 0, 1700), ("1700-1799", 1700, 1800), ("1800-1899", 1800, 1900), ("1900-1999", 1900, 2000), ("2000+", 2000, 9999)]
RESAMPLES = 1000


def load(folder: Path, players: list[dict]) -> dict[str, np.ndarray]:
    """ruler.read's rows with the folder's own team numbers turned into names and today's ratings."""
    rows = ruler.read(folder)
    index = json.loads((folder / "teams.json").read_text())
    name, rating = np.full(len(index), "", dtype=object), np.full(len(index), np.nan)
    for player in players:
        if player["id"] in index:
            name[index[player["id"]]] = player["name"]
            rating[index[player["id"]]] = float(player["rating"]) if player.get("rating") is not None else np.nan
    rows["team_name"], rows["opp_name"] = name[rows["team"]], name[rows["opp"]]
    rows["team_rating"], rows["opp_rating"] = rating[rows["team"]], rating[rows["opp"]]
    return rows


def games_of(rows: dict[str, np.ndarray], us: str) -> list[dict]:
    """One record a game of ours: sums of both sides' regret, counts, the cuts' sums."""
    ours, theirs = rows["team_name"] == us, rows["opp_name"] == us
    out = []
    order = np.argsort(rows["game"], kind="stable")
    bounds = np.flatnonzero(np.diff(rows["game"][order])) + 1
    for part in np.split(order, bounds):
        mine, other = part[ours[part]], part[theirs[part]]
        if len(mine) == 0 or len(other) == 0:
            continue
        regret, opp_regret = rows["regret"][mine], rows["regret"][other]
        out.append({"version": int(rows["version"][mine][0]), "opp": rows["opp_name"][mine][0], "opp_rating": float(np.nan_to_num(rows["opp_rating"][mine][0])),
                    "own": regret.sum(), "n": len(mine), "their": opp_regret.sum(), "m": len(other),
                    "own_large": int((regret >= LARGE).sum()), "their_large": int((opp_regret >= LARGE).sum()),
                    "score": float(rows["result"][mine][0]) / 2.0, "used": float(np.median(rows["used"][mine])), "rows": mine})
    return out


def figures(games: list[dict]) -> tuple[float, float, float]:
    own = sum(g["own"] for g in games) / max(sum(g["n"] for g in games), 1)
    their = sum(g["their"] for g in games) / max(sum(g["m"] for g in games), 1)
    return 100 * own, 100 * their, 100 * (their - own)


def spread(games: list[dict], rng: np.random.Generator, what=figures) -> tuple[np.ndarray, np.ndarray]:
    draws = np.asarray([what([games[i] for i in rng.integers(0, len(games), len(games))]) for _ in range(RESAMPLES)])
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def text(games: list[dict], rng: np.random.Generator) -> str:
    if len(games) < 8:
        return f"{len(games):4d} games: too few"
    point, (low, high) = figures(games), spread(games, rng)
    moves = sum(g["n"] for g in games)
    return (f"{len(games):4d} games | own {point[0]:.2f}% ({low[0]:.2f}..{high[0]:.2f}) | theirs against us {point[1]:.2f}% ({low[1]:.2f}..{high[1]:.2f})"
            f" | net {point[2]:+.2f}% ({low[2]:+.2f}..{high[2]:+.2f}) | large /1000: own {1000 * sum(g['own_large'] for g in games) / moves:.1f},"
            f" theirs {1000 * sum(g['their_large'] for g in games) / max(sum(g['m'] for g in games), 1):.1f} | score {100 * np.mean([g['score'] for g in games]):.0f}%"
            f" | opponents {np.mean([g['opp_rating'] for g in games if g['opp_rating'] > 0]):.0f}")


def banded(games: list[dict], weights: dict[str, float]) -> tuple[float, float, float]:
    """The figures with each opponent band given a fixed weight (bands without games drop out and the rest are rescaled)."""
    own = their = total = 0.0
    for label, low, high in BANDS:
        sub = [g for g in games if low <= g["opp_rating"] < high]
        if not sub or weights.get(label, 0.0) == 0.0:
            continue
        a, b, _ = figures(sub)
        own, their, total = own + weights[label] * a, their + weights[label] * b, total + weights[label]
    if total == 0.0:
        return (np.nan, np.nan, np.nan)
    return own / total, their / total, (their - own) / total


def main() -> None:
    leaderboard, ours_dir = Path(sys.argv[1]), Path(sys.argv[2])
    other_dir = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    rng = np.random.default_rng(11)
    rows = load(ours_dir, players)
    games = games_of(rows, us)
    selection = json.loads((ours_dir / "selection.json").read_text())
    print(f"{len(games)} games of {us} in {ours_dir.name} (depth {selection.get('depth')}, engine {selection.get('engine', '?')}, {selection.get('since')} .. {selection.get('until')})")
    versions = sorted({g["version"] for g in games})
    by = {v: [g for g in games if g["version"] == v] for v in versions}

    print("\n=== by version (intervals: games resampled)")
    for v in versions:
        print(f"  v{v:<3d} {text(by[v], rng)} | median {np.median([g['used'] for g in by[v]]):.1f} s a move")

    print("\n=== by version and the opponent's rating today")
    for label, low, high in BANDS:
        for v in versions:
            sub = [g for g in by[v] if low <= g["opp_rating"] < high]
            print(f"  {label:10s} v{v:<3d} {text(sub, rng)}")

    if len(versions) >= 2:
        old, new = by[versions[-2]], by[versions[-1]]
        moves = sum(g["n"] for g in new)
        weights = {label: sum(g["n"] for g in new if low <= g["opp_rating"] < high) / moves for label, low, high in BANDS}
        usable = {label: w for (label, low, high), w in zip(BANDS, weights.values())
                  if any(low <= g["opp_rating"] < high for g in old) and any(low <= g["opp_rating"] < high for g in new)}
        point = np.subtract(banded(new, usable), banded(old, usable))
        draws = []
        for _ in range(RESAMPLES):
            a = [old[i] for i in rng.integers(0, len(old), len(old))]
            b = [new[i] for i in rng.integers(0, len(new), len(new))]
            draws.append(np.subtract(banded(b, usable), banded(a, usable)))
        low_, high_ = np.nanpercentile(np.asarray(draws), [2.5, 97.5], axis=0)
        print(f"\n=== v{versions[-1]} minus v{versions[-2]}, the bands weighted as v{versions[-1]} met them ({', '.join(f'{k} {w:.0%}' for k, w in usable.items())})")
        for i, label in enumerate(("own regret a move", "theirs against us", "net a move")):
            print(f"  {label:18s} {point[i]:+.2f}% ({low_[i]:+.2f}..{high_[i]:+.2f})")
        raw = np.subtract(figures(new), figures(old))
        print(f"  unweighted: own {raw[0]:+.2f}%, theirs {raw[1]:+.2f}%, net {raw[2]:+.2f}%")

    cuts = [("material (our men minus theirs)", "material", [("ahead 2+", 2, 99), ("level", -1, 2), ("behind 2+", -99, -1)]),
            ("ply", "ply", [("under 20", 0, 20), ("20 to 39", 20, 40), ("40 to 69", 40, 70), ("70 or more", 70, 9999)]),
            ("enemy men we do not see", "hidden", [("0 to 5", -99, 6), ("6 to 9", 6, 10), ("10 or more", 10, 99)])]
    mine = {v: np.concatenate([g["rows"] for g in by[v]]) for v in versions}
    for title, key, bands in cuts:
        print(f"\n=== our own regret by {title}: regret a move, large errors a 1000 (share of our moves)")
        for label, low, high in bands:
            cells = []
            for v in versions:
                values, regret = rows[key][mine[v]], rows["regret"][mine[v]]
                mask = (values >= low) & (values < high)
                cells.append(f"v{v}: {100 * regret[mask].mean():5.2f}% {1000 * (regret[mask] >= LARGE).mean():5.1f} ({mask.mean():4.0%})" if mask.sum() >= 200 else f"v{v}: -")
            print(f"  {label:12s} " + "   ".join(cells))
    print("\n=== where our regret comes from: share of the total (moves a 1000)")
    for label, low, high in (("under 0.05", 0.0, 0.05), ("0.05 to 0.15", 0.05, 0.15), ("0.15 to 0.40", 0.15, 0.40), ("0.40 or more", 0.40, 9.0)):
        cells = []
        for v in versions:
            regret = rows["regret"][mine[v]]
            mask = (regret >= low) & (regret < high)
            cells.append(f"v{v}: {regret[mask].sum() / max(regret.sum(), 1e-9):4.0%} ({1000 * mask.mean():5.1f})")
        print(f"  {label:14s} " + "   ".join(cells))

    if other_dir is not None:
        other = load(other_dir, players)
        key = lambda r: r["game"].astype(np.int64) * 100000 + r["ply"].astype(np.int64)  # noqa: E731
        mine_key, other_key = key(rows), key(other)
        common, a, b = np.intersect1d(mine_key, other_key, return_indices=True)
        print(f"\n=== the two engines on the same moves: {len(common)} moves of {len(np.unique(rows['game'][a]))} games in both {ours_dir.name} and {other_dir.name}")
        if len(common):
            x, y = rows["regret"][a], other["regret"][b]
            for label, mask in (("our moves", rows["team_name"][a] == us), ("the opponents'", rows["team_name"][a] != us)):
                print(f"  {label:15s} regret a move: here {100 * x[mask].mean():.2f}%, there {100 * y[mask].mean():.2f}%; large /1000: {1000 * (x[mask] >= LARGE).mean():.1f}, {1000 * (y[mask] >= LARGE).mean():.1f};"
                      f" move by move correlation {np.corrcoef(x[mask], y[mask])[0, 1]:+.2f}; large in both {int(((x >= LARGE) & (y >= LARGE) & mask).sum())},"
                      f" only here {int(((x >= LARGE) & (y < LARGE) & mask).sum())}, only there {int(((x < LARGE) & (y >= LARGE) & mask).sum())}")


if __name__ == "__main__":
    main()

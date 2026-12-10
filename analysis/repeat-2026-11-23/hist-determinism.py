"""Which teams repeat themselves?  For every team version: among its decisions whose whole information state
(hist-build.py key) occurs again in another game of the same version, how often a random other decision with
that state is the same move, by ply band; and how much of its play recurs at all.
    PYTHONPATH=<this folder> python hist-determinism.py HIST_DIR [MIN_GAMES] [OUT.json]
Prints the latest version (with MIN_GAMES games, default 150) of every team rated 1700+, best first.
One-off analysis code."""
import importlib, json, sys

import numpy as np

hl = importlib.import_module("hist-load")


def agreement(group, move):
    """Per decision: size of its group, and how many of the group's other decisions are the same move."""
    order = np.lexsort((move, group))
    g, m = group[order], move[order]
    new_group = np.r_[True, g[1:] != g[:-1]]
    new_cell = new_group | np.r_[True, m[1:] != m[:-1]]
    group_id, cell_id = np.cumsum(new_group) - 1, np.cumsum(new_cell) - 1
    group_size, cell_size = np.bincount(group_id), np.bincount(cell_id)
    size = np.empty(len(group), dtype=np.int64); same = np.empty(len(group), dtype=np.int64)
    size[order] = group_size[group_id]; same[order] = cell_size[cell_id] - 1
    return size, same


if __name__ == "__main__":
    dec, games, teams = hl.load(sys.argv[1])
    least = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    rating = hl.ratings()
    tv = dec["team"] * 1000 + dec["version"]
    # a group: same team version and same information state (the two mixed into one 64-bit number)
    _, group = np.unique((tv.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ dec["key"], return_inverse=True)
    size, same = agreement(group.ravel(), dec["move"])
    band = hl.band_of(dec["ply"])
    report = []
    games_of = {}
    for side in ("white", "black"):
        ids, counts = np.unique(games[side + "_team"] * 1000 + games[side + "_version"], return_counts=True)
        for i, c in zip(ids.tolist(), counts.tolist()):
            games_of[i] = games_of.get(i, 0) + c
    latest = {}
    for i, count in games_of.items():
        team, version = divmod(i, 1000)
        if count >= least and version >= latest.get(team, (-1, 0))[0]:
            latest[team] = (version, count)
    for team, (version, count) in latest.items():
        name = teams[team]
        if rating.get(name, 0.0) < 1700:
            continue
        mine = tv == team * 1000 + version
        row = {"team": name, "rating": rating[name], "version": version, "games": count, "decisions": int(mine.sum()), "bands": {}}
        for i, (label, _, _) in enumerate(hl.BANDS):
            cell = mine & (band == i)
            again = cell & (size >= 2)
            n = int(again.sum())
            row["bands"][label] = {"decisions": int(cell.sum()), "recurring": n,
                                   "same_move": float((same[again] / (size[again] - 1)).mean()) if n else None}
        late = mine & (dec["ply"] >= 8) & (size >= 2)
        row["same_move_ply8+"] = float((same[late] / (size[late] - 1)).mean()) if late.any() else None
        row["recurring_ply8+"] = int(late.sum())
        row["recurring_share_ply20+"] = float((mine & (dec["ply"] >= 20) & (size >= 2)).sum() / max(1, (mine & (dec["ply"] >= 20)).sum()))
        report.append(row)
    report.sort(key=lambda r: -r["rating"])
    print(f"{len(games['id'])} games, {len(dec['key'])} decisions; created {min(games['created'].tolist())} to {max(games['created'].tolist())}")
    print(f"{'team':28s} rating  v  games | same move when the whole history recurs (n) by ply band" + " " * 30 + "| recurring share at ply 20+")
    for r in report:
        cells = "  ".join(f"{label} {('%.3f' % b['same_move']) if b['same_move'] is not None else '  -  '} ({b['recurring']})" for label, b in r["bands"].items())
        print(f"{r['team'][:28]:28s} {r['rating']:6.0f} {r['version']:3d} {r['games']:5d} | {cells} | {r['recurring_share_ply20+']:.3f}")
    if len(sys.argv) > 3:
        json.dump(report, open(sys.argv[3], "w"), indent=1)

#!/usr/bin/env python3
"""A ruler folder grown by the games played since: the old shards as they are, the new games behind them.

    PYTHONPATH=~/fow-sprint/repo python extend_ruler.py REPLAYS OLD_DIR NEW_DIR LEADERBOARD

build_truth.py freezes its choice of games in OUT_DIR/selection.json, so a later pass wants a new folder.  This
writes NEW_DIR/selection.json = OLD_DIR's games in their order, then the games the same rule (same player, days,
rating floor, leaderboard file) finds in the archive now and OLD_DIR does not have; copies OLD_DIR's shards and
its teams.json.  build_truth.py NEW_DIR with the same TRUTH_SHARD then labels only the new shards, with the
engine and depth the selection names -- one scale in the folder.  Refuses if OLD_DIR's last shard is not full
(the new games would land in it), if a new game has a team teams.json does not know, or if the engine on this
machine is not the one that labelled OLD_DIR.  One-off script.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_truth import SF, select  # noqa: E402
from sprint.data.replay_store import _shard_paths, iter_shard_records  # noqa: E402

ALL = 10 ** 9


def main() -> None:
    replays, old, new, leaderboard = (Path(arg).expanduser() for arg in sys.argv[1:5])
    selection = json.loads((old / "selection.json").read_text())
    if selection["engine"] != SF or selection["leaderboard"] != leaderboard.name or selection.get("test"):
        raise SystemExit(f"{old.name} was made with {selection['engine']} and {selection['leaderboard']}")
    if (new / "selection.json").exists():
        raise SystemExit(f"{new} has a selection already")
    shards = sorted(old.glob("ds-*.npz"))
    with np.load(shards[0]) as first, np.load(shards[-1]) as last:
        a_shard = len(np.unique(first["game"]))
        if len(np.unique(last["game"])) != a_shard or len(shards) * a_shard != len(selection["games"]):
            raise SystemExit(f"{old.name}: the last shard is not full ({a_shard} games a shard, {len(selection['games'])} games)")
    have = set(selection["games"])
    found = select(replays, leaderboard, ALL, selection["min_rating"], selection["until"], None, selection["since"], selection["player"])
    fresh = [game for game in found if game not in have]
    teams = json.loads((old / "teams.json").read_text())
    wanted, versions = set(fresh), {}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            if record.get("id") in wanted:
                for side in ("white", "black"):
                    if record[f"{side}PlayerId"] not in teams:
                        raise SystemExit(f"game {record['id']}: a team {old.name}/teams.json does not know")
                    if record[f"{side}PlayerId"] == selection["player"]:
                        versions[record["id"]] = record[f"{side}Version"]
    new.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        shutil.copy2(shard, new / shard.name)
    shutil.copy2(old / "teams.json", new / "teams.json")
    (new / "selection.json").write_text(json.dumps({**selection, "games": selection["games"] + fresh, "grown_from": old.name}) + "\n")
    count = {version: sum(v == version for v in versions.values()) for version in sorted(set(versions.values()))}
    print(f"{old.name}: {len(have)} games in {len(shards)} shards of {a_shard}; the rule now finds {len(found)}, {len(found) - len(fresh)} of them held;"
          f" {len(fresh)} new games by version {count} -> {new.name} (TRUTH_SHARD={a_shard})")


if __name__ == "__main__":
    main()

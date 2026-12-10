#!/usr/bin/env python3
"""A ruler folder grown by a handful of NAMED games (extend_ruler.py takes every game the rule finds; this takes a list).

    PYTHONPATH=~/fow-sprint/repo python extend_named.py REPLAYS OLD_DIR NEW_DIR GAMES_JSON

GAMES_JSON is a list of games as the public list gives them (each with an "id").  NEW_DIR/selection.json =
OLD_DIR's games in their order, then the named games the archive holds and OLD_DIR does not, oldest first.
Only OLD_DIR's FULL shards are copied: a last shard that is not full is labelled again together with the new
games, so the shard borders stay where build_truth.py puts them.  Refuses if a new game has a team teams.json
does not know or the engine on this machine is not the one that labelled OLD_DIR.  One-off script.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_truth import SF  # noqa: E402
from sprint.data.replay_store import _shard_paths, iter_shard_records  # noqa: E402


def main() -> None:
    replays, old, new, listed = (Path(arg).expanduser() for arg in sys.argv[1:5])
    selection = json.loads((old / "selection.json").read_text())
    if selection["engine"] != SF or selection.get("test"):
        raise SystemExit(f"{old.name} was made with {selection['engine']}")
    if (new / "selection.json").exists():
        raise SystemExit(f"{new} has a selection already")
    have = set(selection["games"])
    named = {str(game["id"]) for game in json.loads(listed.read_text())} - have
    teams = json.loads((old / "teams.json").read_text())
    played: dict[str, str] = {}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            if record.get("id") in named and record["id"] not in played:
                if any(record[f"{side}PlayerId"] not in teams for side in ("white", "black")):
                    raise SystemExit(f"game {record['id']}: a team {old.name}/teams.json does not know")
                played[record["id"]] = str(record.get("createdAt"))
    fresh = sorted(played, key=played.get)
    shards = sorted(old.glob("ds-*.npz"))
    with np.load(shards[0]) as first:
        a_shard = len(np.unique(first["game"]))
    full = len(selection["games"]) // a_shard
    new.mkdir(parents=True, exist_ok=True)
    for shard in shards[:full]:
        shutil.copy2(shard, new / shard.name)
    shutil.copy2(old / "teams.json", new / "teams.json")
    (new / "selection.json").write_text(json.dumps({**selection, "games": selection["games"] + fresh, "grown_from": old.name}) + "\n")
    print(f"{old.name}: {len(have)} games, {full} full shards of {a_shard} copied; {len(named)} games named and not held there,"
          f" {len(fresh)} of them in the archive -> {new.name}: {len(have) + len(fresh)} games (TRUTH_SHARD={a_shard})")


if __name__ == "__main__":
    main()
